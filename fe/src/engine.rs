use crate::{
    api::{ApiError, Result},
    backend::Backend,
    desktop::Child,
    ipc::{self, SharedMemory},
    tokenizer::Tokens,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs::OpenOptions,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

// A model the engine supports (model/models.h)
#[derive(Deserialize)]
pub struct Model {
    pub id: String,   // short name: --model, the tray menu
    pub name: String, // display name
    pub stem: String, // its packages' names: <stem>-<quant>.flashbang.zip in the models folder
}

pub const QUANTS: [&str; 4] = ["Q2", "Q3", "Q4", "Q8"];

static MODELS: OnceLock<Vec<Model>> = OnceLock::new();

// A package of a model in the models folder, by its key <model>-<quant> (qfn-q3)
pub struct Package {
    pub key: String,
    pub model: &'static Model,
    pub quant: &'static str,
    pub path: PathBuf,
}

impl Package {
    pub fn name(&self) -> String {
        format!("{} {}", self.model.name, self.quant)
    }
}

fn package_of(model: &'static Model, quant: &'static str) -> Package {
    Package {
        key: format!("{}-{}", model.id, quant.to_lowercase()),
        model,
        quant,
        path: crate::paths::models().join(format!("{}-{quant}.flashbang.zip", model.stem)),
    }
}

// Every package of every model, installed or not
pub fn packages() -> Vec<Package> {
    models()
        .iter()
        .flat_map(|m| QUANTS.iter().map(move |q| package_of(m, q)))
        .collect()
}

// The package a key names: <model>-<quant>, or a model id for an installed package of it (Q3, Q4, Q2, then Q8)
pub fn package(key: &str) -> Option<Package> {
    let all = packages();
    if let Some(p) = all.iter().position(|p| p.key == key) {
        return all.into_iter().nth(p);
    }
    ["Q3", "Q4", "Q2", "Q8"]
        .iter()
        .filter_map(|q| all.iter().position(|p| p.model.id == key && p.quant == *q))
        .find(|&i| all[i].path.is_file())
        .and_then(|i| all.into_iter().nth(i))
}

// The engine's model list, from `flashbang --mode models`; read once at startup
pub fn load_models(executable: &Path) -> anyhow::Result<()> {
    let mut command = std::process::Command::new(executable);
    command.args(["--mode", "models"]);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000); // CREATE_NO_WINDOW
    let output = command.output()?;
    let list: Vec<Model> = serde_json::from_slice(&output.stdout)?;
    let _ = MODELS.set(list);
    Ok(())
}

pub fn models() -> &'static [Model] {
    MODELS.get().map(|m| m.as_slice()).unwrap_or(&[])
}

pub struct Engine {
    pub closed: bool,
    pub root: PathBuf,
    pub config: PathBuf,
    pub executable: PathBuf,
    pub args: Vec<String>,
    pub model: Option<String>,
    pub error: String,
    child: Option<Child>,
    backend: Arc<Backend>,
}

impl Engine {
    pub fn new(
        root: PathBuf,
        config: PathBuf,
        executable: PathBuf,
        args: Vec<String>,
        backend: Arc<Backend>,
    ) -> Self {
        Self {
            closed: false,
            root,
            config,
            executable,
            args,
            model: None,
            error: String::new(),
            child: None,
            backend,
        }
    }

    pub fn state(&self) -> Value {
        let state = self.backend.lock();
        let ready =
            self.child.is_some() && state.meta.is_some() && state.frames.contains_key(&ipc::STATS);
        let status = if !self.error.is_empty() {
            "error"
        } else if ready {
            "ready"
        } else if self.child.is_some() {
            "loading"
        } else {
            "unloaded"
        };
        let label = self
            .model
            .as_deref()
            .and_then(package)
            .map(|p| p.name())
            .unwrap_or_default();
        let list = packages()
            .iter()
            .map(|p| json!({"id":p.key, "model":p.model.id, "quant":p.quant, "name":p.name(), "available":p.path.is_file()}))
            .collect::<Vec<_>>();
        json!({"model":self.model, "label":label, "status":status, "pid":self.child.as_ref().map(|c| c.pid),
               "error":self.error, "models":list})
    }

    pub fn publish(&self) {
        let state = self.state();
        self.backend.lock().engine = state;
    }

    pub fn stop(&mut self) {
        self.backend.detach();
        self.child.take();
        self.model = None;
        self.publish();
    }

    pub async fn select(&mut self, model: Option<String>, restart: bool) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let (package, model) = match model.as_deref() {
            Some(key) => {
                let p = package(key).ok_or_else(|| {
                    ApiError::bad(format!("Unknown model or no installed package of it: {key}"), "model")
                })?;
                if !p.path.is_file() {
                    return Err(ApiError::bad(
                        format!("Model package missing: {}", p.path.display()),
                        "model",
                    ));
                }
                (Some(p.path), Some(p.key))
            }
            None => (None, None),
        };
        if self.model == model && self.child.is_some() && !restart {
            return Ok(());
        }
        if restart {
            let state = self.backend.lock();
            if let Some(config) = state
                .frames
                .get(&ipc::CONFIG)
                .and_then(|f| serde_json::from_slice::<Value>(&f.body).ok())
            {
                let changed = config["items"]
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .filter(|i| i["src"] != "cli")
                            .filter_map(|i| i["key"].as_str())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                self.args = self
                    .args
                    .chunks_exact(2)
                    .filter(|pair| {
                        !changed
                            .contains(&pair[0].trim_start_matches("--").replace('-', "_").as_str())
                    })
                    .flatten()
                    .cloned()
                    .collect();
            }
        }
        self.stop();
        self.error.clear();
        let Some(package) = package else {
            self.publish();
            return Ok(());
        };
        // the expert routing statistics (the engine keeps them next to the package: QFN's expert-stats.bin, DSF's
        // expert-stats-dsf.bin): an installed app's seed the first time, so its expert cache starts from known hot experts
        let name = match model.as_deref().and_then(|k| k.split('-').next()) {
            Some("qfn") => Some("expert-stats.bin"),
            Some("dsf") => Some("expert-stats-dsf.bin"),
            _ => None,
        };
        if let Some(name) = name {
            let (seed, stats) = (crate::paths::install().join(name), package.with_file_name(name));
            if seed.is_file() && !stats.exists() {
                let _ = std::fs::copy(&seed, &stats);
            }
        }
        let asset_path = package.clone();
        let tokens = tokio::task::spawn_blocking(move || Tokens::load(&asset_path))
            .await
            .map_err(|e| ApiError::unavailable(e.to_string()))?
            .map_err(|e| {
                ApiError::unavailable(format!("Cannot load frontend model assets: {e}"))
            })?;
        let start = || -> anyhow::Result<(Child, SharedMemory)> {
            let memory = SharedMemory::create()?;
            let mut command = vec![
                self.executable.to_string_lossy().into_owned(),
                "--config".into(),
                self.config.to_string_lossy().into_owned(),
            ];
            command.extend(self.args.clone());
            if let Some(dir) = crate::paths::setting("kv_dir").and_then(|v| v.as_str().map(str::to_owned))
                && !self.args.iter().any(|a| a == "--kv-dir")
            {
                command.extend(["--kv-dir".into(), dir]); // the Model page's KV disk cache folder
            }
            command.extend([
                "--mode".into(),
                "serve".into(),
                "--model".into(),
                package.to_string_lossy().into_owned(),
                "--ipc".into(),
                memory.name.clone(),
            ]);
            let path = crate::paths::log("engine.log");
            let mut log = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(log, "\nStarting {command:?}")?;
            let child = Child::spawn(&command, &self.root, &log)?;
            Ok((child, memory))
        };
        match start() {
            Ok((child, memory)) => {
                self.child = Some(child);
                self.model = model;
                let name = package
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .trim_end_matches(".flashbang.zip")
                    .to_owned();
                self.backend.attach(memory, Arc::new(tokens), name);
            }
            Err(error) => {
                self.error = error.to_string();
                self.publish();
                return Err(ApiError::unavailable(self.error.clone()));
            }
        }
        self.publish();
        Ok(())
    }

    pub fn check(&mut self) {
        let exited = self
            .child
            .as_mut()
            .and_then(|child| child.poll().ok().flatten());
        let fault = self
            .backend
            .lock()
            .session
            .as_ref()
            .map(|s| s.memory.fault())
            .unwrap_or(0);
        if exited.is_some() || fault != 0 {
            self.stop();
            self.error = exited
                .map(|code| format!("Engine exited ({code}); see {}", crate::paths::log("engine.log").display()))
                .unwrap_or_else(|| format!("Shared-memory session failed ({fault})"));
        }
        self.publish();
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        self.stop();
    }
}
