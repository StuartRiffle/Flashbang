// The app's folders: the install folder (the executables, which an update replaces) and the data folder (settings,
// logs, the desktop's own settings, models by default), which updates leave alone. A checkout of the repository is
// both, so development keeps its files where they always were.
use serde_json::{Map, Value};
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

struct Paths {
    install: PathBuf,
    data: PathBuf,
}
static PATHS: OnceLock<Paths> = OnceLock::new();
static SETTINGS: Mutex<Option<Map<String, Value>>> = Mutex::new(None);

pub fn init(install: PathBuf) {
    let data = if install.join("rt/main.cpp").is_file() {
        install.clone()
    } else {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
            .unwrap_or_else(|| install.clone())
            .join("Flashbang")
    };
    let _ = std::fs::create_dir_all(&data);
    let _ = PATHS.set(Paths { install, data });
}

pub fn install() -> &'static Path {
    &PATHS.get().expect("paths::init").install
}

pub fn data() -> &'static Path {
    &PATHS.get().expect("paths::init").data
}

// local/flashbang/<name>: the engine's and the front end's logs
pub fn log(name: &str) -> PathBuf {
    let dir = PATHS.get().map(|p| p.data.clone()).unwrap_or_default().join("local/flashbang");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(name)
}

// The desktop's own settings (desktop.json in the data folder): models_dir, ...
pub fn setting(key: &str) -> Option<Value> {
    let mut s = SETTINGS.lock().unwrap();
    let map = s.get_or_insert_with(|| {
        std::fs::read(data().join("desktop.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    });
    map.get(key).cloned()
}

pub fn set(key: &str, value: Value) -> std::io::Result<()> {
    setting(key);
    let mut s = SETTINGS.lock().unwrap();
    let map = s.as_mut().unwrap();
    if value.is_null() {
        map.remove(key);
    } else {
        map.insert(key.into(), value);
    }
    std::fs::write(data().join("desktop.json"), serde_json::to_vec_pretty(map)?)
}

// Where model packages are: the models_dir setting, else models in the data folder
pub fn models() -> PathBuf {
    setting("models_dir")
        .and_then(|v| v.as_str().map(PathBuf::from))
        .unwrap_or_else(|| data().join("models"))
}
