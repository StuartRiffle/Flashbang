// Updates of an installed app (not a checkout of the repository): the latest release of the GitHub repository named
// by the update_repo setting (StuartRiffle/Flashbang by default), checked at startup and daily. Its installer
// (Flashbang-Setup-<version>.exe), run silently, replaces the program, leaves the data folder (settings, models) alone
// and starts the app again.
use anyhow::Context;
use serde_json::Value;
use std::sync::Mutex;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone)]
pub struct Release {
    pub version: String,
    url: String, // its installer
}

static LATEST: Mutex<Option<Release>> = Mutex::new(None);

// a newer release, once a check found one
pub fn available() -> Option<Release> {
    LATEST.lock().unwrap().clone()
}

fn installed() -> bool {
    !crate::paths::install().join("rt/main.cpp").is_file()
}

fn client() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder().user_agent("flashbang").build()
}

// x.y.z newer than ours
fn newer(v: &str) -> bool {
    let n = |s: &str| s.split('.').map(|p| p.parse::<u64>().unwrap_or(0)).collect::<Vec<_>>();
    n(v) > n(VERSION)
}

pub async fn check() -> anyhow::Result<()> {
    if !installed() {
        return Ok(());
    }
    let repo = crate::paths::setting("update_repo")
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or("StuartRiffle/Flashbang".into());
    let r: Value = serde_json::from_str(
        &client()?
            .get(format!("https://api.github.com/repos/{repo}/releases/latest"))
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?,
    )?;
    let version = r["tag_name"].as_str().context("a release without a tag")?.trim_start_matches('v').to_owned();
    let url = r["assets"].as_array().into_iter().flatten().find_map(|a| {
        let name = a["name"].as_str()?;
        (name.starts_with("Flashbang-Setup") && name.ends_with(".exe")).then(|| a["browser_download_url"].as_str())?
    });
    *LATEST.lock().unwrap() = url.filter(|_| newer(&version)).map(|u| Release { version, url: u.into() });
    Ok(())
}

// the newer release's installer, downloaded and started (the caller quits, so it can replace the program)
pub async fn install() -> anyhow::Result<()> {
    let r = available().context("no update available")?;
    let bytes = client()?.get(&r.url).send().await?.error_for_status()?.bytes().await?;
    let path = std::env::temp_dir().join(format!("Flashbang-Setup-{}.exe", r.version));
    std::fs::write(&path, &bytes)?;
    std::process::Command::new(&path).args(["/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]).spawn()?;
    Ok(())
}
