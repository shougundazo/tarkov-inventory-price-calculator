use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use semver::Version;

const REPO: &str = "shougundazo/tarkov-inventory-price-calculator";
const USER_AGENT: &str = concat!(
    "tarkov-inventory-price-calculator/",
    env!("CARGO_PKG_VERSION")
);

#[derive(Clone, Debug)]
pub struct ReleaseInfo {
    pub version: Version,
    pub exe_url: String,
    pub notes: String,
    pub page_url: String,
}

pub fn current_version() -> Version {
    // CARGO_PKG_VERSION is always valid semver.
    Version::parse(env!("CARGO_PKG_VERSION")).unwrap_or_else(|_| Version::new(0, 0, 0))
}

/// Query GitHub for the latest release and return it only if it is newer than
/// the running build and ships a raw `Main.exe` asset. Network/parse errors
/// bubble up so the caller can decide to ignore them (a failed *check* is
/// harmless — unlike a failed *update*, which must be surfaced).
pub fn check_latest() -> Result<Option<ReleaseInfo>> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()?;
    let response = client
        .get(&url)
        .header("User-Agent", USER_AGENT)
        .header("Accept", "application/vnd.github+json")
        .send()?;

    // 404 (no releases yet) or rate-limiting: treat as "nothing to update to".
    if !response.status().is_success() {
        return Ok(None);
    }

    let json: serde_json::Value = response.json()?;
    let tag = json
        .get("tag_name")
        .and_then(|value| value.as_str())
        .unwrap_or_default();
    let version = Version::parse(tag.trim_start_matches('v'))
        .with_context(|| format!("unexpected release tag: {tag}"))?;
    if version <= current_version() {
        return Ok(None);
    }

    let page_url = json
        .get("html_url")
        .and_then(|value| value.as_str())
        .unwrap_or_default()
        .to_string();
    let notes = json
        .get("body")
        .and_then(|value| value.as_str())
        .unwrap_or_default()
        .to_string();

    // Prefer the raw `Main.exe` asset — the installer (`...Setup.exe`) is only
    // for first-time installation and would trip SmartScreen if run silently.
    let exe_url = json
        .get("assets")
        .and_then(|assets| assets.as_array())
        .and_then(|assets| {
            assets.iter().find_map(|asset| {
                let name = asset.get("name")?.as_str()?.to_ascii_lowercase();
                if name.ends_with(".exe") && !name.contains("setup") {
                    asset
                        .get("browser_download_url")?
                        .as_str()
                        .map(str::to_string)
                } else {
                    None
                }
            })
        })
        .ok_or_else(|| anyhow!("release {version} has no Main.exe asset"))?;

    Ok(Some(ReleaseInfo {
        version,
        exe_url,
        notes,
        page_url,
    }))
}

/// Download the new `Main.exe`, replace the running executable in place, and
/// relaunch. Replacing the binary (instead of launching a fresh unsigned
/// installer) avoids SmartScreen blocking the update.
///
/// On success the updated app is spawned; the caller should then exit the
/// current process. Any error is returned so the UI can show it and fall back
/// to opening the release page — the update never fails silently.
pub fn apply_update(info: &ReleaseInfo) -> Result<()> {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()?;
    let bytes = client
        .get(&info.exe_url)
        .header("User-Agent", USER_AGENT)
        .send()?
        .error_for_status()?
        .bytes()?;

    // Sanity check: a real Windows executable starts with the "MZ" PE header.
    if bytes.len() < 2 || &bytes[..2] != b"MZ" {
        return Err(anyhow!("downloaded file is not a valid executable"));
    }

    let tmp = std::env::temp_dir().join("tipc_update_download.exe");
    std::fs::write(&tmp, &bytes).with_context(|| format!("failed to write {}", tmp.display()))?;

    // Strip any Mark-of-the-Web so Windows does not treat the relaunched exe as
    // an untrusted download (belt-and-suspenders; programmatic writes rarely
    // carry it).
    let _ = std::fs::remove_file(format!("{}:Zone.Identifier", tmp.display()));

    self_replace::self_replace(&tmp).context("failed to replace the running executable")?;
    let _ = std::fs::remove_file(&tmp);

    let exe = std::env::current_exe().context("cannot locate current executable")?;
    Command::new(exe)
        .spawn()
        .context("failed to relaunch after update")?;
    Ok(())
}

/// Open the release page in the default browser (manual-download fallback).
pub fn open_release_page(page_url: &str) {
    let _ = Command::new("cmd")
        .args(["/C", "start", "", page_url])
        .spawn();
}
