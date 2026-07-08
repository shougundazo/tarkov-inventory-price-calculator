use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::db::ItemPrice;

const DOWNLOAD_WORKERS: usize = 8;

#[derive(Debug, Default)]
pub struct AssetCacheSummary {
    pub item_folders: usize,
    pub queued_images: usize,
    pub downloaded_images: usize,
    pub skipped_images: usize,
    pub failed_images: usize,
    pub errors: Vec<String>,
}

#[derive(Clone)]
struct DownloadJob {
    label: String,
    url: String,
    path: PathBuf,
}

#[derive(Debug)]
enum DownloadOutcome {
    Downloaded,
    Skipped,
    Failed(String),
}

#[derive(Serialize)]
struct MetadataFile<'a> {
    id: &'a str,
    name: &'a str,
    short_name: Option<&'a str>,
    normalized_name: Option<&'a str>,
    size: ItemSize,
    source: SourceLinks<'a>,
    local_files: LocalFiles,
    price: PriceFile,
    updated_at: Option<&'a str>,
}

#[derive(Serialize)]
struct ItemSize {
    width: Option<i64>,
    height: Option<i64>,
}

#[derive(Serialize)]
struct SourceLinks<'a> {
    source_name: &'static str,
    icon_url: Option<&'a str>,
    grid_image_url: Option<&'a str>,
}

#[derive(Serialize)]
struct LocalFiles {
    icon: Option<String>,
    grid_image: Option<String>,
    training_dir: String,
}

#[derive(Serialize, Clone)]
struct PriceFile {
    source_name: &'static str,
    base_price: Option<i64>,
    avg_24h_price: Option<i64>,
    last_low_price: Option<i64>,
    trader_sell_price: Option<i64>,
}

pub fn sync_item_asset_cache(
    base_dir: &Path,
    items: &mut [ItemPrice],
) -> Result<AssetCacheSummary> {
    fs::create_dir_all(base_dir)
        .with_context(|| format!("failed to create asset directory: {}", base_dir.display()))?;

    let mut summary = AssetCacheSummary::default();
    let mut jobs = Vec::new();

    for item in items {
        let original_icon_url = item.icon_path.clone();
        let original_grid_url = item.grid_image_path.clone();
        let item_dir = base_dir.join(item_folder_name(item));
        let training_dir = item_dir.join("training");

        fs::create_dir_all(&training_dir).with_context(|| {
            format!(
                "failed to create item training directory: {}",
                training_dir.display()
            )
        })?;

        let icon_path = original_icon_url
            .as_deref()
            .map(|_| training_dir.join("icon.webp"));
        let grid_path = original_grid_url
            .as_deref()
            .map(|_| training_dir.join("grid.webp"));

        let local_files = LocalFiles {
            icon: icon_path.as_ref().map(|path| path_string(path)),
            grid_image: grid_path.as_ref().map(|path| path_string(path)),
            training_dir: path_string(&training_dir),
        };

        let price = PriceFile {
            source_name: "tarkov.dev",
            base_price: item.base_price,
            avg_24h_price: item.avg_24h_price,
            last_low_price: item.last_low_price,
            trader_sell_price: item.trader_sell_price,
        };

        let metadata = MetadataFile {
            id: &item.id,
            name: &item.name,
            short_name: item.short_name.as_deref(),
            normalized_name: item.normalized_name.as_deref(),
            size: ItemSize {
                width: item.width,
                height: item.height,
            },
            source: SourceLinks {
                source_name: "tarkov.dev",
                icon_url: original_icon_url.as_deref(),
                grid_image_url: original_grid_url.as_deref(),
            },
            local_files,
            price: price.clone(),
            updated_at: item.updated_at.as_deref(),
        };

        write_json(&item_dir.join("metadata.json"), &metadata)?;
        write_json(&item_dir.join("price.json"), &price)?;

        if let (Some(url), Some(path)) = (original_icon_url.clone(), icon_path) {
            jobs.push(DownloadJob {
                label: format!("{} icon", item.id),
                url,
                path,
            });
        }

        if let (Some(url), Some(path)) = (original_grid_url.clone(), grid_path) {
            jobs.push(DownloadJob {
                label: format!("{} grid", item.id),
                url,
                path,
            });
        }

        item.icon_path = metadata.local_files.icon;
        item.grid_image_path = metadata.local_files.grid_image;
        summary.item_folders += 1;
    }

    summary.queued_images = jobs.len();
    run_downloads(jobs, &mut summary)?;
    Ok(summary)
}

fn run_downloads(jobs: Vec<DownloadJob>, summary: &mut AssetCacheSummary) -> Result<()> {
    let queue = Arc::new(Mutex::new(VecDeque::from(jobs)));
    let results = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();

    for _ in 0..DOWNLOAD_WORKERS {
        let queue = Arc::clone(&queue);
        let results = Arc::clone(&results);

        handles.push(thread::spawn(move || {
            let client = reqwest::blocking::Client::builder()
                .user_agent("tarkov-inventory-price-calculator/0.1")
                .build();

            let client = match client {
                Ok(client) => client,
                Err(err) => {
                    results.lock().expect("result mutex poisoned").push((
                        "http client".to_owned(),
                        DownloadOutcome::Failed(err.to_string()),
                    ));
                    return;
                }
            };

            loop {
                let job = {
                    let mut queue = queue.lock().expect("queue mutex poisoned");
                    queue.pop_front()
                };

                let Some(job) = job else {
                    break;
                };

                let outcome = download_one(&client, &job);
                results
                    .lock()
                    .expect("result mutex poisoned")
                    .push((job.label, outcome));
            }
        }));
    }

    for handle in handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("asset download worker thread panicked"))?;
    }

    let results = Arc::try_unwrap(results)
        .map_err(|_| anyhow::anyhow!("asset download results still in use"))?
        .into_inner()
        .map_err(|_| anyhow::anyhow!("asset download results mutex poisoned"))?;

    for (label, outcome) in results {
        match outcome {
            DownloadOutcome::Downloaded => summary.downloaded_images += 1,
            DownloadOutcome::Skipped => summary.skipped_images += 1,
            DownloadOutcome::Failed(err) => {
                summary.failed_images += 1;
                if summary.errors.len() < 20 {
                    summary.errors.push(format!("{label}: {err}"));
                }
            }
        }
    }

    Ok(())
}

fn download_one(client: &reqwest::blocking::Client, job: &DownloadJob) -> DownloadOutcome {
    if job.path.exists() && job.path.metadata().is_ok_and(|metadata| metadata.len() > 0) {
        return DownloadOutcome::Skipped;
    }

    let Some(parent) = job.path.parent() else {
        return DownloadOutcome::Failed("download path has no parent".to_owned());
    };

    if let Err(err) = fs::create_dir_all(parent) {
        return DownloadOutcome::Failed(format!("failed to create directory: {err}"));
    }

    let response = match client.get(&job.url).send() {
        Ok(response) => response,
        Err(err) => return DownloadOutcome::Failed(format!("request failed: {err}")),
    };

    let response = match response.error_for_status() {
        Ok(response) => response,
        Err(err) => return DownloadOutcome::Failed(format!("bad status: {err}")),
    };

    let bytes = match response.bytes() {
        Ok(bytes) => bytes,
        Err(err) => return DownloadOutcome::Failed(format!("failed to read bytes: {err}")),
    };

    if let Err(err) = fs::write(&job.path, &bytes) {
        return DownloadOutcome::Failed(format!("failed to write file: {err}"));
    }

    DownloadOutcome::Downloaded
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let json = serde_json::to_vec_pretty(value)
        .with_context(|| format!("failed to serialize json: {}", path.display()))?;
    fs::write(path, json).with_context(|| format!("failed to write json: {}", path.display()))?;
    Ok(())
}

fn item_folder_name(item: &ItemPrice) -> String {
    let source = item
        .normalized_name
        .as_deref()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(&item.name);

    let mut safe = String::with_capacity(source.len());
    let mut last_was_dash = false;

    for ch in source.chars().flat_map(char::to_lowercase) {
        let mapped = if ch.is_ascii_alphanumeric() { ch } else { '-' };

        if mapped == '-' {
            if !last_was_dash {
                safe.push('-');
            }
            last_was_dash = true;
        } else {
            safe.push(mapped);
            last_was_dash = false;
        }
    }

    let safe = safe.trim_matches('-');
    let mut safe = if safe.is_empty() {
        "item".to_owned()
    } else {
        safe.to_owned()
    };

    truncate_at_char_boundary(&mut safe, 90);
    format!("{safe}__{}", item.id)
}

fn truncate_at_char_boundary(value: &mut String, max_len: usize) {
    if value.len() <= max_len {
        return;
    }

    let mut split_at = max_len;
    while !value.is_char_boundary(split_at) {
        split_at -= 1;
    }
    value.truncate(split_at);
    while value.ends_with('-') {
        value.pop();
    }
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}
