use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{Connection, params};
use serde::Serialize;

pub const DEFAULT_PRICE_MODE: &str = "avg_24h_price";

#[derive(Clone, Debug, Serialize)]
pub struct ItemPrice {
    pub id: String,
    pub name: String,
    pub short_name: Option<String>,
    pub normalized_name: Option<String>,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub icon_path: Option<String>,
    pub grid_image_path: Option<String>,
    pub base_price: Option<i64>,
    pub avg_24h_price: Option<i64>,
    pub last_low_price: Option<i64>,
    pub trader_sell_price: Option<i64>,
    pub updated_at: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceMode {
    Avg24h,
    LastLow,
    TraderSell,
    Base,
}

impl PriceMode {
    pub const ALL: [PriceMode; 4] = [
        PriceMode::Avg24h,
        PriceMode::LastLow,
        PriceMode::TraderSell,
        PriceMode::Base,
    ];

    pub fn key(self) -> &'static str {
        match self {
            PriceMode::Avg24h => "avg_24h_price",
            PriceMode::LastLow => "last_low_price",
            PriceMode::TraderSell => "trader_sell_price",
            PriceMode::Base => "base_price",
        }
    }

    pub fn from_key(key: &str) -> Self {
        match key {
            "last_low_price" => PriceMode::LastLow,
            "trader_sell_price" => PriceMode::TraderSell,
            "base_price" => PriceMode::Base,
            _ => PriceMode::Avg24h,
        }
    }

    pub fn value(self, item: &ItemPrice) -> Option<i64> {
        match self {
            PriceMode::Avg24h => item.avg_24h_price,
            PriceMode::LastLow => item.last_low_price,
            PriceMode::TraderSell => item.trader_sell_price,
            PriceMode::Base => item.base_price,
        }
    }
}

pub fn initialize(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create data directory: {}", parent.display()))?;
    }

    let conn = Connection::open(path)
        .with_context(|| format!("failed to open database: {}", path.display()))?;

    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS items (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            short_name TEXT,
            normalized_name TEXT,
            width INTEGER,
            height INTEGER,
            icon_path TEXT,
            grid_image_path TEXT,
            base_price INTEGER,
            avg_24h_price INTEGER,
            last_low_price INTEGER,
            trader_sell_price INTEGER,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        INSERT OR IGNORE INTO app_settings(key, value)
        VALUES ('selected_price_mode', 'avg_24h_price');
        ",
    )
    .context("failed to initialize database schema")?;

    Ok(())
}

pub fn upsert_items(path: &Path, items: &[ItemPrice], fetched_at: &str) -> Result<()> {
    let mut conn = Connection::open(path)
        .with_context(|| format!("failed to open database: {}", path.display()))?;
    let tx = conn
        .transaction()
        .context("failed to start database transaction")?;

    {
        let mut stmt = tx
            .prepare(
                "
                INSERT INTO items (
                    id,
                    name,
                    short_name,
                    normalized_name,
                    width,
                    height,
                    icon_path,
                    grid_image_path,
                    base_price,
                    avg_24h_price,
                    last_low_price,
                    trader_sell_price,
                    updated_at
                )
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    short_name = excluded.short_name,
                    normalized_name = excluded.normalized_name,
                    width = excluded.width,
                    height = excluded.height,
                    icon_path = excluded.icon_path,
                    grid_image_path = excluded.grid_image_path,
                    base_price = excluded.base_price,
                    avg_24h_price = excluded.avg_24h_price,
                    last_low_price = excluded.last_low_price,
                    trader_sell_price = excluded.trader_sell_price,
                    updated_at = excluded.updated_at
                ",
            )
            .context("failed to prepare item upsert statement")?;

        for item in items {
            stmt.execute(params![
                item.id,
                item.name,
                item.short_name,
                item.normalized_name,
                item.width,
                item.height,
                item.icon_path,
                item.grid_image_path,
                item.base_price,
                item.avg_24h_price,
                item.last_low_price,
                item.trader_sell_price,
                item.updated_at,
            ])
            .with_context(|| format!("failed to save item: {}", item.id))?;
        }
    }

    tx.execute(
        "
        INSERT INTO app_settings(key, value)
        VALUES ('last_price_update_at', ?1)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        ",
        params![fetched_at],
    )
    .context("failed to save last price update time")?;

    tx.execute(
        "
        INSERT OR IGNORE INTO app_settings(key, value)
        VALUES ('selected_price_source', 'tarkov.dev')
        ",
        [],
    )
    .context("failed to save selected price source")?;

    tx.commit().context("failed to commit item update")?;
    Ok(())
}

pub fn load_items(path: &Path, limit: usize) -> Result<Vec<ItemPrice>> {
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open database: {}", path.display()))?;
    let mut stmt = conn
        .prepare(
            "
            SELECT
                id,
                name,
                short_name,
                normalized_name,
                width,
                height,
                icon_path,
                grid_image_path,
                base_price,
                avg_24h_price,
                last_low_price,
                trader_sell_price,
                updated_at
            FROM items
            ORDER BY COALESCE(avg_24h_price, last_low_price, trader_sell_price, base_price, 0) DESC,
                     name ASC
            LIMIT ?1
            ",
        )
        .context("failed to prepare item load statement")?;

    let rows = stmt
        .query_map([limit as i64], |row| {
            Ok(ItemPrice {
                id: row.get(0)?,
                name: row.get(1)?,
                short_name: row.get(2)?,
                normalized_name: row.get(3)?,
                width: row.get(4)?,
                height: row.get(5)?,
                icon_path: row.get(6)?,
                grid_image_path: row.get(7)?,
                base_price: row.get(8)?,
                avg_24h_price: row.get(9)?,
                last_low_price: row.get(10)?,
                trader_sell_price: row.get(11)?,
                updated_at: row.get(12)?,
            })
        })
        .context("failed to load items")?;

    let mut items = Vec::new();
    for row in rows {
        items.push(row.context("failed to read item row")?);
    }
    Ok(items)
}

pub fn load_all_items(path: &Path) -> Result<Vec<ItemPrice>> {
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open database: {}", path.display()))?;
    let mut stmt = conn
        .prepare(
            "
            SELECT
                id,
                name,
                short_name,
                normalized_name,
                width,
                height,
                icon_path,
                grid_image_path,
                base_price,
                avg_24h_price,
                last_low_price,
                trader_sell_price,
                updated_at
            FROM items
            ORDER BY name ASC
            ",
        )
        .context("failed to prepare all item load statement")?;

    let rows = stmt
        .query_map([], |row| {
            Ok(ItemPrice {
                id: row.get(0)?,
                name: row.get(1)?,
                short_name: row.get(2)?,
                normalized_name: row.get(3)?,
                width: row.get(4)?,
                height: row.get(5)?,
                icon_path: row.get(6)?,
                grid_image_path: row.get(7)?,
                base_price: row.get(8)?,
                avg_24h_price: row.get(9)?,
                last_low_price: row.get(10)?,
                trader_sell_price: row.get(11)?,
                updated_at: row.get(12)?,
            })
        })
        .context("failed to load all items")?;

    let mut items = Vec::new();
    for row in rows {
        items.push(row.context("failed to read item row")?);
    }
    Ok(items)
}

pub fn item_count(path: &Path) -> Result<i64> {
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open database: {}", path.display()))?;
    conn.query_row("SELECT COUNT(*) FROM items", [], |row| row.get(0))
        .context("failed to count items")
}

pub fn get_setting(path: &Path, key: &str) -> Result<Option<String>> {
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open database: {}", path.display()))?;
    let result = conn.query_row(
        "SELECT value FROM app_settings WHERE key = ?1",
        params![key],
        |row| row.get(0),
    );

    match result {
        Ok(value) => Ok(Some(value)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(err) => Err(err).with_context(|| format!("failed to read setting: {key}")),
    }
}

pub fn set_setting(path: &Path, key: &str, value: &str) -> Result<()> {
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open database: {}", path.display()))?;
    conn.execute(
        "
        INSERT INTO app_settings(key, value)
        VALUES (?1, ?2)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        ",
        params![key, value],
    )
    .with_context(|| format!("failed to save setting: {key}"))?;
    Ok(())
}
