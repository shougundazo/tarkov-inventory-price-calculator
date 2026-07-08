use anyhow::{Context, Result, anyhow};
use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};

use crate::db::ItemPrice;

const TARKOV_API_URL: &str = "https://api.tarkov.dev/graphql";

const ITEMS_QUERY: &str = r#"
query TarkovItems {
  items {
    id
    name
    shortName
    normalizedName
    width
    height
    iconLink
    gridImageLink
    basePrice
    avg24hPrice
    lastLowPrice
    updated
    sellFor {
      priceRUB
      source
    }
  }
}
"#;

#[derive(Debug)]
pub struct PriceUpdate {
    pub fetched_at: String,
    pub items: Vec<ItemPrice>,
}

#[derive(Serialize)]
struct GraphqlRequest<'a> {
    query: &'a str,
}

#[derive(Deserialize)]
struct GraphqlResponse {
    data: Option<GraphqlData>,
    errors: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct GraphqlData {
    items: Vec<ApiItem>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ApiItem {
    id: String,
    name: String,
    short_name: Option<String>,
    normalized_name: Option<String>,
    width: Option<i64>,
    height: Option<i64>,
    icon_link: Option<String>,
    grid_image_link: Option<String>,
    base_price: Option<i64>,
    avg24h_price: Option<i64>,
    last_low_price: Option<i64>,
    updated: Option<String>,
    #[serde(default)]
    sell_for: Vec<ApiSellFor>,
}

#[derive(Deserialize)]
struct ApiSellFor {
    #[serde(rename = "priceRUB")]
    price_rub: Option<i64>,
    source: Option<String>,
}

pub fn fetch_items() -> Result<PriceUpdate> {
    let client = reqwest::blocking::Client::builder()
        .user_agent("tarkov-inventory-price-calculator/0.1")
        .build()
        .context("failed to build HTTP client")?;

    let response = client
        .post(TARKOV_API_URL)
        .json(&GraphqlRequest { query: ITEMS_QUERY })
        .send()
        .context("failed to call tarkov.dev API")?
        .error_for_status()
        .context("tarkov.dev API returned an error status")?
        .json::<GraphqlResponse>()
        .context("failed to parse tarkov.dev API response")?;

    if let Some(errors) = response.errors {
        return Err(anyhow!("tarkov.dev GraphQL error: {errors}"));
    }

    let data = response
        .data
        .ok_or_else(|| anyhow!("tarkov.dev response did not include data"))?;

    let fetched_at = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    let items = data.items.into_iter().map(ItemPrice::from).collect();

    Ok(PriceUpdate { fetched_at, items })
}

impl From<ApiItem> for ItemPrice {
    fn from(value: ApiItem) -> Self {
        let trader_sell_price = value
            .sell_for
            .iter()
            .filter(|sell| {
                sell.source
                    .as_deref()
                    .is_some_and(|source| source != "fleaMarket")
            })
            .filter_map(|sell| sell.price_rub)
            .max();

        Self {
            id: value.id,
            name: value.name,
            short_name: value.short_name,
            normalized_name: value.normalized_name,
            width: value.width,
            height: value.height,
            icon_path: value.icon_link,
            grid_image_path: value.grid_image_link,
            base_price: value.base_price,
            avg_24h_price: value.avg24h_price,
            last_low_price: value.last_low_price,
            trader_sell_price,
            updated_at: value.updated,
        }
    }
}
