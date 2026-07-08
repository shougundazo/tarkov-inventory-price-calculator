mod asset_cache;
mod db;
mod ocr;
mod price_api;
mod recognition;
mod update;

use std::path::{Path, PathBuf};
use std::thread;

use anyhow::{Context, Result, anyhow};
use arboard::Clipboard;
use chrono::{DateTime, Local};
use crossbeam_channel::{Receiver, Sender, unbounded};
use db::{ItemPrice, PriceMode};
use eframe::egui::{self, ColorImage, RichText, TextureHandle};
use image::RgbaImage;
use recognition::{ItemCandidateBox, RecognitionSettings, RecognitionSummary, RecognizedItem};

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|arg| arg == "--sync-assets") {
        if let Err(err) = run_asset_sync_cli() {
            eprintln!("asset sync failed: {err:#}");
            std::process::exit(1);
        }
        return Ok(());
    }

    if let Some(index) = args.iter().position(|arg| arg == "--debug-ocr") {
        let Some(path) = args.get(index + 1) else {
            eprintln!("usage: Main.exe --debug-ocr <image-path>");
            std::process::exit(2);
        };
        if let Err(err) = run_debug_ocr_cli(Path::new(path)) {
            eprintln!("ocr debug failed: {err:#}");
            std::process::exit(1);
        }
        return Ok(());
    }

    if let Some(index) = args.iter().position(|arg| arg == "--recognize") {
        let Some(path) = args.get(index + 1) else {
            eprintln!("usage: Main.exe --recognize <image-path> [--debug-overlay <output-png>]");
            std::process::exit(2);
        };
        let debug_overlay_path = args
            .iter()
            .position(|arg| arg == "--debug-overlay")
            .and_then(|index| args.get(index + 1))
            .map(PathBuf::from);

        if let Err(err) = run_recognition_cli(Path::new(path), debug_overlay_path.as_deref()) {
            eprintln!("recognition failed: {err:#}");
            std::process::exit(1);
        }
        return Ok(());
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1160.0, 780.0])
            .with_min_inner_size([920.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Tarkov Inventory Price Calculator",
        native_options,
        Box::new(|cc| Ok(Box::new(TarkovApp::new(cc)))),
    )
}

fn run_asset_sync_cli() -> Result<()> {
    let db_path = database_path();
    db::initialize(&db_path)?;
    let summary = update_prices(&db_path)?;

    println!("saved_items={}", summary.saved_items);
    println!("item_folders={}", summary.item_folders);
    println!("downloaded_images={}", summary.downloaded_images);
    println!("skipped_images={}", summary.skipped_images);
    println!("failed_images={}", summary.failed_images);
    println!("last_price_update_at={}", summary.fetched_at);

    match ocr::LabelReader::load(&models_dir()) {
        Ok(_) => println!("ocr_models=ready"),
        Err(err) => println!("ocr_models=failed ({err:#})"),
    }

    Ok(())
}

fn run_debug_ocr_cli(path: &Path) -> Result<()> {
    let (_, image, _) = load_color_image_from_path(path)?;
    let lines = recognition::debug_ocr_lines(&models_dir(), &image);
    println!("text_lines={}", lines.len());
    for (text, x, y, width, height) in lines {
        println!("@{x},{y} {width}x{height} \"{text}\"");
    }
    Ok(())
}

fn run_recognition_cli(path: &Path, debug_overlay_path: Option<&Path>) -> Result<()> {
    let db_path = database_path();
    db::initialize(&db_path)?;
    let (_, image, _) = load_color_image_from_path(path)?;
    let summary = recognition::recognize_inventory_image(
        &db_path,
        &data_dir(),
        &models_dir(),
        &image,
        PriceMode::Avg24h,
        RecognitionSettings::default(),
    )?;

    println!("detected_items={}", summary.detected_items.len());
    println!("candidate_regions={}", summary.candidate_regions);
    println!("item_candidate_boxes={}", summary.item_candidates.len());
    println!("reference_items={}", summary.reference_items);

    for item in summary.detected_items.iter().take(30) {
        let (unit_price, total_price) = recognition_price(PriceMode::Avg24h, item);
        let position = item
            .positions
            .first()
            .map(|(x, y, width, height)| format!("@{x},{y} {width}x{height}"))
            .unwrap_or_else(|| "@-".to_owned());
        println!(
            "{} x{} confidence={:.2} {} unit={} total={} ocr=\"{}\"",
            item.item.name,
            item.quantity,
            item.confidence,
            position,
            format_roubles(unit_price),
            format_roubles(total_price),
            item.ocr_text.as_deref().unwrap_or("-")
        );
    }

    if let Some(path) = debug_overlay_path {
        save_recognition_overlay(&image, &summary, path)?;
        println!("debug_overlay={}", path.display());
    }

    Ok(())
}

fn save_recognition_overlay(
    source: &RgbaImage,
    summary: &RecognitionSummary,
    path: &Path,
) -> Result<()> {
    let mut image = source.clone();
    for candidate in summary.item_candidates.iter().take(120) {
        draw_box(&mut image, candidate, [255, 210, 60, 255], 3);
    }
    for item in &summary.detected_items {
        for (x, y, width, height) in item.positions.iter().take(4) {
            draw_rectangle(&mut image, *x, *y, *width, *height, [80, 235, 130, 255], 4);
        }
    }

    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    image
        .save(path)
        .with_context(|| format!("failed to save {}", path.display()))?;
    Ok(())
}

struct TarkovApp {
    db_path: PathBuf,
    items: Vec<ItemPrice>,
    item_count: i64,
    price_mode: PriceMode,
    language: UiLanguage,
    last_price_update_at: Option<String>,
    loaded_image: Option<RgbaImage>,
    image_texture: Option<TextureHandle>,
    image_name: Option<String>,
    image_size: Option<[usize; 2]>,
    preview_zoom: f32,
    status: AppStatus,
    is_updating_prices: bool,
    is_recognizing: bool,
    recognition_summary: Option<RecognitionSummary>,
    pending_update: Option<update::ReleaseInfo>,
    is_applying_update: bool,
    tx: Sender<WorkerMessage>,
    rx: Receiver<WorkerMessage>,
}

enum WorkerMessage {
    PriceUpdateFinished(Result<PriceUpdateSummary>),
    RecognitionFinished(Result<RecognitionSummary>),
    UpdateAvailable(update::ReleaseInfo),
    UpdateFailed(String),
}

struct PriceUpdateSummary {
    fetched_at: String,
    saved_items: usize,
    item_folders: usize,
    downloaded_images: usize,
    skipped_images: usize,
    failed_images: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UiLanguage {
    Japanese,
    English,
}

impl UiLanguage {
    const ALL: [UiLanguage; 2] = [UiLanguage::Japanese, UiLanguage::English];

    fn key(self) -> &'static str {
        match self {
            UiLanguage::Japanese => "ja",
            UiLanguage::English => "en",
        }
    }

    fn label(self) -> &'static str {
        match self {
            UiLanguage::Japanese => "日本語",
            UiLanguage::English => "English",
        }
    }

    fn from_key(value: &str) -> Self {
        match value {
            "en" => UiLanguage::English,
            _ => UiLanguage::Japanese,
        }
    }
}

#[derive(Clone, Debug)]
struct AppStatus {
    ja: String,
    en: String,
}

impl AppStatus {
    fn new(ja: impl Into<String>, en: impl Into<String>) -> Self {
        Self {
            ja: ja.into(),
            en: en.into(),
        }
    }

    fn text(&self, language: UiLanguage) -> &str {
        match language {
            UiLanguage::Japanese => &self.ja,
            UiLanguage::English => &self.en,
        }
    }
}

impl TarkovApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_fonts(&cc.egui_ctx);

        let db_path = database_path();
        let (tx, rx) = unbounded();
        let mut status = AppStatus::new(
            "準備完了。価格更新でローカルDBを作成できます。",
            "Ready. Update prices to build the local database.",
        );

        if let Err(err) = db::initialize(&db_path) {
            status = AppStatus::new(
                format!("データベース初期化に失敗しました: {err:#}"),
                format!("Database setup failed: {err:#}"),
            );
        }

        let language = db::get_setting(&db_path, "ui_language")
            .ok()
            .flatten()
            .map(|value| UiLanguage::from_key(&value))
            .unwrap_or(UiLanguage::Japanese);
        let price_mode = db::get_setting(&db_path, "selected_price_mode")
            .ok()
            .flatten()
            .map(|value| PriceMode::from_key(&value))
            .unwrap_or_else(|| PriceMode::from_key(db::DEFAULT_PRICE_MODE));
        let last_price_update_at = db::get_setting(&db_path, "last_price_update_at")
            .ok()
            .flatten();
        let items = db::load_items(&db_path, 80).unwrap_or_default();
        let item_count = db::item_count(&db_path).unwrap_or(0);

        if item_count > 0 {
            status = AppStatus::new(
                format!("ローカルDBから{item_count}件のキャッシュ済みアイテムを読み込みました。"),
                format!("Loaded {item_count} cached items from the local database."),
            );
        }

        let mut app = Self {
            db_path,
            items,
            item_count,
            price_mode,
            language,
            last_price_update_at,
            loaded_image: None,
            image_texture: None,
            image_name: None,
            image_size: None,
            preview_zoom: 1.0,
            status,
            is_updating_prices: false,
            is_recognizing: false,
            recognition_summary: None,
            pending_update: None,
            is_applying_update: false,
            tx,
            rx,
        };

        // First run (fresh install): the local database is empty, so fetch
        // prices and item images automatically.
        if item_count == 0 {
            app.status = AppStatus::new(
                "初回セットアップ: tarkov.dev から価格データを取得します...",
                "First-time setup: fetching price data from tarkov.dev...",
            );
            app.start_price_update();
        }

        // Check GitHub for a newer release in the background so startup is not
        // delayed. A failed check is ignored (the user can't act on it anyway).
        let update_tx = app.tx.clone();
        thread::spawn(move || {
            if let Ok(Some(info)) = update::check_latest() {
                let _ = update_tx.send(WorkerMessage::UpdateAvailable(info));
            }
        });

        app
    }

    fn refresh_items(&mut self) {
        match db::load_items(&self.db_path, 80) {
            Ok(items) => self.items = items,
            Err(err) => {
                self.status = AppStatus::new(
                    format!("ローカルアイテムの読み込みに失敗しました: {err:#}"),
                    format!("Failed to load local items: {err:#}"),
                );
            }
        }

        self.item_count = db::item_count(&self.db_path).unwrap_or(0);
        self.last_price_update_at = db::get_setting(&self.db_path, "last_price_update_at")
            .ok()
            .flatten();
    }

    fn start_price_update(&mut self) {
        if self.is_updating_prices {
            return;
        }

        self.is_updating_prices = true;
        self.status = AppStatus::new(
            "tarkov.dev から価格とアイテム画像を更新しています...",
            "Updating prices and item images from tarkov.dev...",
        );

        let db_path = self.db_path.clone();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let result = update_prices(&db_path);
            let _ = tx.send(WorkerMessage::PriceUpdateFinished(result));
        });
    }

    fn start_recognition(&mut self) {
        if self.is_recognizing {
            return;
        }

        let Some(image) = self.loaded_image.clone() else {
            self.status = AppStatus::new("先に画像を選択してください。", "Select an image first.");
            return;
        };

        self.is_recognizing = true;
        self.recognition_summary = None;
        self.status = AppStatus::new(
            "画像からアイテムを認識しています...",
            "Recognizing items from the image...",
        );

        let db_path = self.db_path.clone();
        let data_dir = data_dir();
        let models_dir = models_dir();
        let price_mode = self.price_mode;
        let settings = RecognitionSettings::default();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let result = recognition::recognize_inventory_image(
                &db_path,
                &data_dir,
                &models_dir,
                &image,
                price_mode,
                settings,
            );
            let _ = tx.send(WorkerMessage::RecognitionFinished(result));
        });
    }

    fn handle_worker_messages(&mut self, ctx: &egui::Context) {
        while let Ok(message) = self.rx.try_recv() {
            match message {
                WorkerMessage::PriceUpdateFinished(result) => {
                    self.is_updating_prices = false;
                    match result {
                        Ok(summary) => {
                            self.status = AppStatus::new(
                                format!(
                                    "{}件のアイテム、{}個のフォルダ、{}枚の画像を保存しました。{}枚はスキップ、{}枚は失敗です。",
                                    summary.saved_items,
                                    summary.item_folders,
                                    summary.downloaded_images,
                                    summary.skipped_images,
                                    summary.failed_images
                                ),
                                format!(
                                    "Saved {} items, {} folders, {} downloaded images, {} skipped, {} failed.",
                                    summary.saved_items,
                                    summary.item_folders,
                                    summary.downloaded_images,
                                    summary.skipped_images,
                                    summary.failed_images
                                ),
                            );
                            self.last_price_update_at = Some(summary.fetched_at);
                            self.refresh_items();
                        }
                        Err(err) => {
                            self.refresh_items();
                            self.status = AppStatus::new(
                                format!(
                                    "価格更新に失敗しました。{}件のローカルキャッシュを表示しています。{err:#}",
                                    self.item_count
                                ),
                                format!(
                                    "Price update failed. Showing {} cached local items. {err:#}",
                                    self.item_count
                                ),
                            );
                        }
                    }
                }
                WorkerMessage::RecognitionFinished(result) => {
                    self.is_recognizing = false;
                    match result {
                        Ok(summary) => {
                            self.status = recognition_status(&summary);
                            self.set_preview_overlay(ctx, &summary);
                            self.recognition_summary = Some(summary);
                        }
                        Err(err) => {
                            self.status = AppStatus::new(
                                format!("画像認識に失敗しました: {err:#}"),
                                format!("Recognition failed: {err:#}"),
                            );
                        }
                    }
                }
                WorkerMessage::UpdateAvailable(info) => {
                    self.pending_update = Some(info);
                }
                WorkerMessage::UpdateFailed(message) => {
                    self.is_applying_update = false;
                    self.pending_update = None;
                    self.status = AppStatus::new(
                        format!(
                            "自動更新に失敗しました。ブラウザで開いた配布ページから手動で更新してください。{message}"
                        ),
                        format!(
                            "Auto-update failed. Please update manually from the release page opened in your browser. {message}"
                        ),
                    );
                }
            }
        }
    }

    fn start_apply_update(&mut self) {
        let Some(info) = self.pending_update.clone() else {
            return;
        };
        if self.is_applying_update {
            return;
        }
        self.is_applying_update = true;

        let tx = self.tx.clone();
        thread::spawn(move || match update::apply_update(&info) {
            // The updated executable has been relaunched; close this instance.
            Ok(()) => std::process::exit(0),
            Err(err) => {
                update::open_release_page(&info.page_url);
                let _ = tx.send(WorkerMessage::UpdateFailed(format!("{err:#}")));
            }
        });
    }

    fn load_image_file(&mut self, ctx: &egui::Context, path: &Path) {
        match load_color_image_from_path(path) {
            Ok((image, rgba, size)) => {
                self.image_name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned());
                self.loaded_image = Some(rgba);
                self.preview_zoom = 1.0;
                self.set_preview_image(ctx, image, size);
                self.status = AppStatus::new(
                    "画像を読み込みました。認識を開始します。",
                    "Image loaded. Starting recognition.",
                );
                self.start_recognition();
            }
            Err(err) => {
                self.status = AppStatus::new(
                    format!("画像の読み込みに失敗しました: {err:#}"),
                    format!("Image load failed: {err:#}"),
                );
            }
        }
    }

    fn load_clipboard_image(&mut self, ctx: &egui::Context) {
        match load_color_image_from_clipboard() {
            Ok((image, rgba, size)) => {
                self.image_name = Some(match self.language {
                    UiLanguage::Japanese => "クリップボード画像".to_owned(),
                    UiLanguage::English => "Clipboard image".to_owned(),
                });
                self.loaded_image = Some(rgba);
                self.preview_zoom = 1.0;
                self.set_preview_image(ctx, image, size);
                self.status = AppStatus::new(
                    "クリップボード画像を読み込みました。認識を開始します。",
                    "Clipboard image loaded. Starting recognition.",
                );
                self.start_recognition();
            }
            Err(err) => {
                self.status = AppStatus::new(
                    format!("クリップボード画像を取得できませんでした: {err:#}"),
                    format!("Clipboard image not available: {err:#}"),
                );
            }
        }
    }

    fn set_language(&mut self, language: UiLanguage) {
        if self.language == language {
            return;
        }

        self.language = language;
        if let Err(err) = db::set_setting(&self.db_path, "ui_language", language.key()) {
            self.status = AppStatus::new(
                format!("言語設定の保存に失敗しました: {err:#}"),
                format!("Failed to save language setting: {err:#}"),
            );
        }
    }

    fn recognition_items(&self) -> &[RecognizedItem] {
        self.recognition_summary
            .as_ref()
            .map(|summary| summary.detected_items.as_slice())
            .unwrap_or(&[])
    }

    fn recognition_total(&self) -> i64 {
        self.recognition_items()
            .iter()
            .filter_map(|item| recognition_price(self.price_mode, item).1)
            .sum()
    }

    fn set_preview_image(&mut self, ctx: &egui::Context, image: ColorImage, size: [usize; 2]) {
        self.image_size = Some(size);
        self.image_texture = Some(ctx.load_texture("inventory_preview", image, Default::default()));
    }

    fn set_preview_overlay(&mut self, ctx: &egui::Context, summary: &RecognitionSummary) {
        let Some(source) = &self.loaded_image else {
            return;
        };

        let mut image = source.clone();
        for candidate in summary.item_candidates.iter().take(80) {
            draw_box(&mut image, candidate, [255, 210, 60, 255], 3);
        }
        for item in &summary.detected_items {
            for (x, y, width, height) in item.positions.iter().take(4) {
                draw_rectangle(&mut image, *x, *y, *width, *height, [80, 235, 130, 255], 4);
            }
        }

        let size = [image.width() as usize, image.height() as usize];
        self.set_preview_image(ctx, rgba_to_color_image(&image), size);
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped_files = ctx.input(|input| input.raw.dropped_files.clone());
        for file in dropped_files {
            if let Some(path) = file.path {
                self.load_image_file(ctx, &path);
                return;
            }
        }
    }

    fn draw_update_dialog(&mut self, ctx: &egui::Context) {
        let Some(info) = self.pending_update.clone() else {
            return;
        };

        egui::Window::new(t(self.language, "update_title"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(match self.language {
                    UiLanguage::Japanese => {
                        format!("新しいバージョン {} が公開されています。", info.version)
                    }
                    UiLanguage::English => {
                        format!("A new version {} is available.", info.version)
                    }
                });

                let notes = info.notes.trim();
                if !notes.is_empty() {
                    ui.add_space(4.0);
                    egui::ScrollArea::vertical()
                        .id_salt("update_notes")
                        .max_height(160.0)
                        .show(ui, |ui| {
                            ui.label(notes);
                        });
                }

                ui.add_space(8.0);
                if self.is_applying_update {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(t(self.language, "update_downloading"));
                    });
                    ctx.request_repaint_after(std::time::Duration::from_millis(250));
                } else {
                    ui.horizontal(|ui| {
                        if ui.button(t(self.language, "update_yes")).clicked() {
                            self.start_apply_update();
                        }
                        if ui.button(t(self.language, "update_later")).clicked() {
                            self.pending_update = None;
                        }
                    });
                }
            });
    }
}

impl eframe::App for TarkovApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_worker_messages(ctx);
        self.handle_dropped_files(ctx);
        self.draw_update_dialog(ctx);

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Tarkov Inventory Price Calculator");
                ui.separator();
                ui.label(format!(
                    "{}: {}",
                    t(self.language, "local_db"),
                    self.item_count
                ));
                ui.separator();
                ui.label(format!(
                    "{}: {}",
                    t(self.language, "last_update"),
                    format_update_time(self.last_price_update_at.as_deref(), self.language)
                ));
                ui.separator();
                ui.label(t(self.language, "language"));
                egui::ComboBox::from_id_salt("ui_language")
                    .selected_text(self.language.label())
                    .show_ui(ui, |ui| {
                        for language in UiLanguage::ALL {
                            if ui
                                .selectable_label(self.language == language, language.label())
                                .clicked()
                            {
                                self.set_language(language);
                            }
                        }
                    });
            });
        });

        egui::SidePanel::left("input_panel")
            .resizable(true)
            .min_width(320.0)
            .default_width(380.0)
            .show(ctx, |ui| {
                ui.heading(t(self.language, "image_input"));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button(t(self.language, "select_file")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                            .pick_file()
                        {
                            self.load_image_file(ctx, &path);
                        }
                    }

                    if ui.button(t(self.language, "read_clipboard")).clicked() {
                        self.load_clipboard_image(ctx);
                    }
                });

                ui.add_space(12.0);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_min_height(250.0);
                    if let Some((texture_id, texture_size)) = self
                        .image_texture
                        .as_ref()
                        .map(|texture| (texture.id(), texture.size_vec2()))
                    {
                        let available = ui.available_width().max(120.0);
                        // Base scale fits the image to the panel width and a
                        // 260px height; the user's wheel zoom multiplies it.
                        let base_scale = (available / texture_size.x)
                            .min(260.0 / texture_size.y)
                            .min(1.0);
                        let size = texture_size * base_scale * self.preview_zoom;

                        let scroll_output = egui::ScrollArea::both()
                            .max_height(300.0)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.image((texture_id, size))
                            });

                        // Zoom around the pointer when the wheel scrolls over
                        // the preview.
                        if scroll_output.inner.hovered() {
                            let scroll = ui.input(|input| input.raw_scroll_delta.y);
                            if scroll != 0.0 {
                                let factor = (scroll * 0.0015).exp();
                                self.preview_zoom = (self.preview_zoom * factor).clamp(1.0, 8.0);
                            }
                        }

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(format!("{:.0}%", self.preview_zoom * 100.0));
                            if ui.small_button(t(self.language, "zoom_reset")).clicked() {
                                self.preview_zoom = 1.0;
                            }
                            ui.label(t(self.language, "zoom_hint"));
                        });
                    } else {
                        ui.vertical_centered(|ui| {
                            ui.add_space(8.0);
                            ui.label(RichText::new(t(self.language, "drop_image")).strong());
                            ui.label("PNG / JPG / JPEG / WEBP");
                            ui.add_space(90.0);
                            ui.label(t(self.language, "no_image"));
                            ui.add_space(90.0);
                        });
                    }
                });

                if let (Some(name), Some(size)) = (&self.image_name, self.image_size) {
                    ui.add_space(8.0);
                    ui.label(format!("{}: {name}", t(self.language, "image")));
                    ui.label(format!(
                        "{}: {} x {}",
                        t(self.language, "size"),
                        size[0],
                        size[1]
                    ));
                }

                ui.separator();
                ui.heading(t(self.language, "recognition"));

                let button_text = if self.is_recognizing {
                    t(self.language, "recognizing")
                } else if self.recognition_summary.is_some() {
                    t(self.language, "redetect")
                } else {
                    t(self.language, "start_recognition")
                };
                if ui
                    .add_enabled(
                        self.loaded_image.is_some() && !self.is_recognizing,
                        egui::Button::new(button_text),
                    )
                    .clicked()
                {
                    self.start_recognition();
                }
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.label(self.status.text(self.language));
            ui.separator();

            ui.horizontal(|ui| {
                ui.heading(t(self.language, "recognition_results"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            self.loaded_image.is_some() && !self.is_recognizing,
                            egui::Button::new(t(self.language, "redetect")),
                        )
                        .clicked()
                    {
                        self.start_recognition();
                    }
                });
            });
            self.draw_recognition_results(ui);

            ui.separator();

            ui.horizontal(|ui| {
                ui.heading(t(self.language, "price_data"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let button = egui::Button::new(if self.is_updating_prices {
                        t(self.language, "updating")
                    } else {
                        t(self.language, "update_prices")
                    });
                    if ui.add_enabled(!self.is_updating_prices, button).clicked() {
                        self.start_price_update();
                    }
                });
            });

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label(format!("{}:", t(self.language, "price_mode")));
                for mode in PriceMode::ALL {
                    let changed = ui
                        .radio_value(
                            &mut self.price_mode,
                            mode,
                            price_mode_label(mode, self.language),
                        )
                        .changed();
                    if changed {
                        if let Err(err) =
                            db::set_setting(&self.db_path, "selected_price_mode", mode.key())
                        {
                            self.status = AppStatus::new(
                                format!("価格基準の保存に失敗しました: {err:#}"),
                                format!("Failed to save price mode: {err:#}"),
                            );
                        }
                    }
                }
            });

            ui.separator();
            self.draw_price_table(ui);
        });

        if self.is_updating_prices || self.is_recognizing {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }
}

impl TarkovApp {
    fn draw_recognition_results(&self, ui: &mut egui::Ui) {
        if self.is_recognizing {
            ui.label(t(self.language, "recognizing_wait"));
            return;
        }

        let Some(summary) = &self.recognition_summary else {
            ui.label(t(self.language, "no_recognition_yet"));
            return;
        };

        if summary.detected_items.is_empty() {
            ui.label(t(self.language, "no_detected_items"));
            ui.label(format!(
                "{}: {} / {}: {} / {}: {}",
                t(self.language, "candidate_boxes"),
                summary.item_candidates.len(),
                t(self.language, "scanned_regions"),
                summary.candidate_regions,
                t(self.language, "reference_items"),
                summary.reference_items
            ));
            return;
        }

        ui.label(recognition_sentence(self.language, &summary.detected_items));
        ui.add_space(6.0);

        // Cap the results list height and make it scroll so a large haul does
        // not push the total and price table off-screen.
        egui::ScrollArea::vertical()
            .id_salt("recognition_results_scroll")
            .max_height(320.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                egui::Grid::new("recognition_results_grid")
                    .striped(true)
                    .num_columns(5)
                    .spacing([18.0, 6.0])
                    .show(ui, |ui| {
                        ui.strong(t(self.language, "item"));
                        ui.strong(t(self.language, "quantity"));
                        ui.strong(t(self.language, "unit_price"));
                        ui.strong(t(self.language, "subtotal"));
                        ui.strong(t(self.language, "confidence_col"));
                        ui.end_row();

                        for item in &summary.detected_items {
                            let (unit_price, total_price) =
                                recognition_price(self.price_mode, item);
                            ui.label(&item.item.name);
                            ui.label(item.quantity.to_string());
                            ui.label(format_roubles(unit_price));
                            ui.label(format_roubles(total_price));
                            ui.label(format!("{:.0}%", item.confidence * 100.0));
                            ui.end_row();
                        }
                    });
            });

        ui.add_space(8.0);
        ui.heading(format!(
            "{}: {}",
            t(self.language, "estimated_total"),
            format_roubles(Some(self.recognition_total()))
        ));
        ui.label(format!(
            "{}: {} / {}: {} / {}: {}",
            t(self.language, "candidate_boxes"),
            summary.item_candidates.len(),
            t(self.language, "scanned_regions"),
            summary.candidate_regions,
            t(self.language, "reference_items"),
            summary.reference_items
        ));
    }

    fn draw_price_table(&self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("items_grid")
                .striped(true)
                .num_columns(6)
                .spacing([18.0, 6.0])
                .show(ui, |ui| {
                    ui.strong(t(self.language, "item"));
                    ui.strong(t(self.language, "short"));
                    ui.strong(t(self.language, "size"));
                    ui.strong(t(self.language, "selected_price"));
                    ui.strong(t(self.language, "base"));
                    ui.strong(t(self.language, "updated"));
                    ui.end_row();

                    if self.items.is_empty() {
                        ui.label(t(self.language, "no_local_price_data"));
                        ui.label("");
                        ui.label("");
                        ui.label("");
                        ui.label("");
                        ui.label("");
                        ui.end_row();
                    }

                    for item in &self.items {
                        ui.label(&item.name);
                        ui.label(item.short_name.as_deref().unwrap_or("-"));
                        ui.label(format!(
                            "{} x {}",
                            item.width.unwrap_or_default(),
                            item.height.unwrap_or_default()
                        ));
                        ui.label(format_roubles(self.price_mode.value(item)));
                        ui.label(format_roubles(item.base_price));
                        ui.label(
                            item.updated_at
                                .as_deref()
                                .map(|value| format_api_time(value, self.language))
                                .unwrap_or_else(|| "-".to_owned()),
                        );
                        ui.end_row();
                    }
                });
        });
    }
}

fn configure_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let font_candidates = [
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\YuGothM.ttc",
        "C:\\Windows\\Fonts\\msgothic.ttc",
    ];

    for path in font_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "japanese_ui".to_owned(),
                egui::FontData::from_owned(bytes).into(),
            );

            if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                family.insert(0, "japanese_ui".to_owned());
            }
            if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
                family.insert(0, "japanese_ui".to_owned());
            }
            break;
        }
    }

    ctx.set_fonts(fonts);
}

fn update_prices(db_path: &Path) -> Result<PriceUpdateSummary> {
    let mut update = price_api::fetch_items()?;
    let saved_items = update.items.len();
    let data_dir = db_path.parent().unwrap_or_else(|| Path::new("data"));
    let asset_summary =
        asset_cache::sync_item_asset_cache(&data_dir.join("items"), &mut update.items)
            .context("failed to sync item image cache")?;
    db::upsert_items(db_path, &update.items, &update.fetched_at)?;

    Ok(PriceUpdateSummary {
        fetched_at: update.fetched_at,
        saved_items,
        item_folders: asset_summary.item_folders,
        downloaded_images: asset_summary.downloaded_images,
        skipped_images: asset_summary.skipped_images,
        failed_images: asset_summary.failed_images,
    })
}

fn database_path() -> PathBuf {
    data_dir().join("tarkov_prices.sqlite")
}

fn data_dir() -> PathBuf {
    let dir = user_data_dir().join("data");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn models_dir() -> PathBuf {
    let dir = user_data_dir().join("models");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Root directory for read/write app data (price DB, item images, OCR models).
///
/// In debug builds this stays alongside the source tree so development uses the
/// checked-in `data/` and `models/`. In release builds the installed executable
/// may live in a read-only or per-update location, so writable data goes to the
/// user's roaming app-data folder instead.
fn user_data_dir() -> PathBuf {
    if cfg!(debug_assertions) {
        return PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    }

    if let Some(dirs) = directories::ProjectDirs::from("", "", "TarkovInventoryPriceCalculator") {
        // `data_dir()` already ends in `...\<app>\data`; take its parent as the
        // app root so `data/` and `models/` sit side by side under it.
        return dirs
            .data_dir()
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| dirs.data_dir().to_path_buf());
    }

    // Fallback: next to the executable (mirrors the previous behaviour).
    std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."))
}

fn load_color_image_from_path(path: &Path) -> Result<(ColorImage, RgbaImage, [usize; 2])> {
    let rgba = image::open(path)
        .with_context(|| format!("failed to decode image: {}", path.display()))?
        .to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    let color = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
    Ok((color, rgba, size))
}

fn load_color_image_from_clipboard() -> Result<(ColorImage, RgbaImage, [usize; 2])> {
    let mut clipboard = Clipboard::new().context("failed to open clipboard")?;
    let image = clipboard
        .get_image()
        .context("clipboard does not contain an image")?;
    let size = [image.width, image.height];
    let rgba = RgbaImage::from_raw(
        image.width as u32,
        image.height as u32,
        image.bytes.into_owned(),
    )
    .ok_or_else(|| anyhow!("clipboard image bytes were not RGBA"))?;
    let color = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
    Ok((color, rgba, size))
}

fn rgba_to_color_image(image: &RgbaImage) -> ColorImage {
    ColorImage::from_rgba_unmultiplied(
        [image.width() as usize, image.height() as usize],
        image.as_raw(),
    )
}

fn draw_box(image: &mut RgbaImage, candidate: &ItemCandidateBox, color: [u8; 4], thickness: u32) {
    let area_cells = candidate.cols.saturating_mul(candidate.rows);
    let adjusted_thickness = thickness
        .saturating_add((area_cells >= 12) as u32)
        .saturating_add((candidate.score >= 14.0) as u32);
    draw_rectangle(
        image,
        candidate.x,
        candidate.y,
        candidate.width,
        candidate.height,
        color,
        adjusted_thickness,
    );
}

fn draw_rectangle(
    image: &mut RgbaImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    color: [u8; 4],
    thickness: u32,
) {
    if width == 0 || height == 0 || image.width() == 0 || image.height() == 0 {
        return;
    }

    let x1 = x.min(image.width().saturating_sub(1));
    let y1 = y.min(image.height().saturating_sub(1));
    let x2 = x.saturating_add(width).min(image.width().saturating_sub(1));
    let y2 = y
        .saturating_add(height)
        .min(image.height().saturating_sub(1));
    if x2 <= x1 || y2 <= y1 {
        return;
    }

    let thickness = thickness.max(1);
    for offset in 0..thickness {
        let top = y1.saturating_add(offset).min(y2);
        let bottom = y2.saturating_sub(offset).max(y1);
        for px in x1..=x2 {
            image.put_pixel(px, top, image::Rgba(color));
            image.put_pixel(px, bottom, image::Rgba(color));
        }

        let left = x1.saturating_add(offset).min(x2);
        let right = x2.saturating_sub(offset).max(x1);
        for py in y1..=y2 {
            image.put_pixel(left, py, image::Rgba(color));
            image.put_pixel(right, py, image::Rgba(color));
        }
    }
}

fn recognition_status(summary: &RecognitionSummary) -> AppStatus {
    if summary.detected_items.is_empty() {
        return AppStatus::new(
            "アイテムを検出できませんでした。セルサイズや信頼度を調整して再実行してください。",
            "No items were detected. Try re-detecting with a clearer crop.",
        );
    }

    let names = detected_names(&summary.detected_items);
    AppStatus::new(
        format!("{names} が検出されました。予想価格は以下の通りです。"),
        format!("Detected {names}. Estimated prices are below."),
    )
}

fn recognition_sentence(language: UiLanguage, items: &[RecognizedItem]) -> String {
    let names = detected_names(items);
    match language {
        UiLanguage::Japanese => format!("{names} が検出されました。予想価格は以下の通りです。"),
        UiLanguage::English => format!("Detected {names}. Estimated prices are below."),
    }
}

fn detected_names(items: &[RecognizedItem]) -> String {
    let mut names: Vec<String> = items
        .iter()
        .take(3)
        .map(|item| item.item.name.clone())
        .collect();
    if items.len() > 3 {
        names.push("...".to_owned());
    }
    names.join(", ")
}

fn recognition_price(price_mode: PriceMode, item: &RecognizedItem) -> (Option<i64>, Option<i64>) {
    let unit_price = price_mode.value(&item.item);
    let total_price = unit_price.map(|price| price.saturating_mul(item.quantity as i64));
    (unit_price, total_price)
}

fn price_mode_label(mode: PriceMode, language: UiLanguage) -> &'static str {
    match (mode, language) {
        (PriceMode::Avg24h, UiLanguage::Japanese) => "Flea 24時間平均",
        (PriceMode::LastLow, UiLanguage::Japanese) => "Flea 最安値",
        (PriceMode::TraderSell, UiLanguage::Japanese) => "Trader売却価格",
        (PriceMode::Base, UiLanguage::Japanese) => "Base Price",
        (PriceMode::Avg24h, UiLanguage::English) => "Flea 24h Avg",
        (PriceMode::LastLow, UiLanguage::English) => "Flea Last Low",
        (PriceMode::TraderSell, UiLanguage::English) => "Best Trader Sell",
        (PriceMode::Base, UiLanguage::English) => "Base Price",
    }
}

fn format_roubles(value: Option<i64>) -> String {
    match value {
        Some(value) => format!("{} RUB", format_number(value)),
        None => "-".to_owned(),
    }
}

fn format_number(value: i64) -> String {
    let mut digits = value.abs().to_string();
    let mut parts = Vec::new();
    while digits.len() > 3 {
        let split = digits.split_off(digits.len() - 3);
        parts.push(split);
    }
    parts.push(digits);
    parts.reverse();
    let formatted = parts.join(",");
    if value < 0 {
        format!("-{formatted}")
    } else {
        formatted
    }
}

fn format_update_time(value: Option<&str>, language: UiLanguage) -> String {
    value
        .and_then(|value| DateTime::parse_from_rfc3339(value).ok())
        .map(|dt| {
            dt.with_timezone(&Local)
                .format(match language {
                    UiLanguage::Japanese => "%Y/%m/%d %H:%M",
                    UiLanguage::English => "%Y-%m-%d %H:%M",
                })
                .to_string()
        })
        .unwrap_or_else(|| t(language, "not_fetched").to_owned())
}

fn format_api_time(value: &str, language: UiLanguage) -> String {
    DateTime::parse_from_rfc3339(value)
        .map(|dt| {
            dt.with_timezone(&Local)
                .format(match language {
                    UiLanguage::Japanese => "%Y/%m/%d %H:%M",
                    UiLanguage::English => "%Y-%m-%d %H:%M",
                })
                .to_string()
        })
        .unwrap_or_else(|_| value.to_owned())
}

fn t(language: UiLanguage, key: &str) -> &'static str {
    match (language, key) {
        (UiLanguage::Japanese, "local_db") => "ローカルDB",
        (UiLanguage::English, "local_db") => "Local DB",
        (UiLanguage::Japanese, "last_update") => "最終更新",
        (UiLanguage::English, "last_update") => "Last update",
        (UiLanguage::Japanese, "language") => "言語",
        (UiLanguage::English, "language") => "Language",
        (UiLanguage::Japanese, "image_input") => "画像入力",
        (UiLanguage::English, "image_input") => "Image Input",
        (UiLanguage::Japanese, "select_file") => "ファイル選択",
        (UiLanguage::English, "select_file") => "Select File",
        (UiLanguage::Japanese, "read_clipboard") => "クリップボード",
        (UiLanguage::English, "read_clipboard") => "Read Clipboard",
        (UiLanguage::Japanese, "drop_image") => "インベントリ画像をここにドロップ",
        (UiLanguage::English, "drop_image") => "Drop an inventory image here",
        (UiLanguage::Japanese, "no_image") => "画像未選択",
        (UiLanguage::English, "no_image") => "No image loaded",
        (UiLanguage::Japanese, "zoom_reset") => "リセット",
        (UiLanguage::English, "zoom_reset") => "Reset",
        (UiLanguage::Japanese, "zoom_hint") => "ホイールで拡大",
        (UiLanguage::English, "zoom_hint") => "Scroll to zoom",
        (UiLanguage::Japanese, "update_title") => "アップデート",
        (UiLanguage::English, "update_title") => "Update Available",
        (UiLanguage::Japanese, "update_yes") => "はい、更新する",
        (UiLanguage::English, "update_yes") => "Yes, update",
        (UiLanguage::Japanese, "update_later") => "後で",
        (UiLanguage::English, "update_later") => "Later",
        (UiLanguage::Japanese, "update_downloading") => "更新をダウンロード中...",
        (UiLanguage::English, "update_downloading") => "Downloading update...",
        (UiLanguage::Japanese, "image") => "画像",
        (UiLanguage::English, "image") => "Image",
        (UiLanguage::Japanese, "size") => "サイズ",
        (UiLanguage::English, "size") => "Size",
        (UiLanguage::Japanese, "recognition") => "画像認識",
        (UiLanguage::English, "recognition") => "Recognition",
        (UiLanguage::Japanese, "start_recognition") => "認識開始",
        (UiLanguage::English, "start_recognition") => "Start Recognition",
        (UiLanguage::Japanese, "redetect") => "再検出",
        (UiLanguage::English, "redetect") => "Re-detect",
        (UiLanguage::Japanese, "recognizing") => "認識中...",
        (UiLanguage::English, "recognizing") => "Recognizing...",
        (UiLanguage::Japanese, "recognizing_wait") => "認識中です...",
        (UiLanguage::English, "recognizing_wait") => "Recognition is running...",
        (UiLanguage::Japanese, "recognition_results") => "認識結果",
        (UiLanguage::English, "recognition_results") => "Recognition Results",
        (UiLanguage::Japanese, "no_recognition_yet") => {
            "画像を選択すると認識結果がここに表示されます。"
        }
        (UiLanguage::English, "no_recognition_yet") => {
            "Select an image to show recognition results here."
        }
        (UiLanguage::Japanese, "no_detected_items") => "アイテムを検出できませんでした。",
        (UiLanguage::English, "no_detected_items") => "No items were detected.",
        (UiLanguage::Japanese, "candidate_boxes") => "候補枠",
        (UiLanguage::English, "candidate_boxes") => "Candidate boxes",
        (UiLanguage::Japanese, "scanned_regions") => "走査領域",
        (UiLanguage::English, "scanned_regions") => "Scanned regions",
        (UiLanguage::Japanese, "reference_items") => "参照アイテム",
        (UiLanguage::English, "reference_items") => "Reference items",
        (UiLanguage::Japanese, "item") => "アイテム",
        (UiLanguage::English, "item") => "Item",
        (UiLanguage::Japanese, "quantity") => "数量",
        (UiLanguage::English, "quantity") => "Qty",
        (UiLanguage::Japanese, "unit_price") => "単価",
        (UiLanguage::English, "unit_price") => "Unit Price",
        (UiLanguage::Japanese, "subtotal") => "小計",
        (UiLanguage::English, "subtotal") => "Subtotal",
        (UiLanguage::Japanese, "confidence_col") => "一致度",
        (UiLanguage::English, "confidence_col") => "Confidence",
        (UiLanguage::Japanese, "estimated_total") => "予想合計金額",
        (UiLanguage::English, "estimated_total") => "Estimated Total",
        (UiLanguage::Japanese, "price_data") => "価格データ",
        (UiLanguage::English, "price_data") => "Price Data",
        (UiLanguage::Japanese, "update_prices") => "価格更新",
        (UiLanguage::English, "update_prices") => "Update Prices",
        (UiLanguage::Japanese, "updating") => "更新中...",
        (UiLanguage::English, "updating") => "Updating...",
        (UiLanguage::Japanese, "price_mode") => "価格基準",
        (UiLanguage::English, "price_mode") => "Price mode",
        (UiLanguage::Japanese, "short") => "略称",
        (UiLanguage::English, "short") => "Short",
        (UiLanguage::Japanese, "selected_price") => "選択価格",
        (UiLanguage::English, "selected_price") => "Selected Price",
        (UiLanguage::Japanese, "base") => "基準価格",
        (UiLanguage::English, "base") => "Base",
        (UiLanguage::Japanese, "updated") => "更新日時",
        (UiLanguage::English, "updated") => "Updated",
        (UiLanguage::Japanese, "no_local_price_data") => "ローカル価格データがありません。",
        (UiLanguage::English, "no_local_price_data") => "No local price data yet.",
        (UiLanguage::Japanese, "not_fetched") => "未取得",
        (UiLanguage::English, "not_fetched") => "Not fetched",
        _ => "",
    }
}
