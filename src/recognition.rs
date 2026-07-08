use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use image::RgbaImage;

use crate::db::{self, ItemPrice, PriceMode};
use crate::ocr::{self, LabelReader};

const OCR_MATCH_WEIGHT: f32 = 0.20;
const OCR_LABEL_BAND_RATIO: f32 = 0.30;
const OCR_LABEL_BAND_MIN: u32 = 14;
const OCR_LABEL_BAND_MAX: u32 = 44;
const TEXT_SCAN_SCALE: f32 = 2.5;
const TEXT_SCAN_TILE: u32 = 640;
const TEXT_SCAN_TILE_OVERLAP: u32 = 56;
const TEXT_MATCH_MIN: f32 = 0.80;
const TEXT_CONFLICT_MIN: f32 = 0.65;
const TEXT_CHOSEN_MAX: f32 = 0.30;
// Grid-path picks without OCR corroboration are the main false-positive
// source; demand a near-certain image-similarity score from them.
const GRID_SCORE_MIN: f32 = 0.90;

const HASH_SIDE: u32 = 16;
const HASH_BITS: usize = (HASH_SIDE * HASH_SIDE) as usize;
const COLOR_SIDE: u32 = 24;
const COLOR_PIXELS: usize = (COLOR_SIDE * COLOR_SIDE) as usize;
const COLOR_VALUES: usize = (COLOR_SIDE * COLOR_SIDE * 3) as usize;
const MAX_DETECTIONS: usize = 30;
const MAX_GRID_REGIONS: usize = 72;
const MAX_SELECTED_SLOT_REGIONS: usize = 36;
const OCCUPIED_CELL_THRESHOLD: f32 = 10.0;
const GRID_CELL_OFFSETS: [i32; 9] = [0, -2, 2, -4, 4, -6, 6, -8, 8];
const SLOT_SHAPES: [(u32, u32); 7] = [(1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (4, 1), (2, 2)];
const OUTER_SLOT_SHAPES: [(u32, u32); 12] = [
    (1, 1),
    (2, 1),
    (1, 2),
    (2, 2),
    (3, 1),
    (1, 3),
    (4, 1),
    (1, 4),
    (5, 2),
    (2, 5),
    (3, 2),
    (2, 3),
];
const MAX_SLOT_REGIONS_PER_CELL: usize = 160;
const SLOT_LINE_THRESHOLD: f32 = 13.8;
const OUTER_SLOT_LINE_THRESHOLD: f32 = 10.6;

#[derive(Clone, Debug)]
pub struct RecognitionSettings {
    pub cell_size: u32,
    pub confidence_threshold: f32,
}

impl Default for RecognitionSettings {
    fn default() -> Self {
        Self {
            cell_size: 63,
            confidence_threshold: 0.80,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RecognitionSummary {
    pub detected_items: Vec<RecognizedItem>,
    pub item_candidates: Vec<ItemCandidateBox>,
    pub candidate_regions: usize,
    pub reference_items: usize,
}

#[derive(Clone, Debug)]
pub struct ItemCandidateBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub rows: u32,
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct RecognizedItem {
    pub item: ItemPrice,
    pub quantity: usize,
    pub confidence: f32,
    pub unit_price: Option<i64>,
    pub total_price: Option<i64>,
    pub positions: Vec<(u32, u32, u32, u32)>,
    pub ocr_text: Option<String>,
}

#[derive(Clone)]
struct ReferenceItem {
    item: ItemPrice,
    width_cells: u32,
    height_cells: u32,
    signature: ImageSignature,
}

#[derive(Clone)]
struct ImageSignature {
    bits: [u64; 4],
    detail: f32,
    color: Box<[f32; COLOR_VALUES]>,
    edge: Box<[f32; COLOR_PIXELS]>,
}

#[derive(Clone)]
struct Candidate {
    reference: ReferenceItem,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    score: f32,
    ocr_text: Option<String>,
    text_anchored: bool,
    label_center: Option<(u32, u32)>,
}

struct OcrContext<'a> {
    reader: Option<&'a LabelReader>,
    cache: HashMap<(u32, u32, u32, u32), Option<String>>,
    text_best: HashMap<String, f32>,
}

impl<'a> OcrContext<'a> {
    fn new(reader: Option<&'a LabelReader>) -> Self {
        Self {
            reader,
            cache: HashMap::new(),
            text_best: HashMap::new(),
        }
    }

    /// Best short_name match score of `text` across all reference items.
    fn best_reference_match(&mut self, text: &str, references: &[ReferenceItem]) -> f32 {
        if let Some(best) = self.text_best.get(text) {
            return *best;
        }
        let best = references
            .iter()
            .filter_map(|reference| reference.item.short_name.as_deref())
            .map(|short| ocr::short_name_score(text, short))
            .fold(0.0_f32, f32::max);
        self.text_best.insert(text.to_owned(), best);
        best
    }

    /// OCR the short-name label band at the top of an item window.
    fn label_for_window(
        &mut self,
        image: &RgbaImage,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Option<String> {
        let reader = self.reader?;
        if width < 24 || height < 20 {
            return None;
        }

        self.cache
            .entry((x, y, width, height))
            .or_insert_with(|| {
                let band_height = ((height as f32 * OCR_LABEL_BAND_RATIO) as u32)
                    .clamp(OCR_LABEL_BAND_MIN, OCR_LABEL_BAND_MAX)
                    .min(height);
                let crop = image::imageops::crop_imm(image, x, y, width, band_height).to_image();
                reader.read_label(&crop)
            })
            .clone()
    }
}

/// OCR corroboration is only trustworthy when the label has enough characters
/// to be distinctive — a 1-2 char read trivially "matches" 1-2 char short
/// names ("T" -> the 5.45 T tracer round).
fn trusted_ocr_agreement(ocr_text: Option<&str>, short_name: Option<&str>) -> bool {
    let (Some(text), Some(short)) = (ocr_text, short_name) else {
        return false;
    };
    if text.chars().filter(|ch| ch.is_alphanumeric()).count() < 3 {
        return false;
    }
    ocr::short_name_score(text, short) >= 0.80
}

fn ocr_boosted_score(raw_score: f32, ocr_text: Option<&str>, short_name: Option<&str>) -> f32 {
    let (Some(text), Some(short)) = (ocr_text, short_name) else {
        return raw_score;
    };
    let matched = ocr::short_name_score(text, short);
    // A weak partial match must not drag borderline image scores over the
    // acceptance threshold; only boost on confident text agreement.
    if matched < 0.80 {
        return raw_score;
    }
    (raw_score + matched * OCR_MATCH_WEIGHT).clamp(0.0, 1.0)
}

/// An image-similarity pick is contradicted when its own label text clearly
/// names a different item: the text barely matches the chosen item but
/// strongly matches some other reference.
fn ocr_contradicts_choice(
    ocr_context: &mut OcrContext,
    references: &[ReferenceItem],
    ocr_text: Option<&str>,
    chosen_short_name: Option<&str>,
) -> bool {
    let Some(text) = ocr_text else {
        return false;
    };
    let chosen = chosen_short_name
        .map(|short| ocr::short_name_score(text, short))
        .unwrap_or(0.0);
    if chosen > TEXT_CHOSEN_MAX {
        return false;
    }
    ocr_context.best_reference_match(text, references) >= TEXT_CONFLICT_MIN
}

/// OCR small overlapping tiles instead of the whole screenshot at once —
/// the detection model loses tiny item labels at full-screen resolution.
/// Returns text lines (as per-word boxes) in full-image coordinates.
fn read_text_lines_tiled(reader: &LabelReader, image: &RgbaImage) -> Vec<Vec<ocr::TextRegion>> {
    // Skip the right-hand stash and the top/bottom UI bars up front — but
    // only on full game screenshots; cropped regions are scanned in full.
    let (max_x, min_y, max_y) = match full_screenshot_scale(image.width(), image.height()) {
        Some(scale) => (
            ((image.width() as f32) * 0.615).round() as u32,
            (52.0 * scale) as u32,
            image.height().saturating_sub((96.0 * scale) as u32),
        ),
        None => (image.width(), 0, image.height()),
    };
    if max_x == 0 || max_y <= min_y {
        return Vec::new();
    }

    let step = TEXT_SCAN_TILE.saturating_sub(TEXT_SCAN_TILE_OVERLAP).max(1);
    let mut lines: Vec<Vec<ocr::TextRegion>> = Vec::new();
    let mut line_meta: Vec<(String, u32, u32, u32, u32)> = Vec::new();

    let mut tile_y = min_y;
    loop {
        let mut tile_x = 0;
        loop {
            let tile_width = TEXT_SCAN_TILE.min(max_x - tile_x);
            let tile_height = TEXT_SCAN_TILE.min(max_y - tile_y);
            if tile_width >= 48 && tile_height >= 24 {
                let crop =
                    image::imageops::crop_imm(image, tile_x, tile_y, tile_width, tile_height)
                        .to_image();
                for mut line in reader.read_text_lines(&crop, TEXT_SCAN_SCALE) {
                    for word in &mut line {
                        word.x += tile_x;
                        word.y += tile_y;
                    }
                    let joined = line
                        .iter()
                        .map(|word| word.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let (line_x, line_y, line_width, line_height) = words_union_rect(&line);
                    // An overlapping line with contained text is the same
                    // label seen from a neighbouring tile, possibly clipped
                    // ("LPHA" vs "ALPHA") — keep the longer, more complete
                    // read. Overlapping lines with unrelated text are kept:
                    // they are different reads of a crowded label row and the
                    // window resolution sorts them out.
                    let overlapping = line_meta.iter().position(|(text, x, y, width, height)| {
                        let intersection = rect_intersection_area(
                            *x,
                            *y,
                            *width,
                            *height,
                            line_x,
                            line_y,
                            line_width,
                            line_height,
                        );
                        let overlaps = intersection * 2
                            > width
                                .saturating_mul(*height)
                                .min(line_width.saturating_mul(line_height));
                        overlaps && (text.contains(&joined) || joined.contains(text.as_str()))
                    });
                    match overlapping {
                        Some(index) => {
                            if joined.len() > line_meta[index].0.len() {
                                line_meta[index] =
                                    (joined, line_x, line_y, line_width, line_height);
                                lines[index] = line;
                            }
                        }
                        None => {
                            line_meta.push((joined, line_x, line_y, line_width, line_height));
                            lines.push(line);
                        }
                    }
                }
            }

            if tile_x + TEXT_SCAN_TILE >= max_x {
                break;
            }
            tile_x += step;
        }
        if tile_y + TEXT_SCAN_TILE >= max_y {
            break;
        }
        tile_y += step;
    }

    lines
}

fn words_union_rect(words: &[ocr::TextRegion]) -> (u32, u32, u32, u32) {
    let mut left = u32::MAX;
    let mut top = u32::MAX;
    let mut right = 0_u32;
    let mut bottom = 0_u32;
    for word in words {
        left = left.min(word.x);
        top = top.min(word.y);
        right = right.max(word.x.saturating_add(word.width));
        bottom = bottom.max(word.y.saturating_add(word.height));
    }
    if left == u32::MAX {
        return (0, 0, 0, 0);
    }
    (left, top, right - left, bottom - top)
}

/// Debug helper: OCR the screenshot and return every recognized text line
/// (joined words plus position) without any matching.
pub fn debug_ocr_lines(models_dir: &Path, image: &RgbaImage) -> Vec<(String, u32, u32, u32, u32)> {
    let Some(reader) = ocr::shared_reader(models_dir) else {
        return Vec::new();
    };
    read_text_lines_tiled(reader, image)
        .into_iter()
        .map(|line| {
            let text = line
                .iter()
                .map(|word| word.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let (x, y, width, height) = words_union_rect(&line);
            (text, x, y, width, height)
        })
        .collect()
}

/// Text-driven detection: OCR the whole (left/center) screenshot once and
/// turn every label that matches a short_name into a candidate directly.
/// Estimate the on-screen grid cell size in pixels. Detected grid regions
/// carry their own cell geometry, which makes this robust across
/// resolutions, UI scales and cropped screenshots.
fn estimate_cell_size(
    regions: &[GridRegion],
    image_width: u32,
    image_height: u32,
    default_cell: u32,
) -> u32 {
    let mut cells: Vec<f32> = regions
        .iter()
        .flat_map(|region| {
            [
                region.width as f32 / region.cols.max(1) as f32,
                region.height as f32 / region.rows.max(1) as f32,
            ]
        })
        .filter(|cell| (28.0..=240.0).contains(cell))
        .collect();

    if cells.is_empty() {
        // No grids found: scale the 1080p default on full screenshots,
        // otherwise assume the default.
        return match full_screenshot_scale(image_width, image_height) {
            Some(scale) => ((default_cell as f32 * scale) as u32).clamp(28, 240),
            None => default_cell,
        };
    }

    cells.sort_by(f32::total_cmp);
    let median = cells[cells.len() / 2].round() as u32;
    // Stay on the calibrated default when the median agrees with it.
    if median.abs_diff(default_cell) <= 6 {
        default_cell
    } else {
        median.clamp(28, 240)
    }
}

fn scan_text_label_candidates(
    image: &RgbaImage,
    references: &[ReferenceItem],
    cell: u32,
    ocr_context: &mut OcrContext,
    candidates: &mut Vec<Candidate>,
) -> usize {
    let Some(reader) = ocr_context.reader else {
        return 0;
    };

    let lines = read_text_lines_tiled(reader, image);
    let mut added = 0;

    // Labels that match some short name exactly, collected up front: when a
    // misread window's lev-1 sibling is one of these, the same item verifiably
    // exists in this screenshot and the rescue can act on a slim margin.
    let mut exact_labels: std::collections::HashSet<String> = std::collections::HashSet::new();
    for line in &lines {
        let line = split_glued_words(line, references);
        for start in 0..line.len() {
            for end in start + 1..=line.len().min(start + 4) {
                let text = line[start..end]
                    .iter()
                    .map(|word| word.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                for reference in references {
                    let Some(short) = reference.item.short_name.as_deref() else {
                        continue;
                    };
                    if ocr::window_pair_score(&text, short) >= 0.999 {
                        exact_labels.insert(ocr::normalize_label(short));
                    }
                }
            }
        }
    }

    for line in &lines {
        let line = split_glued_words(line, references);
        let line = line.as_slice();
        // Score every word window in this line, then resolve overlaps so each
        // word supports at most one detection ("ALPHA GINGY" -> Alpha + Gingy,
        // while "MK 43 MOD1" and "MK 43 MOD1 ..." collapse into one weapon).
        let mut scored: Vec<(usize, usize, Candidate, f32)> = Vec::new();

        for start in 0..line.len() {
            for end in start + 1..=line.len().min(start + 4) {
                let window = &line[start..end];
                let text = window
                    .iter()
                    .map(|word| word.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                // Slot captions and counters are never item labels, whether
                // alone ("SPEC"), repeated ("SPEC SPEC") or multi-word.
                if ocr::is_ui_label(&text) || window.iter().all(|word| ocr::is_ui_label(&word.text))
                {
                    continue;
                }
                let (window_x, window_y, window_width, window_height) = words_union_rect(window);
                if is_candidate_window_noise(
                    image.width(),
                    image.height(),
                    window_x,
                    window_y,
                    window_width,
                    window_height,
                ) {
                    continue;
                }

                let mut best_matched = 0.0_f32;
                for reference in references {
                    let Some(short) = reference.item.short_name.as_deref() else {
                        continue;
                    };
                    best_matched = best_matched.max(ocr::window_pair_score(&text, short));
                }
                if best_matched < TEXT_MATCH_MIN {
                    continue;
                }

                // Several items can share a short name (e.g. "Alpha"), so
                // break ties with image similarity at each estimated box.
                let mut chosen: Option<(&ReferenceItem, f32)> = None;
                for reference in references {
                    let Some(short) = reference.item.short_name.as_deref() else {
                        continue;
                    };
                    if ocr::window_pair_score(&text, short) < best_matched - 0.02 {
                        continue;
                    }
                    let (x, y, width, height) = estimated_item_box(
                        image,
                        reference,
                        cell,
                        window_x,
                        window_y,
                        window_width,
                    );
                    let signature = signature_from_region(image, x, y, width, height);
                    let visual = similarity(&signature, &reference.signature);
                    if chosen.is_none_or(|(_, best_visual)| visual > best_visual) {
                        chosen = Some((reference, visual));
                    }
                }
                let Some((reference, visual)) = chosen else {
                    continue;
                };

                // A one-glyph misread of a short label exactly matches the
                // wrong item ("PPE" -> PPe ammo instead of "Pipe"). When a
                // lev-1 alternative resembles the actual pixels far more,
                // prefer it over the literal text match. Only rescue when the
                // literal match doesn't fit the pixels (sim < 0.80) —
                // near-identical siblings ("Diary"/"SDiary") must not be
                // flipped by similarity noise.
                let window_alnum = text.chars().filter(|ch| ch.is_alphanumeric()).count();
                let (reference, visual, best_matched) = if (3..=6).contains(&window_alnum)
                    && visual < 0.80
                {
                    let mut rescue: Option<(&ReferenceItem, f32, f32)> = None;
                    for other in references {
                        let Some(short) = other.item.short_name.as_deref() else {
                            continue;
                        };
                        if !ocr::short_label_lev1(&text, short) {
                            continue;
                        }
                        let (x, y, width, height) = estimated_item_box(
                            image,
                            other,
                            cell,
                            window_x,
                            window_y,
                            window_width,
                        );
                        let signature = signature_from_region(image, x, y, width, height);
                        let sim = similarity(&signature, &other.signature);
                        // When the rescue item's exact label was read
                        // elsewhere in this screenshot, the item verifiably
                        // exists here and a slim similarity edge suffices.
                        let margin = if exact_labels.contains(&ocr::normalize_label(short)) {
                            0.02
                        } else {
                            0.08
                        };
                        if rescue.is_none_or(|(_, best, _)| sim > best) {
                            rescue = Some((other, sim, margin));
                        }
                    }
                    if std::env::var_os("DEBUG_TEXT").is_some() {
                        if let Some((other, sim, margin)) = rescue {
                            eprintln!(
                                "lev1-rescue check: \"{}\" exact={} sim={:.2} vs {} sim={:.2} margin={:.2}",
                                text, reference.item.name, visual, other.item.name, sim, margin
                            );
                        }
                    }
                    // The rescue must positively fit the pixels, not merely
                    // beat an equally poor literal match.
                    match rescue {
                        Some((other, sim, margin)) if sim >= 0.78 && sim > visual + margin => {
                            (other, sim, 0.85_f32)
                        }
                        _ => (reference, visual, best_matched),
                    }
                } else {
                    (reference, visual, best_matched)
                };

                let (x, y, width, height) =
                    estimated_item_box(image, reference, cell, window_x, window_y, window_width);
                scored.push((
                    start,
                    end,
                    Candidate {
                        reference: reference.clone(),
                        x,
                        y,
                        width,
                        height,
                        score: 0.80 + best_matched * 0.20,
                        ocr_text: Some(text),
                        text_anchored: true,
                        label_center: Some((
                            window_x + window_width / 2,
                            window_y + window_height / 2,
                        )),
                    },
                    visual,
                ));
            }
        }

        // Greedy resolution by matched characters: a near-exact match over a
        // long label ("MCX .300 BLK" -> rifle) must beat an exact match on one
        // of its fragments ("MCX" -> pistol grip).
        let alnum_count = |text: &str| text.chars().filter(|ch| ch.is_alphanumeric()).count();
        let coverage = |entry: &(usize, usize, Candidate, f32)| {
            let window_chars = entry.2.ocr_text.as_deref().map(alnum_count).unwrap_or(0);
            let short_chars = entry
                .2
                .reference
                .item
                .short_name
                .as_deref()
                .map(alnum_count)
                .unwrap_or(0);
            let matched = (entry.2.score - 0.80) / 0.20;
            // Only the characters both sides share can vouch for the match,
            // so a long fuzzy window can't outrank the exact labels inside it.
            matched * window_chars.min(short_chars) as f32
        };
        scored.sort_by(|a, b| {
            coverage(b)
                .total_cmp(&coverage(a))
                .then((a.1 - a.0).cmp(&(b.1 - b.0)))
                .then(b.2.score.total_cmp(&a.2.score))
                .then(b.3.total_cmp(&a.3))
        });
        let debug_text = std::env::var_os("DEBUG_TEXT").is_some();
        let mut used_words = vec![false; line.len()];
        for (start, end, candidate, _) in scored {
            if used_words[start..end].iter().any(|used| *used) {
                if debug_text {
                    eprintln!(
                        "text-reject (words used): \"{}\" -> {}",
                        candidate.ocr_text.as_deref().unwrap_or(""),
                        candidate.reference.item.name
                    );
                }
                continue;
            }
            for used in &mut used_words[start..end] {
                *used = true;
            }
            if debug_text {
                eprintln!(
                    "text-accept: \"{}\" -> {} score={:.2} @{},{} {}x{}",
                    candidate.ocr_text.as_deref().unwrap_or(""),
                    candidate.reference.item.name,
                    candidate.score,
                    candidate.x,
                    candidate.y,
                    candidate.width,
                    candidate.height
                );
            }
            candidates.push(candidate);
            added += 1;
        }
    }

    added
}

/// Two adjacent labels are sometimes glued into one OCR word ("CSAPP-91").
/// When both halves of a clean split are near-exact short names, replace the
/// word with the two halves (box split proportionally).
fn split_glued_words(
    words: &[ocr::TextRegion],
    references: &[ReferenceItem],
) -> Vec<ocr::TextRegion> {
    let best_match = |text: &str| -> f32 {
        references
            .iter()
            .filter_map(|reference| reference.item.short_name.as_deref())
            .map(|short| ocr::window_pair_score(text, short))
            .fold(0.0_f32, f32::max)
    };

    let mut result = Vec::with_capacity(words.len());
    for word in words {
        let chars: Vec<char> = word.text.chars().collect();
        let alnum = chars.iter().filter(|ch| ch.is_alphanumeric()).count();
        // Two glued 3-char labels ("PGWGPU") are the smallest possible case.
        if alnum < 6 || best_match(&word.text) >= 0.90 {
            result.push(word.clone());
            continue;
        }

        let mut best_split: Option<(usize, f32)> = None;
        for split in 3..chars.len().saturating_sub(2) {
            let left: String = chars[..split].iter().collect();
            let right: String = chars[split..].iter().collect();
            if left.chars().filter(|ch| ch.is_alphanumeric()).count() < 3
                || right.chars().filter(|ch| ch.is_alphanumeric()).count() < 3
            {
                continue;
            }
            let pair_min = best_match(&left).min(best_match(&right));
            if pair_min >= 0.96 && best_split.is_none_or(|(_, best)| pair_min > best) {
                best_split = Some((split, pair_min));
            }
        }

        if let Some((split, _)) = best_split {
            let ratio = split as f32 / chars.len() as f32;
            let left_width = ((word.width as f32) * ratio) as u32;
            result.push(ocr::TextRegion {
                text: chars[..split].iter().collect(),
                x: word.x,
                y: word.y,
                width: left_width.max(1),
                height: word.height,
            });
            result.push(ocr::TextRegion {
                text: chars[split..].iter().collect(),
                x: word.x + left_width,
                y: word.y,
                width: word.width.saturating_sub(left_width).max(1),
                height: word.height,
            });
        } else {
            result.push(word.clone());
        }
    }
    result
}

/// The label sits inside the item cell near its top-right corner, so anchor
/// the estimated item box there.
fn estimated_item_box(
    image: &RgbaImage,
    reference: &ReferenceItem,
    cell: u32,
    label_x: u32,
    label_y: u32,
    label_width: u32,
) -> (u32, u32, u32, u32) {
    let box_width = (reference.width_cells * cell).min(image.width());
    let box_height = (reference.height_cells * cell).min(image.height());
    let right = label_x
        .saturating_add(label_width)
        .saturating_add(6)
        .min(image.width());
    let x = right.saturating_sub(box_width);
    let y = label_y.saturating_sub(6);
    (
        x,
        y,
        box_width.min(image.width() - x),
        box_height.min(image.height() - y),
    )
}

#[derive(Clone, Debug)]
struct GridRegion {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    cols: u32,
    rows: u32,
    score: f32,
    line_score: f32,
}

pub fn recognize_inventory_image(
    db_path: &Path,
    data_dir: &Path,
    models_dir: &Path,
    image: &RgbaImage,
    price_mode: PriceMode,
    settings: RecognitionSettings,
) -> Result<RecognitionSummary> {
    let items = db::load_all_items(db_path).context("failed to load local item database")?;
    if items.is_empty() {
        return Err(anyhow!("local item database is empty"));
    }

    let mut ocr_context = OcrContext::new(ocr::shared_reader(models_dir));

    let references = build_references(data_dir, items)?;
    if references.is_empty() {
        return Err(anyhow!("no cached item images were found"));
    }

    let mut candidates = Vec::new();
    // The grid cell is `cell_size` px at 1080p and scales with resolution on
    // full screenshots; cropped images are analysed with the default until
    // detected grid geometry (below) refines it.
    let ui_scale = full_screenshot_scale(image.width(), image.height()).unwrap_or(1.0);
    let cell = ((settings.cell_size as f32 * ui_scale) as u32).clamp(32, 200);

    let grouped = group_references(&references);
    let grid_regions = detect_grid_regions(image, cell);
    let estimated_cell = estimate_cell_size(&grid_regions, image.width(), image.height(), cell);
    let mut item_candidates = Vec::new();
    let mut scanned = 0;
    scanned += scan_text_label_candidates(
        image,
        &references,
        estimated_cell,
        &mut ocr_context,
        &mut candidates,
    );

    // Whole-image matching targets single-item crops. When labels were found,
    // the crop clearly shows labelled inventory cells and this path would only
    // add a duplicate or a false positive on top of them.
    if candidates.is_empty() && image.width() <= cell * 8 && image.height() <= cell * 8 {
        let whole_signature = signature_from_region(image, 0, 0, image.width(), image.height());
        if whole_signature.detail >= 4.0 {
            if let Some(candidate) = best_whole_image_candidate(
                &whole_signature,
                &references,
                image.width(),
                image.height(),
            ) {
                // Whole-image matching has no OCR corroboration, and empty
                // grid crops still reach ~0.88 against some reference; demand
                // a near-certain image match.
                if candidate.score >= 0.90 {
                    candidates.push(candidate);
                }
            }
        }
    }
    if !grid_regions.is_empty() {
        scanned += scan_grid_regions(
            image,
            &references,
            &grouped,
            &settings,
            &grid_regions,
            &mut candidates,
            &mut item_candidates,
            &mut ocr_context,
        );
    }
    add_foreground_item_candidates(image, &mut item_candidates);
    scanned += scan_visual_item_candidates(
        image,
        &references,
        &grouped,
        &settings,
        &item_candidates,
        &mut candidates,
        &mut ocr_context,
    );
    let selected = suppress_overlapping_candidates(candidates);
    let detected_items = aggregate_candidates(selected, price_mode);
    Ok(RecognitionSummary {
        detected_items,
        item_candidates,
        candidate_regions: scanned,
        reference_items: references.len(),
    })
}

fn build_references(data_dir: &Path, items: Vec<ItemPrice>) -> Result<Vec<ReferenceItem>> {
    let lookup = build_asset_lookup(data_dir);
    let mut references = Vec::new();

    for item in items {
        let Some(path) = resolve_grid_image_path(data_dir, &lookup, &item) else {
            continue;
        };

        let image = match image::open(&path) {
            Ok(image) => image.to_rgba8(),
            Err(_) => continue,
        };

        if image.width() < 8 || image.height() < 8 {
            continue;
        }

        let width_cells = item.width.unwrap_or(1).max(1) as u32;
        let height_cells = item.height.unwrap_or(1).max(1) as u32;
        references.push(ReferenceItem {
            item,
            width_cells,
            height_cells,
            signature: signature_from_region(&image, 0, 0, image.width(), image.height()),
        });
    }

    Ok(references)
}

fn build_asset_lookup(data_dir: &Path) -> HashMap<String, PathBuf> {
    let mut lookup = HashMap::new();
    let items_dir = data_dir.join("items");
    let Ok(entries) = std::fs::read_dir(items_dir) else {
        return lookup;
    };

    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }

        let name = entry.file_name().to_string_lossy().to_string();
        let Some((_, id)) = name.rsplit_once("__") else {
            continue;
        };

        let path = entry.path().join("training").join("grid.webp");
        if path.exists() {
            lookup.insert(id.to_owned(), path);
        }
    }

    lookup
}

fn resolve_grid_image_path(
    data_dir: &Path,
    lookup: &HashMap<String, PathBuf>,
    item: &ItemPrice,
) -> Option<PathBuf> {
    if let Some(path) = item.grid_image_path.as_deref() {
        let raw = PathBuf::from(path);
        if raw.exists() {
            return Some(raw);
        }

        let relative = data_dir
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(path);
        if relative.exists() {
            return Some(relative);
        }
    }

    lookup.get(&item.id).cloned()
}

fn group_references(references: &[ReferenceItem]) -> HashMap<(u32, u32), Vec<usize>> {
    let mut grouped: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (index, reference) in references.iter().enumerate() {
        if reference.width_cells <= 8 && reference.height_cells <= 8 {
            grouped
                .entry((reference.width_cells, reference.height_cells))
                .or_default()
                .push(index);
        }
    }
    grouped
}

fn best_whole_image_candidate(
    signature: &ImageSignature,
    references: &[ReferenceItem],
    width: u32,
    height: u32,
) -> Option<Candidate> {
    references
        .iter()
        .map(|reference| Candidate {
            reference: reference.clone(),
            x: 0,
            y: 0,
            width,
            height,
            score: similarity(signature, &reference.signature),
            ocr_text: None,
            text_anchored: false,
            label_center: None,
        })
        .max_by(|a, b| a.score.total_cmp(&b.score))
}

fn scan_grid_regions(
    image: &RgbaImage,
    references: &[ReferenceItem],
    grouped: &HashMap<(u32, u32), Vec<usize>>,
    settings: &RecognitionSettings,
    regions: &[GridRegion],
    candidates: &mut Vec<Candidate>,
    item_candidates: &mut Vec<ItemCandidateBox>,
    ocr_context: &mut OcrContext,
) -> usize {
    let mut scanned = 0;

    for region in regions {
        let cell_details = region_cell_details(image, region);
        let components = occupied_cell_components(&cell_details, region.cols, region.rows);
        for component in components {
            let (x, y, window_width, window_height) = region_component_rect(region, &component);
            if x.saturating_add(window_width) > image.width()
                || y.saturating_add(window_height) > image.height()
                || window_width == 0
                || window_height == 0
                || is_candidate_window_noise(
                    image.width(),
                    image.height(),
                    x,
                    y,
                    window_width,
                    window_height,
                )
            {
                continue;
            }

            let visual_boxes = component_visual_boxes(image, region, &component);
            if visual_boxes.is_empty() {
                continue;
            }

            for refined in visual_boxes.iter().take(8) {
                item_candidates.push(ItemCandidateBox {
                    x: refined.x,
                    y: refined.y,
                    width: refined.width,
                    height: refined.height,
                    cols: component.width,
                    rows: component.height,
                    score: component.score,
                });
            }

            let Some(reference_indexes) = grouped.get(&(component.width, component.height)) else {
                continue;
            };

            let signature = signature_from_region(image, x, y, window_width, window_height);
            if signature.detail < 8.0 {
                continue;
            }
            scanned += 1;

            let ocr_text = ocr_context.label_for_window(image, x, y, window_width, window_height);
            let Some(best) = reference_indexes
                .iter()
                .filter_map(|index| references.get(*index))
                .map(|reference| {
                    let raw_score = similarity(&signature, &reference.signature);
                    let score = ocr_boosted_score(
                        raw_score,
                        ocr_text.as_deref(),
                        reference.item.short_name.as_deref(),
                    );
                    (reference, score)
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
            else {
                continue;
            };

            // Without confident OCR agreement the grid path needs a stricter
            // image score — it is the dominant false-positive source.
            let ocr_agrees =
                trusted_ocr_agreement(ocr_text.as_deref(), best.0.item.short_name.as_deref());
            let grid_threshold = if ocr_agrees {
                settings.confidence_threshold
            } else {
                settings.confidence_threshold.max(GRID_SCORE_MIN)
            };
            if best.1 >= grid_threshold
                && !ocr_contradicts_choice(
                    ocr_context,
                    references,
                    ocr_text.as_deref(),
                    best.0.item.short_name.as_deref(),
                )
            {
                let display_box = visual_boxes[0];
                if std::env::var_os("DEBUG_TEXT").is_some() {
                    eprintln!(
                        "grid-accept: {} score={:.3} @{},{} {}x{} ocr={:?}",
                        best.0.item.name,
                        best.1,
                        display_box.x,
                        display_box.y,
                        display_box.width,
                        display_box.height,
                        ocr_text
                    );
                }
                candidates.push(Candidate {
                    reference: best.0.clone(),
                    x: display_box.x,
                    y: display_box.y,
                    width: display_box.width,
                    height: display_box.height,
                    score: best.1,
                    ocr_text: ocr_text.clone(),
                    text_anchored: false,
                    label_center: None,
                });
            }
        }
    }

    scanned
}

/// Returns the UI scale factor (1.0 = 1080p) when the image looks like a
/// full game screenshot, or None for cropped regions of any size. The game
/// UI keeps its proportions across resolutions, so every fixed-pixel rule
/// tuned on 1080p scales by this factor.
fn full_screenshot_scale(image_width: u32, image_height: u32) -> Option<f32> {
    if image_width < 1200 || image_height < 650 {
        return None;
    }
    let ratio = image_width as f32 / image_height as f32;
    if !(1.5..=2.6).contains(&ratio) {
        return None;
    }
    Some(image_height as f32 / 1080.0)
}

fn is_candidate_window_noise(
    image_width: u32,
    image_height: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> bool {
    // The UI bars, money readout and right-hand stash only exist on full
    // game screenshots; cropped regions have items right at the image edges.
    let Some(scale) = full_screenshot_scale(image_width, image_height) else {
        return false;
    };

    let top_bar = (52.0 * scale) as u32;
    let bottom_bar = (96.0 * scale) as u32;
    if y < top_bar {
        return true;
    }
    if y.saturating_add(height) > image_height.saturating_sub(bottom_bar) {
        return true;
    }
    if x > image_width.saturating_sub((330.0 * scale) as u32) && y < (190.0 * scale) as u32 {
        return true;
    }
    if width > image_width / 3 && y < (130.0 * scale) as u32 {
        return true;
    }
    let stash_cutoff = ((image_width as f32) * 0.615).round() as u32;
    if x >= stash_cutoff {
        return true;
    }
    if x > image_width / 2 && x.saturating_add(width) > stash_cutoff {
        return true;
    }
    false
}

#[derive(Clone, Copy, Debug)]
struct RefinedItemBox {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    pixels: u32,
}

fn refine_item_boxes(
    image: &RgbaImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Vec<RefinedItemBox> {
    if width < 18 || height < 18 || image.width() == 0 || image.height() == 0 {
        return Vec::new();
    }

    let shorter_side = width.min(height);
    let border = ((shorter_side as f32) * 0.055).round().clamp(3.0, 10.0) as u32;
    let header_skip = if height >= 150 {
        ((height as f32) * 0.10).round().min(24.0) as u32
    } else if height >= 95 {
        10
    } else {
        0
    };

    let left = x.saturating_add(border).min(image.width());
    let top = y
        .saturating_add(border)
        .saturating_add(header_skip)
        .min(image.height());
    let right = x
        .saturating_add(width)
        .saturating_sub(border)
        .min(image.width());
    let bottom = y
        .saturating_add(height)
        .saturating_sub(border)
        .min(image.height());
    if right <= left || bottom <= top {
        return Vec::new();
    }

    let mask_width = (right - left) as usize;
    let mask_height = (bottom - top) as usize;
    let mask_len = mask_width.saturating_mul(mask_height);
    if mask_len == 0 || mask_len > 1_200_000 {
        return Vec::new();
    }

    let mut mask = vec![false; mask_len];
    for row in 0..mask_height {
        let py = top + row as u32;
        let row_offset = row * mask_width;
        for col in 0..mask_width {
            let px = left + col as u32;
            mask[row_offset + col] = is_item_foreground_pixel(image, px, py);
        }
    }

    let mut visited = vec![false; mask_len];
    let mut boxes = Vec::new();
    for start in 0..mask_len {
        if visited[start] || !mask[start] {
            continue;
        }

        let mut stack = vec![start];
        visited[start] = true;
        let mut min_x = mask_width;
        let mut min_y = mask_height;
        let mut max_x = 0_usize;
        let mut max_y = 0_usize;
        let mut pixels = 0_u32;

        while let Some(current) = stack.pop() {
            let cx = current % mask_width;
            let cy = current / mask_width;
            min_x = min_x.min(cx);
            min_y = min_y.min(cy);
            max_x = max_x.max(cx);
            max_y = max_y.max(cy);
            pixels += 1;

            for neighbor in foreground_neighbors(cx, cy, mask_width, mask_height) {
                if visited[neighbor] || !mask[neighbor] {
                    continue;
                }
                visited[neighbor] = true;
                stack.push(neighbor);
            }
        }

        let box_width = (max_x - min_x + 1) as u32;
        let box_height = (max_y - min_y + 1) as u32;
        if !is_refined_box_useful(
            x,
            y,
            width,
            height,
            left + min_x as u32,
            top + min_y as u32,
            box_width,
            box_height,
            pixels,
        ) {
            continue;
        }

        boxes.push(RefinedItemBox {
            x: left + min_x as u32,
            y: top + min_y as u32,
            width: box_width,
            height: box_height,
            pixels,
        });
    }

    merge_refined_boxes(&mut boxes, width.min(height).max(1));
    boxes.sort_by(|a, b| refined_box_rank(b).total_cmp(&refined_box_rank(a)));
    boxes.truncate(10);
    boxes
}

fn foreground_neighbors(x: usize, y: usize, width: usize, height: usize) -> Vec<usize> {
    let mut neighbors = Vec::with_capacity(4);
    if x > 0 {
        neighbors.push(y * width + x - 1);
    }
    if x + 1 < width {
        neighbors.push(y * width + x + 1);
    }
    if y > 0 {
        neighbors.push((y - 1) * width + x);
    }
    if y + 1 < height {
        neighbors.push((y + 1) * width + x);
    }
    neighbors
}

#[allow(clippy::too_many_arguments)]
fn is_refined_box_useful(
    source_x: u32,
    source_y: u32,
    source_width: u32,
    source_height: u32,
    _box_x: u32,
    box_y: u32,
    box_width: u32,
    box_height: u32,
    pixels: u32,
) -> bool {
    if box_width < 14 || box_height < 14 || pixels < 48 {
        return false;
    }
    if box_height <= 24 && box_width >= 26 && box_width >= box_height.saturating_mul(2) {
        return false;
    }

    let box_area = box_width.saturating_mul(box_height).max(1);
    let source_area = source_width.saturating_mul(source_height).max(1);
    let fill = pixels as f32 / box_area as f32;
    if fill < 0.018 {
        return false;
    }
    if box_area < source_area / 160 && source_area > 12_000 {
        return false;
    }
    if box_y < source_y.saturating_add(source_height / 5) && box_height <= 22 {
        return false;
    }
    if box_width > source_width.saturating_sub(6)
        && box_height > source_height.saturating_sub(6)
        && fill < 0.12
    {
        return false;
    }

    let _ = source_x;
    true
}

fn merge_refined_boxes(boxes: &mut Vec<RefinedItemBox>, item_scale: u32) {
    let gap = (item_scale / 18).clamp(2, 5);
    let mut changed = true;
    while changed {
        changed = false;
        'outer: for left_index in 0..boxes.len() {
            for right_index in (left_index + 1)..boxes.len() {
                if !refined_boxes_close(boxes[left_index], boxes[right_index], gap) {
                    continue;
                }

                let merged = merge_refined_box(boxes[left_index], boxes[right_index]);
                boxes[left_index] = merged;
                boxes.remove(right_index);
                changed = true;
                break 'outer;
            }
        }
    }
}

fn refined_boxes_close(a: RefinedItemBox, b: RefinedItemBox, gap: u32) -> bool {
    let ax2 = a.x.saturating_add(a.width);
    let ay2 = a.y.saturating_add(a.height);
    let bx2 = b.x.saturating_add(b.width);
    let by2 = b.y.saturating_add(b.height);
    ax2.saturating_add(gap) >= b.x
        && bx2.saturating_add(gap) >= a.x
        && ay2.saturating_add(gap) >= b.y
        && by2.saturating_add(gap) >= a.y
}

fn merge_refined_box(a: RefinedItemBox, b: RefinedItemBox) -> RefinedItemBox {
    let x1 = a.x.min(b.x);
    let y1 = a.y.min(b.y);
    let x2 = a.x.saturating_add(a.width).max(b.x.saturating_add(b.width));
    let y2 =
        a.y.saturating_add(a.height)
            .max(b.y.saturating_add(b.height));

    RefinedItemBox {
        x: x1,
        y: y1,
        width: x2.saturating_sub(x1),
        height: y2.saturating_sub(y1),
        pixels: a.pixels.saturating_add(b.pixels),
    }
}

fn refined_box_rank(candidate: &RefinedItemBox) -> f32 {
    let area = candidate.width.saturating_mul(candidate.height).max(1) as f32;
    let fill = candidate.pixels as f32 / area;
    (area.sqrt() * 0.35) + (candidate.pixels as f32).sqrt() + fill * 18.0
}

fn is_item_foreground_pixel(image: &RgbaImage, x: u32, y: u32) -> bool {
    let (gray, saturation) = pixel_gray_and_saturation(image, x, y);
    let edge = local_gray_edge(image, x, y);

    (saturation >= 20.0 && gray >= 26.0) || gray >= 104.0 || (edge >= 34.0 && gray >= 58.0)
}

fn pixel_gray_and_saturation(image: &RgbaImage, x: u32, y: u32) -> (f32, f32) {
    let pixel = image.get_pixel(
        x.min(image.width().saturating_sub(1)),
        y.min(image.height().saturating_sub(1)),
    );
    let alpha = pixel[3] as f32 / 255.0;
    let red = pixel[0] as f32 * alpha + 24.0 * (1.0 - alpha);
    let green = pixel[1] as f32 * alpha + 24.0 * (1.0 - alpha);
    let blue = pixel[2] as f32 * alpha + 24.0 * (1.0 - alpha);
    let gray = red * 0.299 + green * 0.587 + blue * 0.114;
    let saturation = red.max(green).max(blue) - red.min(green).min(blue);
    (gray, saturation)
}

fn local_gray_edge(image: &RgbaImage, x: u32, y: u32) -> f32 {
    let left = pixel_gray(image, x.saturating_sub(1), y);
    let right = pixel_gray(image, x.saturating_add(1), y);
    let up = pixel_gray(image, x, y.saturating_sub(1));
    let down = pixel_gray(image, x, y.saturating_add(1));
    (left - right).abs() + (up - down).abs()
}

fn pixel_gray(image: &RgbaImage, x: u32, y: u32) -> f32 {
    pixel_gray_and_saturation(image, x, y).0
}

#[derive(Clone, Debug)]
struct OccupiedCellComponent {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    score: f32,
    cells: Vec<(u32, u32)>,
}

fn occupied_cell_components(
    cell_details: &[f32],
    region_cols: u32,
    region_rows: u32,
) -> Vec<OccupiedCellComponent> {
    let cell_count = region_cols.saturating_mul(region_rows) as usize;
    if cell_count == 0 || cell_details.len() < cell_count {
        return Vec::new();
    }

    let mut occupied = vec![false; cell_count];
    for (index, detail) in cell_details.iter().take(cell_count).enumerate() {
        occupied[index] = *detail >= OCCUPIED_CELL_THRESHOLD;
    }

    let mut visited = vec![false; cell_count];
    let mut components = Vec::new();
    for start in 0..cell_count {
        if visited[start] || !occupied[start] {
            continue;
        }

        let mut stack = vec![start as u32];
        visited[start] = true;
        let mut min_x = region_cols;
        let mut min_y = region_rows;
        let mut max_x = 0;
        let mut max_y = 0;
        let mut occupied_cells = 0_u32;
        let mut detail_sum = 0.0_f32;
        let mut component_cells = Vec::new();

        while let Some(current) = stack.pop() {
            let x = current % region_cols;
            let y = current / region_cols;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            occupied_cells += 1;
            detail_sum += cell_details[current as usize];
            component_cells.push((x, y));

            for neighbor in occupied_neighbors(x, y, region_cols, region_rows) {
                let neighbor_index = neighbor as usize;
                if visited[neighbor_index] || !occupied[neighbor_index] {
                    continue;
                }
                visited[neighbor_index] = true;
                stack.push(neighbor);
            }
        }

        let width = max_x.saturating_sub(min_x).saturating_add(1);
        let height = max_y.saturating_sub(min_y).saturating_add(1);
        let area = width.saturating_mul(height).max(1);
        let fill = occupied_cells as f32 / area as f32;
        let average_detail = detail_sum / occupied_cells.max(1) as f32;
        if width > 8 || height > 8 || fill < 0.45 || average_detail < OCCUPIED_CELL_THRESHOLD + 1.0
        {
            continue;
        }

        components.push(OccupiedCellComponent {
            x: min_x,
            y: min_y,
            width,
            height,
            score: average_detail,
            cells: component_cells,
        });
    }

    components
}

fn is_left_equipment_region(region: &GridRegion, image_width: u32) -> bool {
    if image_width < 900 || region.x >= image_width / 3 || region.y < 115 {
        return false;
    }

    let area_cells = region.cols.saturating_mul(region.rows);
    if !(4..=12).contains(&area_cells) {
        return false;
    }

    (region.cols >= 2 && region.rows >= 2)
        || (region.cols >= 5 && region.rows <= 2)
        || (region.rows >= 5 && region.cols <= 2)
}

fn component_visual_boxes(
    image: &RgbaImage,
    region: &GridRegion,
    component: &OccupiedCellComponent,
) -> Vec<RefinedItemBox> {
    if is_left_equipment_region(region, image.width()) {
        if let Some(candidate) =
            slot_visual_box(image, region.x, region.y, region.width, region.height)
        {
            return vec![candidate];
        }
    }

    let area_cells = component.width.saturating_mul(component.height);
    let container_grid = region.cols >= 4 && region.rows >= 4;
    if container_grid && area_cells > 1 {
        let (x, y, width, height) = region_component_rect(region, component);
        let mut refined_boxes = refine_item_boxes(image, x, y, width, height);
        let cell_width = (region.width / region.cols.max(1)).max(1);
        let cell_height = (region.height / region.rows.max(1)).max(1);
        refined_boxes.retain(|candidate| {
            !is_candidate_window_noise(
                image.width(),
                image.height(),
                candidate.x,
                candidate.y,
                candidate.width,
                candidate.height,
            ) && is_refined_container_box_size(candidate, cell_width, cell_height)
        });
        if !refined_boxes.is_empty() {
            refined_boxes.sort_by(|a, b| refined_box_rank(b).total_cmp(&refined_box_rank(a)));
            refined_boxes.truncate(8);
            return refined_boxes;
        }
    }

    let split_cells = container_grid && area_cells > 1;
    let mut boxes: Vec<RefinedItemBox> = if split_cells {
        component
            .cells
            .iter()
            .filter_map(|(col, row)| {
                let (x, y, width, height) = region_cell_rect(region, *col, *row);
                slot_visual_box(image, x, y, width, height)
            })
            .collect()
    } else {
        let (x, y, width, height) = region_component_rect(region, component);
        slot_visual_box(image, x, y, width, height)
            .into_iter()
            .collect()
    };

    boxes.sort_by(|a, b| refined_box_rank(b).total_cmp(&refined_box_rank(a)));
    boxes.truncate(8);
    boxes
}

fn is_refined_container_box_size(
    candidate: &RefinedItemBox,
    cell_width: u32,
    cell_height: u32,
) -> bool {
    let too_wide_and_tall = candidate.width > cell_width.saturating_mul(4)
        && candidate.height > cell_height.saturating_mul(3);
    let too_tall_and_wide = candidate.height > cell_height.saturating_mul(4)
        && candidate.width > cell_width.saturating_mul(3);
    !too_wide_and_tall && !too_tall_and_wide
}

fn slot_visual_box(
    image: &RgbaImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Option<RefinedItemBox> {
    if is_candidate_window_noise(image.width(), image.height(), x, y, width, height) {
        return None;
    }
    if !has_item_color_signal(image, x, y, width, height) {
        return None;
    }

    let refined_boxes = refine_item_boxes(image, x, y, width, height);
    if refined_boxes.is_empty() {
        return None;
    }

    let shorter_side = width.min(height);
    let margin = ((shorter_side as f32) * 0.045).round().clamp(2.0, 6.0) as u32;
    let top_margin = if height >= 110 {
        margin.saturating_add(6)
    } else {
        margin
    };
    let box_x = x.saturating_add(margin);
    let box_y = y.saturating_add(top_margin);
    let box_width = width.saturating_sub(margin.saturating_mul(2)).max(1);
    let box_height = height
        .saturating_sub(top_margin)
        .saturating_sub(margin)
        .max(1);
    let pixels = refined_boxes
        .iter()
        .map(|candidate| candidate.pixels)
        .sum::<u32>()
        .max(box_width.saturating_mul(box_height) / 4);

    Some(RefinedItemBox {
        x: box_x,
        y: box_y,
        width: box_width,
        height: box_height,
        pixels,
    })
}

fn has_item_color_signal(image: &RgbaImage, x: u32, y: u32, width: u32, height: u32) -> bool {
    let shorter_side = width.min(height);
    if shorter_side < 12 {
        return false;
    }

    let margin = ((shorter_side as f32) * 0.10).round().clamp(4.0, 10.0) as u32;
    let left = x.saturating_add(margin).min(image.width());
    let top = y.saturating_add(margin).min(image.height());
    let right = x
        .saturating_add(width)
        .saturating_sub(margin)
        .min(image.width());
    let bottom = y
        .saturating_add(height)
        .saturating_sub(margin)
        .min(image.height());
    if right <= left || bottom <= top {
        return false;
    }

    let mut total = 0_u32;
    let mut color_pixels = 0_u32;
    let mut bright_pixels = 0_u32;
    let mut edge_pixels = 0_u32;
    let mut dark_edge_pixels = 0_u32;
    for py in (top..bottom).step_by(3) {
        for px in (left..right).step_by(3) {
            let (gray, saturation) = pixel_gray_and_saturation(image, px, py);
            let edge = local_gray_edge(image, px, py);
            total += 1;
            if saturation >= 20.0 && gray >= 28.0 {
                color_pixels += 1;
            }
            if gray >= 96.0 {
                bright_pixels += 1;
            }
            if edge >= 44.0 && gray >= 58.0 {
                edge_pixels += 1;
            }
            if edge >= 34.0 && gray >= 42.0 {
                dark_edge_pixels += 1;
            }
        }
    }

    if total == 0 {
        return false;
    }

    let total = total as f32;
    let color_fraction = color_pixels as f32 / total;
    let bright_fraction = bright_pixels as f32 / total;
    let edge_fraction = edge_pixels as f32 / total;
    let dark_edge_fraction = dark_edge_pixels as f32 / total;
    color_fraction >= 0.012
        || bright_fraction >= 0.010
        || edge_fraction >= 0.020
        || dark_edge_fraction >= 0.035
}

fn add_foreground_item_candidates(image: &RgbaImage, item_candidates: &mut Vec<ItemCandidateBox>) {
    let mut visual_boxes = foreground_item_boxes(image);
    visual_boxes.sort_by(|a, b| refined_box_rank(b).total_cmp(&refined_box_rank(a)));
    visual_boxes.truncate(90);

    for candidate in visual_boxes {
        let area = candidate.width.saturating_mul(candidate.height).max(1) as f32;
        let fill = candidate.pixels as f32 / area;
        item_candidates.push(ItemCandidateBox {
            x: candidate.x,
            y: candidate.y,
            width: candidate.width,
            height: candidate.height,
            cols: 0,
            rows: 0,
            score: fill * 50.0 + area.sqrt() * 0.05,
        });
    }

    suppress_item_candidate_boxes(item_candidates);
}

fn scan_visual_item_candidates(
    image: &RgbaImage,
    references: &[ReferenceItem],
    grouped: &HashMap<(u32, u32), Vec<usize>>,
    settings: &RecognitionSettings,
    item_candidates: &[ItemCandidateBox],
    candidates: &mut Vec<Candidate>,
    ocr_context: &mut OcrContext,
) -> usize {
    let mut scanned = 0;

    for item_candidate in item_candidates.iter().take(90) {
        if !is_visual_match_window(image, item_candidate) {
            continue;
        }

        let signature = signature_from_region(
            image,
            item_candidate.x,
            item_candidate.y,
            item_candidate.width,
            item_candidate.height,
        );
        if signature.detail < 5.0 {
            continue;
        }

        let (reference_indexes, exact_dimensions) =
            visual_reference_indexes(references, grouped, item_candidate);
        if reference_indexes.is_empty() {
            continue;
        }
        scanned += 1;

        let ocr_text = ocr_context.label_for_window(
            image,
            item_candidate.x,
            item_candidate.y,
            item_candidate.width,
            item_candidate.height,
        );
        let Some((reference, score)) = reference_indexes
            .iter()
            .filter_map(|index| references.get(*index))
            .map(|reference| {
                let raw_score = similarity(&signature, &reference.signature);
                let visual_score =
                    visual_match_score(raw_score, reference, item_candidate, exact_dimensions);
                let score = ocr_boosted_score(
                    visual_score,
                    ocr_text.as_deref(),
                    reference.item.short_name.as_deref(),
                );
                (reference, score)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            continue;
        };

        let mut threshold = if exact_dimensions {
            settings.confidence_threshold + 0.080
        } else {
            settings.confidence_threshold + 0.130
        };
        // Single-cell windows carry very little visual signal; without
        // confident OCR agreement they need a near-certain image score.
        let small_window = {
            let cell = settings.cell_size.clamp(32, 160);
            item_candidate.width < cell + cell / 5 && item_candidate.height < cell + cell / 5
        };
        let ocr_agrees =
            trusted_ocr_agreement(ocr_text.as_deref(), reference.item.short_name.as_deref());
        if small_window && !ocr_agrees {
            threshold = threshold.max(0.93);
        }
        if score < threshold {
            continue;
        }
        if ocr_contradicts_choice(
            ocr_context,
            references,
            ocr_text.as_deref(),
            reference.item.short_name.as_deref(),
        ) {
            continue;
        }

        if std::env::var_os("DEBUG_TEXT").is_some() {
            eprintln!(
                "visual-accept: {} score={:.3} @{},{} {}x{} ocr={:?}",
                reference.item.name,
                score,
                item_candidate.x,
                item_candidate.y,
                item_candidate.width,
                item_candidate.height,
                ocr_text
            );
        }
        candidates.push(Candidate {
            reference: reference.clone(),
            x: item_candidate.x,
            y: item_candidate.y,
            width: item_candidate.width,
            height: item_candidate.height,
            score,
            ocr_text: ocr_text.clone(),
            text_anchored: false,
            label_center: None,
        });
    }

    scanned
}

fn is_visual_match_window(image: &RgbaImage, item_candidate: &ItemCandidateBox) -> bool {
    if item_candidate.width < 24 || item_candidate.height < 24 {
        return false;
    }
    if item_candidate.width > 520 || item_candidate.height > 340 {
        return false;
    }
    if is_candidate_window_noise(
        image.width(),
        image.height(),
        item_candidate.x,
        item_candidate.y,
        item_candidate.width,
        item_candidate.height,
    ) {
        return false;
    }
    if is_foreground_ui_zone(
        image.width(),
        image.height(),
        item_candidate.x,
        item_candidate.y,
        item_candidate.width,
        item_candidate.height,
    ) {
        return false;
    }

    true
}

fn visual_reference_indexes(
    references: &[ReferenceItem],
    grouped: &HashMap<(u32, u32), Vec<usize>>,
    item_candidate: &ItemCandidateBox,
) -> (Vec<usize>, bool) {
    if item_candidate.cols > 0 && item_candidate.rows > 0 {
        if let Some(indexes) = grouped.get(&(item_candidate.cols, item_candidate.rows)) {
            if !indexes.is_empty() {
                return (indexes.clone(), true);
            }
        }
    }

    let candidate_ratio = item_candidate.width.max(1) as f32 / item_candidate.height.max(1) as f32;
    let mut scored_indexes: Vec<(usize, f32)> = references
        .iter()
        .enumerate()
        .filter_map(|(index, reference)| {
            let reference_ratio =
                reference.width_cells.max(1) as f32 / reference.height_cells.max(1) as f32;
            let ratio_delta = (candidate_ratio / reference_ratio).ln().abs();
            if ratio_delta > 0.62 {
                return None;
            }

            let area_cells = reference.width_cells.saturating_mul(reference.height_cells);
            if area_cells > 18 {
                return None;
            }

            Some((index, ratio_delta + area_cells as f32 * 0.006))
        })
        .collect();

    scored_indexes.sort_by(|a, b| a.1.total_cmp(&b.1));
    scored_indexes.truncate(850);
    (
        scored_indexes.into_iter().map(|(index, _)| index).collect(),
        false,
    )
}

fn visual_match_score(
    raw_score: f32,
    reference: &ReferenceItem,
    item_candidate: &ItemCandidateBox,
    exact_dimensions: bool,
) -> f32 {
    let candidate_ratio = item_candidate.width.max(1) as f32 / item_candidate.height.max(1) as f32;
    let reference_ratio =
        reference.width_cells.max(1) as f32 / reference.height_cells.max(1) as f32;
    let ratio_delta = (candidate_ratio / reference_ratio).ln().abs();
    let dimension_bonus = if exact_dimensions { 0.028 } else { -0.028 };
    (raw_score + dimension_bonus - ratio_delta.min(1.0) * 0.035).clamp(0.0, 1.0)
}

fn foreground_item_boxes(image: &RgbaImage) -> Vec<RefinedItemBox> {
    if image.width() < 64 || image.height() < 64 {
        return Vec::new();
    }

    let step = 2_u32;
    let top = 52_u32.min(image.height());
    let bottom = image.height().saturating_sub(96).max(top);
    let right = foreground_scan_right(image.width());
    if right <= 1 || bottom <= top {
        return Vec::new();
    }

    let mask_width = right.div_ceil(step) as usize;
    let mask_height = bottom.saturating_sub(top).div_ceil(step) as usize;
    let mask_len = mask_width.saturating_mul(mask_height);
    if mask_len == 0 || mask_len > 900_000 {
        return Vec::new();
    }

    let mut mask = vec![false; mask_len];
    for row in 0..mask_height {
        let py = top.saturating_add(row as u32 * step);
        let row_offset = row * mask_width;
        for col in 0..mask_width {
            let px = (col as u32 * step).min(right.saturating_sub(1));
            mask[row_offset + col] = is_visual_foreground_pixel(image, px, py);
        }
    }

    let mut visited = vec![false; mask_len];
    let mut boxes = Vec::new();
    for start in 0..mask_len {
        if visited[start] || !mask[start] {
            continue;
        }

        let mut stack = vec![start];
        visited[start] = true;
        let mut min_x = mask_width;
        let mut min_y = mask_height;
        let mut max_x = 0_usize;
        let mut max_y = 0_usize;
        let mut samples = 0_u32;

        while let Some(current) = stack.pop() {
            let cx = current % mask_width;
            let cy = current / mask_width;
            min_x = min_x.min(cx);
            min_y = min_y.min(cy);
            max_x = max_x.max(cx);
            max_y = max_y.max(cy);
            samples += 1;

            for neighbor in foreground_neighbors(cx, cy, mask_width, mask_height) {
                if visited[neighbor] || !mask[neighbor] {
                    continue;
                }
                visited[neighbor] = true;
                stack.push(neighbor);
            }
        }

        let x = min_x as u32 * step;
        let y = top.saturating_add(min_y as u32 * step);
        let width = (max_x.saturating_sub(min_x) as u32 + 1).saturating_mul(step);
        let height = (max_y.saturating_sub(min_y) as u32 + 1).saturating_mul(step);
        let pixels = samples.saturating_mul(step.saturating_mul(step));
        if !is_visual_component_useful(image, x, y, width, height, pixels) {
            continue;
        }

        boxes.push(RefinedItemBox {
            x,
            y,
            width,
            height,
            pixels,
        });
    }

    merge_visual_item_boxes(&mut boxes, image.width());
    boxes.retain(|candidate| {
        is_visual_component_useful(
            image,
            candidate.x,
            candidate.y,
            candidate.width,
            candidate.height,
            candidate.pixels,
        )
    });
    boxes
}

fn foreground_scan_right(image_width: u32) -> u32 {
    if image_width >= 1500 {
        ((image_width as f32) * 0.615).round() as u32
    } else {
        image_width
    }
}

fn is_visual_foreground_pixel(image: &RgbaImage, x: u32, y: u32) -> bool {
    if is_candidate_window_noise(image.width(), image.height(), x, y, 1, 1) {
        return false;
    }
    if is_foreground_ui_zone(image.width(), image.height(), x, y, 1, 1) {
        return false;
    }

    let (gray, saturation) = pixel_gray_and_saturation(image, x, y);
    let edge = local_gray_edge(image, x, y);
    let left_equipment_side = image.width() >= 900 && x < image.width() / 3;
    (saturation >= 22.0 && gray >= 28.0)
        || gray >= 112.0
        || (edge >= 42.0 && gray >= 56.0)
        || (left_equipment_side && edge >= 34.0 && gray >= 42.0)
}

fn is_visual_component_useful(
    image: &RgbaImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    pixels: u32,
) -> bool {
    if width < 16 || height < 16 || pixels < 56 {
        return false;
    }
    if is_candidate_window_noise(image.width(), image.height(), x, y, width, height) {
        return false;
    }
    if is_foreground_ui_zone(image.width(), image.height(), x, y, width, height) {
        return false;
    }

    let area = width.saturating_mul(height).max(1);
    let fill = pixels as f32 / area as f32;
    if fill < 0.018 {
        return false;
    }
    if width > 700 || height > 420 {
        return false;
    }
    if width > 260 && height > 260 {
        return false;
    }
    if (width > height.saturating_mul(9)) || (height > width.saturating_mul(9)) {
        return false;
    }
    if height <= 20 && width >= 34 {
        return false;
    }
    if width <= 14 && height >= 34 {
        return false;
    }
    if height <= 28 && width >= 90 && fill < 0.42 {
        return false;
    }

    has_item_color_signal(image, x, y, width, height)
}

fn is_foreground_ui_zone(
    image_width: u32,
    image_height: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> bool {
    if image_width >= 900 && x < image_width / 3 && y < 135 {
        return true;
    }
    if image_width >= 900 && x < image_width / 3 && y > image_height.saturating_sub(230) {
        return true;
    }
    if y.saturating_add(height) > image_height.saturating_sub(120) {
        return true;
    }
    if width <= 30 && height <= 24 && y > image_height.saturating_sub(170) {
        return true;
    }
    false
}

fn merge_visual_item_boxes(boxes: &mut Vec<RefinedItemBox>, image_width: u32) {
    let mut changed = true;
    while changed {
        changed = false;
        'outer: for left_index in 0..boxes.len() {
            for right_index in (left_index + 1)..boxes.len() {
                if !visual_boxes_should_merge(boxes[left_index], boxes[right_index], image_width) {
                    continue;
                }

                boxes[left_index] = merge_refined_box(boxes[left_index], boxes[right_index]);
                boxes.remove(right_index);
                changed = true;
                break 'outer;
            }
        }
    }
}

fn visual_boxes_should_merge(a: RefinedItemBox, b: RefinedItemBox, image_width: u32) -> bool {
    let left_equipment_side = a.x < image_width / 3 && b.x < image_width / 3;
    let gap = if left_equipment_side { 26 } else { 3 };
    let ax2 = a.x.saturating_add(a.width);
    let ay2 = a.y.saturating_add(a.height);
    let bx2 = b.x.saturating_add(b.width);
    let by2 = b.y.saturating_add(b.height);

    let horizontal_gap = if ax2 < b.x {
        b.x - ax2
    } else if bx2 < a.x {
        a.x - bx2
    } else {
        0
    };
    let vertical_gap = if ay2 < b.y {
        b.y - ay2
    } else if by2 < a.y {
        a.y - by2
    } else {
        0
    };

    let overlap_width = ax2.min(bx2).saturating_sub(a.x.max(b.x));
    let overlap_height = ay2.min(by2).saturating_sub(a.y.max(b.y));
    let min_width = a.width.min(b.width).max(1);
    let min_height = a.height.min(b.height).max(1);
    let vertical_overlap = overlap_height as f32 / min_height as f32;
    let horizontal_overlap = overlap_width as f32 / min_width as f32;

    let close_horizontally = horizontal_gap <= gap && vertical_overlap >= 0.20;
    let close_vertically = vertical_gap <= gap / 2 && horizontal_overlap >= 0.35;
    if !close_horizontally && !close_vertically {
        return false;
    }

    let merged = merge_refined_box(a, b);
    merged.width <= 520 && merged.height <= 260
}

fn suppress_item_candidate_boxes(item_candidates: &mut Vec<ItemCandidateBox>) {
    item_candidates.sort_by(|a, b| item_candidate_rank(b).total_cmp(&item_candidate_rank(a)));

    let mut selected: Vec<ItemCandidateBox> = Vec::new();
    for candidate in item_candidates.iter().cloned() {
        if selected.len() >= 140 {
            break;
        }
        let duplicate = selected.iter().any(|existing| {
            item_candidate_iou(existing, &candidate) > 0.62
                || item_candidate_containment(existing, &candidate) > 0.86
        });
        if !duplicate {
            selected.push(candidate);
        }
    }

    selected.sort_by(|a, b| a.y.cmp(&b.y).then_with(|| a.x.cmp(&b.x)));
    *item_candidates = selected;
}

fn item_candidate_rank(candidate: &ItemCandidateBox) -> f32 {
    let area = candidate.width.saturating_mul(candidate.height).max(1) as f32;
    candidate.score + area.sqrt() * 0.05
}

fn item_candidate_iou(a: &ItemCandidateBox, b: &ItemCandidateBox) -> f32 {
    let intersection =
        rect_intersection_area(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height);
    if intersection == 0 {
        return 0.0;
    }

    let area_a = a.width.saturating_mul(a.height);
    let area_b = b.width.saturating_mul(b.height);
    intersection as f32 / (area_a + area_b - intersection) as f32
}

fn item_candidate_containment(existing: &ItemCandidateBox, candidate: &ItemCandidateBox) -> f32 {
    let intersection = rect_intersection_area(
        existing.x,
        existing.y,
        existing.width,
        existing.height,
        candidate.x,
        candidate.y,
        candidate.width,
        candidate.height,
    );
    if intersection == 0 {
        return 0.0;
    }

    let candidate_area = candidate.width.saturating_mul(candidate.height);
    if candidate_area == 0 {
        return 0.0;
    }
    intersection as f32 / candidate_area as f32
}

fn occupied_neighbors(x: u32, y: u32, cols: u32, rows: u32) -> Vec<u32> {
    let mut neighbors = Vec::with_capacity(4);
    if x > 0 {
        neighbors.push(y * cols + x - 1);
    }
    if x + 1 < cols {
        neighbors.push(y * cols + x + 1);
    }
    if y > 0 {
        neighbors.push((y - 1) * cols + x);
    }
    if y + 1 < rows {
        neighbors.push((y + 1) * cols + x);
    }
    neighbors
}

fn region_cell_details(image: &RgbaImage, region: &GridRegion) -> Vec<f32> {
    let mut details = Vec::with_capacity(region.cols.saturating_mul(region.rows) as usize);
    for row in 0..region.rows {
        for col in 0..region.cols {
            let (x, y, width, height) = region_cell_rect(region, col, row);
            if x.saturating_add(width) > image.width()
                || y.saturating_add(height) > image.height()
                || width == 0
                || height == 0
            {
                details.push(0.0);
            } else {
                details.push(occupancy_score_from_region(image, x, y, width, height));
            }
        }
    }
    details
}

fn occupancy_score_from_region(image: &RgbaImage, x: u32, y: u32, width: u32, height: u32) -> f32 {
    let shorter_side = width.min(height);
    if shorter_side < 12 {
        return 0.0;
    }

    let margin = ((shorter_side as f32) * 0.14).round().max(5.0) as u32;
    let left = x.saturating_add(margin).min(image.width());
    let top = y.saturating_add(margin).min(image.height());
    let right = x
        .saturating_add(width)
        .saturating_sub(margin)
        .min(image.width());
    let bottom = y
        .saturating_add(height)
        .saturating_sub(margin)
        .min(image.height());
    if right <= left || bottom <= top {
        return 0.0;
    }

    let mut total = 0.0_f32;
    let mut sum = 0.0_f32;
    let mut sum_sq = 0.0_f32;
    let mut color_pixels = 0.0_f32;
    let mut bright_pixels = 0.0_f32;

    for py in (top..bottom).step_by(2) {
        for px in (left..right).step_by(2) {
            let pixel = image.get_pixel(px, py);
            let alpha = pixel[3] as f32 / 255.0;
            let red = pixel[0] as f32 * alpha + 24.0 * (1.0 - alpha);
            let green = pixel[1] as f32 * alpha + 24.0 * (1.0 - alpha);
            let blue = pixel[2] as f32 * alpha + 24.0 * (1.0 - alpha);
            let gray = red * 0.299 + green * 0.587 + blue * 0.114;
            let saturation = red.max(green).max(blue) - red.min(green).min(blue);

            total += 1.0;
            sum += gray;
            sum_sq += gray * gray;
            if saturation >= 18.0 && gray >= 24.0 {
                color_pixels += 1.0;
            }
            if gray >= 92.0 {
                bright_pixels += 1.0;
            }
        }
    }

    if total <= 0.0 {
        return 0.0;
    }

    let mean = sum / total;
    let variance = (sum_sq / total - mean * mean).max(0.0);
    let detail = variance.sqrt();
    let color_fraction = color_pixels / total;
    let bright_fraction = bright_pixels / total;

    detail * 0.55 + color_fraction * 46.0 + bright_fraction * 22.0
}

fn region_component_rect(
    region: &GridRegion,
    component: &OccupiedCellComponent,
) -> (u32, u32, u32, u32) {
    let x1 = region_axis_position(region.x, region.width, region.cols, component.x);
    let y1 = region_axis_position(region.y, region.height, region.rows, component.y);
    let x2 = region_axis_position(
        region.x,
        region.width,
        region.cols,
        component.x.saturating_add(component.width),
    );
    let y2 = region_axis_position(
        region.y,
        region.height,
        region.rows,
        component.y.saturating_add(component.height),
    );

    (x1, y1, x2.saturating_sub(x1), y2.saturating_sub(y1))
}

fn region_cell_rect(region: &GridRegion, col: u32, row: u32) -> (u32, u32, u32, u32) {
    let x1 = region_axis_position(region.x, region.width, region.cols, col);
    let y1 = region_axis_position(region.y, region.height, region.rows, row);
    let x2 = region_axis_position(region.x, region.width, region.cols, col.saturating_add(1));
    let y2 = region_axis_position(region.y, region.height, region.rows, row.saturating_add(1));

    (x1, y1, x2.saturating_sub(x1), y2.saturating_sub(y1))
}

fn region_axis_position(origin: u32, extent: u32, cells: u32, index: u32) -> u32 {
    if cells == 0 {
        return origin;
    }

    let clamped_index = index.min(cells);
    let offset = ((clamped_index as f32 * extent as f32) / cells as f32).round() as u32;
    origin.saturating_add(offset)
}

fn detect_grid_regions(image: &RgbaImage, preferred_cell: u32) -> Vec<GridRegion> {
    let gray = grayscale_image(image);
    let (vertical_edges, horizontal_edges) =
        build_edge_maps(&gray, image.width() as usize, image.height() as usize);
    let vertical_prefix = build_column_prefix(
        &vertical_edges,
        image.width() as usize,
        image.height() as usize,
    );
    let horizontal_prefix = build_row_prefix(
        &horizontal_edges,
        image.width() as usize,
        image.height() as usize,
    );

    let mut regions = Vec::new();
    for cell in cell_search_sizes(preferred_cell, &GRID_CELL_OFFSETS) {
        if image.width() < cell.saturating_mul(3) || image.height() < cell.saturating_mul(3) {
            continue;
        }
        regions.extend(scan_seed_regions(
            &vertical_prefix,
            &horizontal_prefix,
            image.width(),
            image.height(),
            cell,
        ));
        regions.extend(scan_slot_regions(
            &vertical_prefix,
            &horizontal_prefix,
            image.width(),
            image.height(),
            cell,
        ));
        regions.extend(scan_outer_slot_regions(
            &vertical_prefix,
            &horizontal_prefix,
            image.width(),
            image.height(),
            cell,
        ));
    }

    suppress_grid_regions(&mut regions, image.width(), image.height())
}

fn cell_search_sizes(preferred_cell: u32, offsets: &[i32]) -> Vec<u32> {
    let base = preferred_cell.clamp(32, 160) as i32;
    let mut cells = Vec::new();

    for offset in offsets {
        let cell = (base + offset).clamp(32, 160) as u32;
        if !cells.contains(&cell) {
            cells.push(cell);
        }
    }

    cells
}

fn scan_slot_regions(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    cell: u32,
) -> Vec<GridRegion> {
    let tolerance = ((cell as f32) * 0.045).round().max(2.0) as u32;
    let mut slots = Vec::new();

    for &(cols, rows) in &SLOT_SHAPES {
        let region_width = cell.saturating_mul(cols);
        let region_height = cell.saturating_mul(rows);
        let Some(max_x) = width.checked_sub(region_width.saturating_add(1)) else {
            continue;
        };
        let Some(max_y) = height.checked_sub(region_height.saturating_add(1)) else {
            continue;
        };

        for y in (42..max_y).step_by(12) {
            for x in (0..max_x).step_by(12) {
                let score = score_grid_lines(
                    vertical_prefix,
                    horizontal_prefix,
                    width,
                    height,
                    x,
                    y,
                    cols,
                    rows,
                    cell,
                    tolerance,
                );
                if score < SLOT_LINE_THRESHOLD {
                    continue;
                }

                let (refined_score, refined_x, refined_y) = refine_region_position(
                    vertical_prefix,
                    horizontal_prefix,
                    width,
                    height,
                    x,
                    y,
                    cols,
                    rows,
                    cell,
                    tolerance,
                );
                if refined_score < SLOT_LINE_THRESHOLD {
                    continue;
                }

                slots.push(GridRegion {
                    x: refined_x,
                    y: refined_y,
                    width: region_width,
                    height: region_height,
                    cols,
                    rows,
                    score: refined_score + (cols.saturating_mul(rows) as f32 * 0.06),
                    line_score: refined_score,
                });
            }
        }
    }

    slots.sort_by(|a, b| b.score.total_cmp(&a.score));
    slots.truncate(MAX_SLOT_REGIONS_PER_CELL);
    slots
}

fn scan_outer_slot_regions(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    cell: u32,
) -> Vec<GridRegion> {
    let tolerance = ((cell as f32) * 0.05).round().max(2.0) as u32;
    let mut slots = Vec::new();

    for &(cols, rows) in &OUTER_SLOT_SHAPES {
        let region_width = cell.saturating_mul(cols);
        let region_height = cell.saturating_mul(rows);
        let Some(max_x) = width.checked_sub(region_width.saturating_add(1)) else {
            continue;
        };
        let Some(max_y) = height.checked_sub(region_height.saturating_add(1)) else {
            continue;
        };

        for y in (42..max_y).step_by(10) {
            for x in (0..max_x).step_by(10) {
                let score = score_outer_box_lines(
                    vertical_prefix,
                    horizontal_prefix,
                    width,
                    height,
                    x,
                    y,
                    region_width,
                    region_height,
                    tolerance,
                );
                if score < OUTER_SLOT_LINE_THRESHOLD {
                    continue;
                }

                let (refined_score, refined_x, refined_y) = refine_outer_slot_position(
                    vertical_prefix,
                    horizontal_prefix,
                    width,
                    height,
                    x,
                    y,
                    region_width,
                    region_height,
                    tolerance,
                );
                if refined_score < OUTER_SLOT_LINE_THRESHOLD {
                    continue;
                }

                slots.push(GridRegion {
                    x: refined_x,
                    y: refined_y,
                    width: region_width,
                    height: region_height,
                    cols,
                    rows,
                    score: refined_score + (cols.saturating_mul(rows) as f32 * 0.08),
                    line_score: refined_score,
                });
            }
        }
    }

    slots.sort_by(|a, b| b.score.total_cmp(&a.score));
    slots.truncate(MAX_SLOT_REGIONS_PER_CELL);
    slots
}

fn refine_outer_slot_position(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    region_width: u32,
    region_height: u32,
    tolerance: u32,
) -> (f32, u32, u32) {
    let max_x = width.saturating_sub(region_width.saturating_add(1));
    let max_y = height.saturating_sub(region_height.saturating_add(1));
    let mut best_score = -1.0_f32;
    let mut best_x = x;
    let mut best_y = y;

    for candidate_y in y.saturating_sub(5)..=max_y.min(y.saturating_add(5)) {
        for candidate_x in x.saturating_sub(5)..=max_x.min(x.saturating_add(5)) {
            let score = score_outer_box_lines(
                vertical_prefix,
                horizontal_prefix,
                width,
                height,
                candidate_x,
                candidate_y,
                region_width,
                region_height,
                tolerance,
            );
            if score > best_score {
                best_score = score;
                best_x = candidate_x;
                best_y = candidate_y;
            }
        }
    }

    (best_score, best_x, best_y)
}

fn refine_region_position(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    cols: u32,
    rows: u32,
    cell: u32,
    tolerance: u32,
) -> (f32, u32, u32) {
    let region_width = cell.saturating_mul(cols);
    let region_height = cell.saturating_mul(rows);
    let max_x = width.saturating_sub(region_width.saturating_add(1));
    let max_y = height.saturating_sub(region_height.saturating_add(1));
    let mut best_score = -1.0_f32;
    let mut best_x = x;
    let mut best_y = y;

    for candidate_y in y.saturating_sub(5)..=max_y.min(y.saturating_add(5)) {
        for candidate_x in x.saturating_sub(5)..=max_x.min(x.saturating_add(5)) {
            let score = score_grid_lines(
                vertical_prefix,
                horizontal_prefix,
                width,
                height,
                candidate_x,
                candidate_y,
                cols,
                rows,
                cell,
                tolerance,
            );
            if score > best_score {
                best_score = score;
                best_x = candidate_x;
                best_y = candidate_y;
            }
        }
    }

    (best_score, best_x, best_y)
}

fn grayscale_image(image: &RgbaImage) -> Vec<u8> {
    image
        .pixels()
        .map(|pixel| {
            let alpha = pixel[3] as f32 / 255.0;
            let red = pixel[0] as f32 * alpha + 24.0 * (1.0 - alpha);
            let green = pixel[1] as f32 * alpha + 24.0 * (1.0 - alpha);
            let blue = pixel[2] as f32 * alpha + 24.0 * (1.0 - alpha);
            (red * 0.299 + green * 0.587 + blue * 0.114).round() as u8
        })
        .collect()
}

fn build_edge_maps(gray: &[u8], width: usize, height: usize) -> (Vec<u16>, Vec<u16>) {
    let mut vertical = vec![0_u16; width.saturating_mul(height)];
    let mut horizontal = vec![0_u16; width.saturating_mul(height)];

    for y in 0..height {
        let row = y * width;
        for x in 1..width {
            vertical[row + x] = gray[row + x].abs_diff(gray[row + x - 1]) as u16;
        }
    }

    for y in 1..height {
        let row = y * width;
        let previous = row - width;
        for x in 0..width {
            horizontal[row + x] = gray[row + x].abs_diff(gray[previous + x]) as u16;
        }
    }

    (vertical, horizontal)
}

fn build_column_prefix(values: &[u16], width: usize, height: usize) -> Vec<u32> {
    let mut prefix = vec![0_u32; (height + 1).saturating_mul(width)];
    for y in 0..height {
        let source_row = y * width;
        let previous_row = y * width;
        let target_row = (y + 1) * width;
        for x in 0..width {
            prefix[target_row + x] = prefix[previous_row + x] + values[source_row + x] as u32;
        }
    }
    prefix
}

fn build_row_prefix(values: &[u16], width: usize, height: usize) -> Vec<u32> {
    let stride = width + 1;
    let mut prefix = vec![0_u32; height.saturating_mul(stride)];
    for y in 0..height {
        let source_row = y * width;
        let target_row = y * stride;
        let mut running = 0_u32;
        prefix[target_row] = 0;
        for x in 0..width {
            running += values[source_row + x] as u32;
            prefix[target_row + x + 1] = running;
        }
    }
    prefix
}

fn scan_seed_regions(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    cell: u32,
) -> Vec<GridRegion> {
    let Some(max_x) = width.checked_sub(cell.saturating_mul(2).saturating_add(1)) else {
        return Vec::new();
    };
    let Some(max_y) = height.checked_sub(cell.saturating_mul(2).saturating_add(1)) else {
        return Vec::new();
    };

    let tolerance = ((cell as f32) * 0.045).round().max(2.0) as u32;
    let mut seeds = Vec::new();
    for y in (0..max_y).step_by(8) {
        for x in (0..max_x).step_by(8) {
            let score = score_grid_lines(
                vertical_prefix,
                horizontal_prefix,
                width,
                height,
                x,
                y,
                2,
                2,
                cell,
                tolerance,
            );
            if score >= 11.6 {
                seeds.push((score, x, y));
            }
        }
    }

    seeds.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut regions = Vec::new();
    for (seed_score, seed_x, seed_y) in seeds.into_iter().take(560) {
        let (refined_score, x, y) = refine_seed(
            vertical_prefix,
            horizontal_prefix,
            width,
            height,
            seed_x,
            seed_y,
            cell,
            tolerance,
        );
        if let Some(region) = expand_seed_region(
            vertical_prefix,
            horizontal_prefix,
            width,
            height,
            x,
            y,
            cell,
            tolerance,
            seed_score.max(refined_score),
        ) {
            regions.push(region);
        }
    }

    regions
}

fn refine_seed(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    cell: u32,
    tolerance: u32,
) -> (f32, u32, u32) {
    let max_x = width.saturating_sub(cell.saturating_mul(2).saturating_add(1));
    let max_y = height.saturating_sub(cell.saturating_mul(2).saturating_add(1));
    let mut best_score = -1.0_f32;
    let mut best_x = x;
    let mut best_y = y;

    for candidate_y in y.saturating_sub(5)..=max_y.min(y.saturating_add(5)) {
        for candidate_x in x.saturating_sub(5)..=max_x.min(x.saturating_add(5)) {
            let score = score_grid_lines(
                vertical_prefix,
                horizontal_prefix,
                width,
                height,
                candidate_x,
                candidate_y,
                2,
                2,
                cell,
                tolerance,
            );
            if score > best_score {
                best_score = score;
                best_x = candidate_x;
                best_y = candidate_y;
            }
        }
    }

    (best_score, best_x, best_y)
}

fn expand_seed_region(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    cell: u32,
    tolerance: u32,
    seed_score: f32,
) -> Option<GridRegion> {
    let mut left = x;
    let mut right = x;
    let mut up = y;
    let mut down = y;
    let expansion_threshold = 9.7;

    while left >= cell
        && two_by_two_score(
            vertical_prefix,
            horizontal_prefix,
            width,
            height,
            left - cell,
            y,
            cell,
            tolerance,
        ) >= expansion_threshold
    {
        left -= cell;
    }
    while right.saturating_add(cell.saturating_mul(3)) < width
        && two_by_two_score(
            vertical_prefix,
            horizontal_prefix,
            width,
            height,
            right + cell,
            y,
            cell,
            tolerance,
        ) >= expansion_threshold
    {
        right += cell;
    }
    while up >= cell
        && two_by_two_score(
            vertical_prefix,
            horizontal_prefix,
            width,
            height,
            x,
            up - cell,
            cell,
            tolerance,
        ) >= expansion_threshold
    {
        up -= cell;
    }
    while down.saturating_add(cell.saturating_mul(3)) < height
        && two_by_two_score(
            vertical_prefix,
            horizontal_prefix,
            width,
            height,
            x,
            down + cell,
            cell,
            tolerance,
        ) >= expansion_threshold
    {
        down += cell;
    }

    let cols = (right - left) / cell + 2;
    let rows = (down - up) / cell + 2;
    if cols < 2 || rows < 2 || cols > 16 || rows > 18 {
        return None;
    }

    let line_score = score_grid_lines(
        vertical_prefix,
        horizontal_prefix,
        width,
        height,
        left,
        up,
        cols,
        rows,
        cell,
        tolerance,
    );
    if line_score < 7.8 {
        return None;
    }

    let area_cells = cols.saturating_mul(rows);
    let size_bonus = ((area_cells as f32) / 36.0).min(4.0);
    let seed_bonus = (seed_score / 10.0).min(1.8);
    Some(GridRegion {
        x: left,
        y: up,
        width: cols.saturating_mul(cell),
        height: rows.saturating_mul(cell),
        cols,
        rows,
        score: line_score + size_bonus + seed_bonus,
        line_score,
    })
}

fn two_by_two_score(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    cell: u32,
    tolerance: u32,
) -> f32 {
    if x.saturating_add(cell.saturating_mul(2)) >= width
        || y.saturating_add(cell.saturating_mul(2)) >= height
    {
        return 0.0;
    }

    score_grid_lines(
        vertical_prefix,
        horizontal_prefix,
        width,
        height,
        x,
        y,
        2,
        2,
        cell,
        tolerance,
    )
}

fn score_grid_lines(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    cols: u32,
    rows: u32,
    cell: u32,
    tolerance: u32,
) -> f32 {
    let bottom = y.saturating_add(rows.saturating_mul(cell)).min(height);
    let right = x.saturating_add(cols.saturating_mul(cell)).min(width);
    if bottom <= y || right <= x {
        return 0.0;
    }

    let mut vertical_total = 0_u64;
    let mut vertical_samples = 0_u64;
    for index in 0..=cols {
        let line_x = x.saturating_add(index.saturating_mul(cell));
        vertical_total += vertical_segment_sum(
            vertical_prefix,
            width as usize,
            height as usize,
            line_x as i32,
            y as i32,
            bottom as i32,
            tolerance as i32,
        );
        vertical_samples += (bottom - y) as u64 * (tolerance.saturating_mul(2) + 1) as u64;
    }

    let mut horizontal_total = 0_u64;
    let mut horizontal_samples = 0_u64;
    for index in 0..=rows {
        let line_y = y.saturating_add(index.saturating_mul(cell));
        horizontal_total += horizontal_segment_sum(
            horizontal_prefix,
            width as usize,
            height as usize,
            line_y as i32,
            x as i32,
            right as i32,
            tolerance as i32,
        );
        horizontal_samples += (right - x) as u64 * (tolerance.saturating_mul(2) + 1) as u64;
    }

    if vertical_samples == 0 || horizontal_samples == 0 {
        return 0.0;
    }

    let vertical_score = vertical_total as f32 / vertical_samples as f32;
    let horizontal_score = horizontal_total as f32 / horizontal_samples as f32;
    (vertical_score + horizontal_score) / 2.0
}

fn score_outer_box_lines(
    vertical_prefix: &[u32],
    horizontal_prefix: &[u32],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    region_width: u32,
    region_height: u32,
    tolerance: u32,
) -> f32 {
    let bottom = y.saturating_add(region_height).min(height);
    let right = x.saturating_add(region_width).min(width);
    if bottom <= y || right <= x {
        return 0.0;
    }

    let mut vertical_total = 0_u64;
    let mut vertical_samples = 0_u64;
    for line_x in [x, right] {
        vertical_total += vertical_segment_sum(
            vertical_prefix,
            width as usize,
            height as usize,
            line_x as i32,
            y as i32,
            bottom as i32,
            tolerance as i32,
        );
        vertical_samples += (bottom - y) as u64 * (tolerance.saturating_mul(2) + 1) as u64;
    }

    let mut horizontal_total = 0_u64;
    let mut horizontal_samples = 0_u64;
    for line_y in [y, bottom] {
        horizontal_total += horizontal_segment_sum(
            horizontal_prefix,
            width as usize,
            height as usize,
            line_y as i32,
            x as i32,
            right as i32,
            tolerance as i32,
        );
        horizontal_samples += (right - x) as u64 * (tolerance.saturating_mul(2) + 1) as u64;
    }

    if vertical_samples == 0 || horizontal_samples == 0 {
        return 0.0;
    }

    let vertical_score = vertical_total as f32 / vertical_samples as f32;
    let horizontal_score = horizontal_total as f32 / horizontal_samples as f32;
    (vertical_score + horizontal_score) / 2.0
}

fn vertical_segment_sum(
    prefix: &[u32],
    width: usize,
    height: usize,
    x: i32,
    y1: i32,
    y2: i32,
    radius: i32,
) -> u64 {
    let top = y1.clamp(0, height as i32) as usize;
    let bottom = y2.clamp(0, height as i32) as usize;
    let left = (x - radius).clamp(0, width as i32) as usize;
    let right = (x + radius + 1).clamp(0, width as i32) as usize;
    let mut total = 0_u64;
    for sample_x in left..right {
        total += (prefix[bottom * width + sample_x] - prefix[top * width + sample_x]) as u64;
    }
    total
}

fn horizontal_segment_sum(
    prefix: &[u32],
    width: usize,
    height: usize,
    y: i32,
    x1: i32,
    x2: i32,
    radius: i32,
) -> u64 {
    let left = x1.clamp(0, width as i32) as usize;
    let right = x2.clamp(0, width as i32) as usize;
    let top = (y - radius).clamp(0, height as i32) as usize;
    let bottom = (y + radius + 1).clamp(0, height as i32) as usize;
    let stride = width + 1;
    let mut total = 0_u64;
    for sample_y in top..bottom {
        let row = sample_y * stride;
        total += (prefix[row + right] - prefix[row + left]) as u64;
    }
    total
}

fn suppress_grid_regions(
    regions: &mut Vec<GridRegion>,
    image_width: u32,
    image_height: u32,
) -> Vec<GridRegion> {
    for region in regions.iter_mut() {
        normalize_grid_region(region, image_width, image_height);
    }
    regions.retain(|region| !is_obvious_ui_noise(region, image_width, image_height));
    regions.sort_by(|a, b| {
        grid_region_rank(b)
            .total_cmp(&grid_region_rank(a))
            .then_with(|| b.line_score.total_cmp(&a.line_score))
            .then_with(|| {
                b.cols
                    .saturating_mul(b.rows)
                    .cmp(&a.cols.saturating_mul(a.rows))
            })
    });

    let mut selected: Vec<GridRegion> = Vec::new();
    let mut selected_slot_regions = 0_usize;
    for region in regions.iter().cloned() {
        if selected.len() >= MAX_GRID_REGIONS {
            break;
        }
        let is_slot_like = is_slot_like_region(&region);
        if is_slot_like && selected_slot_regions >= MAX_SELECTED_SLOT_REGIONS {
            continue;
        }
        if selected
            .iter()
            .any(|existing| grid_region_iou(existing, &region) > 0.48)
        {
            continue;
        }
        if is_contained_by_grid_region(&region, &selected) {
            continue;
        }
        if is_slot_like {
            selected_slot_regions += 1;
        }
        selected.push(region);
    }

    selected.sort_by(|a, b| a.y.cmp(&b.y).then_with(|| a.x.cmp(&b.x)));
    selected
}

fn grid_region_rank(region: &GridRegion) -> f32 {
    let area_cells = region.cols.saturating_mul(region.rows) as f32;
    region.score + (area_cells.sqrt() * 0.32).min(3.2)
}

fn is_slot_like_region(region: &GridRegion) -> bool {
    let area_cells = region.cols.saturating_mul(region.rows);
    region.cols <= 4 && region.rows <= 3 && area_cells <= 4
}

fn normalize_grid_region(region: &mut GridRegion, image_width: u32, image_height: u32) {
    let cell_width = (region.width / region.cols.max(1)).max(1);
    let cell_height = (region.height / region.rows.max(1)).max(1);
    if region.y < 48 && region.rows > 4 && region.y.saturating_add(region.height) <= image_height {
        region.y = region.y.saturating_add(cell_height);
        region.rows = region.rows.saturating_sub(1);
        region.height = region.height.saturating_sub(cell_height);
    }

    if region.x < 48 && region.cols > 4 && region.x.saturating_add(region.width) <= image_width {
        region.x = region.x.saturating_add(cell_width);
        region.cols = region.cols.saturating_sub(1);
        region.width = region.width.saturating_sub(cell_width);
    }
}

fn is_obvious_ui_noise(region: &GridRegion, image_width: u32, image_height: u32) -> bool {
    if image_width >= 900 && region.x < image_width / 3 && region.y < 120 {
        return true;
    }
    if image_width >= 1500 {
        let stash_cutoff = ((image_width as f32) * 0.615).round() as u32;
        if region.x >= stash_cutoff {
            return true;
        }
        if region.x > image_width / 2 && region.x.saturating_add(region.width) > stash_cutoff {
            return true;
        }
    }
    if region.rows >= 10 && region.cols < 9 {
        return true;
    }
    if region.y < 40 && region.rows <= 3 {
        return true;
    }
    if region.y < 60 && region.cols < 9 && region.rows < 8 {
        return true;
    }
    if region.y > image_height.saturating_sub(180) && region.rows <= 2 {
        return true;
    }
    if region.x > image_width.saturating_sub(180) && region.cols <= 3 {
        return true;
    }
    if region.y > image_height.saturating_sub(90) {
        return true;
    }
    false
}

fn is_contained_by_grid_region(region: &GridRegion, selected: &[GridRegion]) -> bool {
    let area = region.width.saturating_mul(region.height);
    if area == 0 {
        return true;
    }
    selected.iter().any(|existing| {
        grid_region_intersection_area(region, existing) as f32 / area as f32 > 0.88
            && existing.score >= region.score * 0.92
    })
}

fn grid_region_iou(a: &GridRegion, b: &GridRegion) -> f32 {
    let intersection = grid_region_intersection_area(a, b);
    if intersection == 0 {
        return 0.0;
    }
    let area_a = a.width.saturating_mul(a.height);
    let area_b = b.width.saturating_mul(b.height);
    intersection as f32 / (area_a + area_b - intersection) as f32
}

fn grid_region_intersection_area(a: &GridRegion, b: &GridRegion) -> u32 {
    rect_intersection_area(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height)
}

fn suppress_overlapping_candidates(mut candidates: Vec<Candidate>) -> Vec<Candidate> {
    candidates.sort_by(|a, b| candidate_rank(b).total_cmp(&candidate_rank(a)));
    let mut selected: Vec<Candidate> = Vec::new();

    for candidate in candidates {
        if selected.len() >= MAX_DETECTIONS {
            break;
        }

        // Two text-anchored detections came from different labels, so both
        // items really exist even when their estimated boxes overlap (the
        // boxes are guesses; the labels are not). Only when the label centers
        // nearly coincide is it the same label read twice and resolved to two
        // different items.
        let overlaps_existing = selected.iter().any(|existing| {
            if existing.text_anchored && candidate.text_anchored {
                match (existing.label_center, candidate.label_center) {
                    (Some((ax, ay)), Some((bx, by))) => {
                        ax.abs_diff(bx) < 30 && ay.abs_diff(by) < 14
                    }
                    _ => false,
                }
            } else {
                intersection_over_union(existing, &candidate) > 0.28
            }
        });

        let contained_by_existing = selected.iter().any(|existing| {
            !(existing.text_anchored && candidate.text_anchored)
                && candidate_containment(existing, &candidate) > 0.78
        });

        // An image-based pick whose box covers the label of an accepted text
        // detection is a second read of the same slot, even when the boxes
        // are misaligned enough to dodge the IOU check.
        // The label row sits a few pixels above the visual item box, so give
        // the containment test some upward slack.
        let covers_text_label = !candidate.text_anchored
            && selected.iter().any(|existing| {
                existing.label_center.is_some_and(|(cx, cy)| {
                    cx >= candidate.x
                        && cx < candidate.x.saturating_add(candidate.width)
                        && cy >= candidate.y.saturating_sub(16)
                        && cy < candidate.y.saturating_add(candidate.height)
                })
            });

        if !overlaps_existing && !contained_by_existing && !covers_text_label {
            selected.push(candidate);
        }
    }

    selected
}

fn candidate_containment(existing: &Candidate, candidate: &Candidate) -> f32 {
    let intersection = candidate_intersection_area(existing, candidate);
    if intersection == 0 {
        return 0.0;
    }
    let candidate_area = candidate.width.saturating_mul(candidate.height);
    if candidate_area == 0 {
        return 0.0;
    }
    intersection as f32 / candidate_area as f32
}

fn candidate_rank(candidate: &Candidate) -> f32 {
    let area_cells = candidate
        .reference
        .width_cells
        .saturating_mul(candidate.reference.height_cells);
    let text_bonus = if candidate.text_anchored { 0.50 } else { 0.0 };
    candidate.score + (area_cells as f32 * 0.03).min(0.22) + text_bonus
}

fn aggregate_candidates(candidates: Vec<Candidate>, price_mode: PriceMode) -> Vec<RecognizedItem> {
    let mut by_item: HashMap<String, RecognizedItem> = HashMap::new();

    for candidate in candidates {
        let item = candidate.reference.item;
        let unit_price = price_mode.value(&item);
        let entry = by_item
            .entry(item.id.clone())
            .or_insert_with(|| RecognizedItem {
                item,
                quantity: 0,
                confidence: 0.0,
                unit_price,
                total_price: Some(0),
                positions: Vec::new(),
                ocr_text: None,
            });

        // The same physical item can be reported by more than one path (or by
        // neighbouring OCR tiles); only count positions that don't overlap.
        let duplicate_position = entry.positions.iter().any(|(x, y, width, height)| {
            let intersection = rect_intersection_area(
                *x,
                *y,
                *width,
                *height,
                candidate.x,
                candidate.y,
                candidate.width,
                candidate.height,
            );
            let smaller = width
                .saturating_mul(*height)
                .min(candidate.width.saturating_mul(candidate.height));
            // Estimated boxes for the same item never overlap when the slots
            // are truly distinct, so treat any real intersection as the same
            // physical item seen twice.
            smaller > 0 && intersection * 20 > smaller
        });
        if !duplicate_position {
            entry.quantity += 1;
            entry
                .positions
                .push((candidate.x, candidate.y, candidate.width, candidate.height));
        }
        if candidate.score >= entry.confidence && candidate.ocr_text.is_some() {
            entry.ocr_text = candidate.ocr_text.clone();
        }
        entry.confidence = entry.confidence.max(candidate.score);
        entry.total_price = entry
            .unit_price
            .map(|price| price.saturating_mul(entry.quantity as i64));
    }

    let mut items: Vec<_> = by_item.into_values().collect();
    items.sort_by(|a, b| {
        b.total_price
            .unwrap_or_default()
            .cmp(&a.total_price.unwrap_or_default())
            .then_with(|| b.confidence.total_cmp(&a.confidence))
    });
    items
}

fn intersection_over_union(a: &Candidate, b: &Candidate) -> f32 {
    let intersection = candidate_intersection_area(a, b);
    if intersection == 0 {
        return 0.0;
    }

    let area_a = a.width.saturating_mul(a.height);
    let area_b = b.width.saturating_mul(b.height);
    intersection as f32 / (area_a + area_b - intersection) as f32
}

fn candidate_intersection_area(a: &Candidate, b: &Candidate) -> u32 {
    rect_intersection_area(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height)
}

#[allow(clippy::too_many_arguments)]
fn rect_intersection_area(
    ax: u32,
    ay: u32,
    aw: u32,
    ah: u32,
    bx: u32,
    by: u32,
    bw: u32,
    bh: u32,
) -> u32 {
    let ax2 = ax.saturating_add(aw);
    let ay2 = ay.saturating_add(ah);
    let bx2 = bx.saturating_add(bw);
    let by2 = by.saturating_add(bh);

    let intersection_width = ax2.min(bx2).saturating_sub(ax.max(bx));
    let intersection_height = ay2.min(by2).saturating_sub(ay.max(by));
    intersection_width.saturating_mul(intersection_height)
}

fn signature_from_region(
    image: &RgbaImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> ImageSignature {
    let mut values = [0.0_f32; HASH_BITS];
    let mut color = Box::new([0.0_f32; COLOR_VALUES]);
    let mut small_gray = [0.0_f32; COLOR_PIXELS];
    let mut sum = 0.0;

    for dest_y in 0..HASH_SIDE {
        for dest_x in 0..HASH_SIDE {
            let source_x = x + ((dest_x as f32 + 0.5) * width as f32 / HASH_SIDE as f32) as u32;
            let source_y = y + ((dest_y as f32 + 0.5) * height as f32 / HASH_SIDE as f32) as u32;
            let pixel = image.get_pixel(
                source_x.min(image.width().saturating_sub(1)),
                source_y.min(image.height().saturating_sub(1)),
            );
            let alpha = pixel[3] as f32 / 255.0;
            let red = pixel[0] as f32 * alpha + 24.0 * (1.0 - alpha);
            let green = pixel[1] as f32 * alpha + 24.0 * (1.0 - alpha);
            let blue = pixel[2] as f32 * alpha + 24.0 * (1.0 - alpha);
            let gray = red * 0.299 + green * 0.587 + blue * 0.114;
            let index = (dest_y * HASH_SIDE + dest_x) as usize;
            values[index] = gray;
            sum += gray;
        }
    }

    for dest_y in 0..COLOR_SIDE {
        for dest_x in 0..COLOR_SIDE {
            let source_x = x + ((dest_x as f32 + 0.5) * width as f32 / COLOR_SIDE as f32) as u32;
            let source_y = y + ((dest_y as f32 + 0.5) * height as f32 / COLOR_SIDE as f32) as u32;
            let pixel = image.get_pixel(
                source_x.min(image.width().saturating_sub(1)),
                source_y.min(image.height().saturating_sub(1)),
            );
            let alpha = pixel[3] as f32 / 255.0;
            let red = pixel[0] as f32 * alpha + 24.0 * (1.0 - alpha);
            let green = pixel[1] as f32 * alpha + 24.0 * (1.0 - alpha);
            let blue = pixel[2] as f32 * alpha + 24.0 * (1.0 - alpha);
            let index = ((dest_y * COLOR_SIDE + dest_x) * 3) as usize;
            color[index] = red / 255.0;
            color[index + 1] = green / 255.0;
            color[index + 2] = blue / 255.0;
            small_gray[(dest_y * COLOR_SIDE + dest_x) as usize] =
                (red * 0.299 + green * 0.587 + blue * 0.114) / 255.0;
        }
    }

    let mut edge = Box::new([0.0_f32; COLOR_PIXELS]);
    for dest_y in 0..COLOR_SIDE {
        for dest_x in 0..COLOR_SIDE {
            let mut gx = 0.0;
            let mut gy = 0.0;
            if dest_x > 0 && dest_x + 1 < COLOR_SIDE {
                gx = (small_gray[(dest_y * COLOR_SIDE + dest_x + 1) as usize]
                    - small_gray[(dest_y * COLOR_SIDE + dest_x - 1) as usize])
                    .abs();
            }
            if dest_y > 0 && dest_y + 1 < COLOR_SIDE {
                gy = (small_gray[((dest_y + 1) * COLOR_SIDE + dest_x) as usize]
                    - small_gray[((dest_y - 1) * COLOR_SIDE + dest_x) as usize])
                    .abs();
            }
            edge[(dest_y * COLOR_SIDE + dest_x) as usize] = (gx + gy) * 0.5;
        }
    }
    let edge_norm = edge.iter().map(|value| value * value).sum::<f32>().sqrt();
    if edge_norm > 0.0 {
        for value in edge.iter_mut() {
            *value /= edge_norm;
        }
    }

    let mean = sum / HASH_BITS as f32;
    let variance = values
        .iter()
        .map(|value| {
            let delta = value - mean;
            delta * delta
        })
        .sum::<f32>()
        / HASH_BITS as f32;

    let mut bits = [0_u64; 4];
    for (index, value) in values.iter().enumerate() {
        if *value > mean {
            bits[index / 64] |= 1_u64 << (index % 64);
        }
    }

    ImageSignature {
        bits,
        detail: variance.sqrt(),
        color,
        edge,
    }
}

fn similarity(left: &ImageSignature, right: &ImageSignature) -> f32 {
    let distance = left
        .bits
        .iter()
        .zip(right.bits.iter())
        .map(|(left, right)| (left ^ right).count_ones())
        .sum::<u32>();

    let hash_score = 1.0 - distance as f32 / HASH_BITS as f32;
    let detail_delta = (left.detail - right.detail).abs();
    let detail_score = (1.0 - detail_delta / 90.0).clamp(0.0, 1.0);
    let color_mse = left
        .color
        .iter()
        .zip(right.color.iter())
        .map(|(left, right)| {
            let delta = left - right;
            delta * delta
        })
        .sum::<f32>()
        / COLOR_VALUES as f32;
    let color_score = (1.0 - color_mse.sqrt() / 0.55).clamp(0.0, 1.0);
    let edge_score = left
        .edge
        .iter()
        .zip(right.edge.iter())
        .map(|(left, right)| left * right)
        .sum::<f32>()
        .clamp(0.0, 1.0);

    let raw = hash_score * 0.20 + detail_score * 0.08 + color_score * 0.38 + edge_score * 0.34;
    raw.sqrt().clamp(0.0, 1.0)
}
