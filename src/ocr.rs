use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use image::RgbaImage;
use image::imageops::FilterType;
use ocrs::{ImageSource, OcrEngine, OcrEngineParams, TextItem};
use rten::Model;

const DETECTION_MODEL_FILE: &str = "text-detection.rten";
const RECOGNITION_MODEL_FILE: &str = "text-recognition.rten";
const DETECTION_MODEL_URL: &str =
    "https://ocrs-models.s3-accelerate.amazonaws.com/text-detection.rten";
const RECOGNITION_MODEL_URL: &str =
    "https://ocrs-models.s3-accelerate.amazonaws.com/text-recognition.rten";
const MATCH_FLOOR: f32 = 0.6;

pub struct LabelReader {
    engine: OcrEngine,
}

#[derive(Clone, Debug)]
pub struct TextRegion {
    pub text: String,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Slot names and other fixed UI captions that must never be treated as an
/// item label. Japanese client slot names are not in this list because the
/// (Latin-only) recognition model cannot read them in the first place.
const UI_LABELS: &[&str] = &[
    "HEADSET",
    "HEADWEAR",
    "FACE COVER",
    "FACECOVER",
    "EYEWEAR",
    "ARMBAND",
    "ARM BAND",
    "BODY ARMOR",
    "BODYARMOR",
    "DOG TAG",
    "DOGTAG",
    "ON SLING",
    "HOLSTER",
    "SCABBARD",
    "SHEATH",
    "TACTICAL RIG",
    "POCKETS",
    "POCKET",
    "BACKPACK",
    "POUCH",
    "SECURED POUCH",
    "SPECIAL SLOTS",
    "SPECIAL SLOT",
    "SPEC",
    "QUICK USE",
    "PRIMARY",
    "SECONDARY",
    "SEARCH",
    "SORT",
    "SORTING TABLE",
    "KG",
    "USEC",
    "BEAR",
];

pub fn is_ui_label(text: &str) -> bool {
    let normalized = normalize_label(text);
    // One- or two-character fragments match too many short names by accident.
    if normalized.chars().filter(|ch| ch.is_alphanumeric()).count() < 3 {
        return true;
    }
    // Durability/ammo counters ("30/30"), money and weight readouts are all digits.
    if normalized
        .chars()
        .filter(|ch| ch.is_alphanumeric())
        .all(|ch| ch.is_ascii_digit())
    {
        return true;
    }
    UI_LABELS.iter().any(|label| normalized == *label)
}

static READER: OnceLock<Option<LabelReader>> = OnceLock::new();

pub fn shared_reader(models_dir: &Path) -> Option<&'static LabelReader> {
    READER
        .get_or_init(|| match LabelReader::load(models_dir) {
            Ok(reader) => Some(reader),
            Err(err) => {
                eprintln!("ocr label reader disabled: {err:#}");
                None
            }
        })
        .as_ref()
}

impl LabelReader {
    pub fn load(models_dir: &Path) -> Result<Self> {
        let detection_path = ensure_model(models_dir, DETECTION_MODEL_FILE, DETECTION_MODEL_URL)?;
        let recognition_path =
            ensure_model(models_dir, RECOGNITION_MODEL_FILE, RECOGNITION_MODEL_URL)?;

        let detection_model = Model::load_file(&detection_path)
            .with_context(|| format!("failed to load {}", detection_path.display()))?;
        let recognition_model = Model::load_file(&recognition_path)
            .with_context(|| format!("failed to load {}", recognition_path.display()))?;

        let engine = OcrEngine::new(OcrEngineParams {
            detection_model: Some(detection_model),
            recognition_model: Some(recognition_model),
            ..Default::default()
        })
        .map_err(|err| anyhow!("failed to build ocr engine: {err}"))?;

        Ok(Self { engine })
    }

    pub fn read_label(&self, crop: &RgbaImage) -> Option<String> {
        if crop.width() < 8 || crop.height() < 6 {
            return None;
        }

        let scale = (96.0 / crop.height() as f32).clamp(2.0, 5.0);
        let scaled = image::imageops::resize(
            crop,
            (crop.width() as f32 * scale) as u32,
            (crop.height() as f32 * scale) as u32,
            FilterType::CatmullRom,
        );
        let rgb = image::DynamicImage::ImageRgba8(scaled).to_rgb8();

        let source = ImageSource::from_bytes(rgb.as_raw(), rgb.dimensions()).ok()?;
        let input = self.engine.prepare_input(source).ok()?;
        let words = self.engine.detect_words(&input).ok()?;
        if words.is_empty() {
            return None;
        }
        let lines = self.engine.find_text_lines(&input, &words);
        let texts = self.engine.recognize_text(&input, &lines).ok()?;

        let mut combined = String::new();
        for line in texts.into_iter().flatten() {
            let text = line.to_string();
            if text.trim().is_empty() {
                continue;
            }
            if !combined.is_empty() {
                combined.push(' ');
            }
            combined.push_str(text.trim());
        }

        let normalized = normalize_label(&combined);
        if normalized.is_empty() {
            None
        } else {
            Some(normalized)
        }
    }

    /// OCR an image region and return recognized text lines, each as its
    /// per-word boxes mapped back to the original (unscaled) coordinates.
    pub fn read_text_lines(&self, image: &RgbaImage, scale: f32) -> Vec<Vec<TextRegion>> {
        if image.width() < 32 || image.height() < 16 {
            return Vec::new();
        }

        let scaled;
        let source_image = if scale > 1.01 {
            scaled = image::imageops::resize(
                image,
                (image.width() as f32 * scale) as u32,
                (image.height() as f32 * scale) as u32,
                FilterType::CatmullRom,
            );
            &scaled
        } else {
            image
        };
        let rgb = image::DynamicImage::ImageRgba8(source_image.clone()).to_rgb8();

        let Ok(source) = ImageSource::from_bytes(rgb.as_raw(), rgb.dimensions()) else {
            return Vec::new();
        };
        let Ok(input) = self.engine.prepare_input(source) else {
            return Vec::new();
        };
        let Ok(words) = self.engine.detect_words(&input) else {
            return Vec::new();
        };
        if words.is_empty() {
            return Vec::new();
        }
        let lines = self.engine.find_text_lines(&input, &words);
        let Ok(texts) = self.engine.recognize_text(&input, &lines) else {
            return Vec::new();
        };

        let mut lines_out = Vec::new();
        for line in texts.into_iter().flatten() {
            let mut words_out = Vec::new();
            for word in line.words() {
                // Neighbouring slot labels are often glued into one "word"
                // ("VBAC" = "V" + "BAC"). The per-character boxes reveal the
                // slot gap, so split on abnormally wide inter-character gaps.
                for segment in split_word_at_gaps(&word) {
                    let (text, left, top, right, bottom) = segment;
                    let left = (left / scale).max(0.0) as u32;
                    let top = (top / scale).max(0.0) as u32;
                    let right = ((right / scale) as u32).min(image.width());
                    let bottom = ((bottom / scale) as u32).min(image.height());
                    let text = normalize_label(&text);
                    if text.is_empty() || right <= left || bottom <= top {
                        continue;
                    }

                    words_out.push(TextRegion {
                        text,
                        x: left,
                        y: top,
                        width: right - left,
                        height: bottom - top,
                    });
                }
            }
            if !words_out.is_empty() {
                lines_out.push(words_out);
            }
        }

        lines_out
    }
}

/// Split one OCR word into segments wherever the horizontal gap between two
/// consecutive characters is far larger than the typical character advance.
/// Returns (text, left, top, right, bottom) tuples in scaled coordinates.
fn split_word_at_gaps(word: &ocrs::TextWord) -> Vec<(String, f32, f32, f32, f32)> {
    let chars: Vec<_> = word.chars().to_vec();
    if chars.is_empty() {
        return Vec::new();
    }

    let mut widths: Vec<f32> = chars
        .iter()
        .map(|ch| (ch.rect.right() - ch.rect.left()) as f32)
        .filter(|width| *width > 0.5)
        .collect();
    widths.sort_by(f32::total_cmp);
    let median_width = widths.get(widths.len() / 2).copied().unwrap_or(8.0);

    // The recognizer stretches a character's rect up to the start of the
    // next one, so a slot gap shows up as one abnormally wide character
    // ("V[460..748]"), not as space between rects. Cap such rects at a
    // typical advance and split right after them.
    let effective_right: Vec<f32> = chars
        .iter()
        .enumerate()
        .map(|(index, ch)| {
            let left = ch.rect.left() as f32;
            let right = ch.rect.right() as f32;
            if index + 1 < chars.len() && right - left > median_width * 2.2 + 4.0 {
                left + median_width
            } else {
                right
            }
        })
        .collect();

    let mut segments = Vec::new();
    let mut start = 0;
    for index in 1..chars.len() {
        let gap = chars[index].rect.left() as f32 - effective_right[index - 1];
        if gap > median_width * 1.6 + 3.0 {
            segments.push((start, index));
            start = index;
        }
    }
    segments.push((start, chars.len()));

    segments
        .into_iter()
        .map(|(from, to)| {
            let segment = &chars[from..to];
            let text: String = segment.iter().map(|ch| ch.char).collect();
            let left = segment
                .iter()
                .map(|ch| ch.rect.left() as f32)
                .fold(f32::MAX, f32::min);
            let top = segment
                .iter()
                .map(|ch| ch.rect.top() as f32)
                .fold(f32::MAX, f32::min);
            let right = segment
                .iter()
                .enumerate()
                .map(|(offset, _)| effective_right[from + offset])
                .fold(0.0_f32, f32::max);
            let bottom = segment
                .iter()
                .map(|ch| ch.rect.bottom() as f32)
                .fold(0.0_f32, f32::max);
            (text, left, top, right, bottom)
        })
        .collect()
}

pub fn short_name_score(ocr_text: &str, short_name: &str) -> f32 {
    let left = normalize_label(ocr_text);
    let right = normalize_label(short_name);
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    if left == right {
        return 1.0;
    }

    // The OCR band can pick up neighbouring labels (container names, durability
    // text), so also try every contiguous token window of the OCR text.
    let tokens: Vec<&str> = left.split(' ').collect();
    let mut best = string_pair_score(&left, &right);
    if tokens.len() > 1 {
        for start in 0..tokens.len() {
            for end in start + 1..=tokens.len() {
                let window = tokens[start..end].join(" ");
                if window.len() >= 3 && window != left {
                    best = best.max(string_pair_score(&window, &right));
                }
            }
        }
    }
    best
}

/// Score one OCR window string against one short name, without re-splitting
/// the window into tokens. Both sides must already be normalized.
pub fn window_pair_score(window: &str, short_name: &str) -> f32 {
    string_pair_score(&normalize_label(window), &normalize_label(short_name))
}

fn string_pair_score(left: &str, right: &str) -> f32 {
    if left == right {
        return 1.0;
    }

    // OCR frequently drops or invents punctuation ("PP-91" -> "PP91"), so
    // matching on letters and digits alone is almost as good as exact.
    let left_alnum_only: String = left.chars().filter(|ch| ch.is_alphanumeric()).collect();
    let right_alnum_only: String = right.chars().filter(|ch| ch.is_alphanumeric()).collect();
    if !left_alnum_only.is_empty() && left_alnum_only == right_alnum_only {
        return 0.97;
    }

    let left_chars: Vec<char> = left.chars().collect();
    let right_chars: Vec<char> = right.chars().collect();

    // The game truncates long short names, so treat a clean prefix as a strong
    // match — but only when it covers a meaningful part of the longer string,
    // otherwise a short fragment latches onto any long name sharing its head.
    let min_len = left_chars.len().min(right_chars.len());
    let cover = min_len as f32 / left_chars.len().max(right_chars.len()) as f32;
    // When the OCR window is the shorter side it is a clipped read of a
    // longer short name (benign); a longer window absorbing a short name is
    // how junk swallows its neighbours, so that direction stays stricter.
    let prefix_cover_min = if left_chars.len() <= right_chars.len() {
        0.40
    } else {
        0.50
    };
    if min_len >= 4 && cover >= prefix_cover_min && left_chars[..min_len] == right_chars[..min_len]
    {
        return cover.max(0.85);
    }

    // OCR often glues a label to the tail of its neighbour ("MOD1ER BAYONET"),
    // so a clean suffix is almost as strong as a clean prefix.
    if min_len >= 5
        && cover >= 0.5
        && left_chars[left_chars.len() - min_len..] == right_chars[right_chars.len() - min_len..]
    {
        return cover.max(0.85);
    }

    // Short labels garble easily and one wrong character can jump to a
    // different item, so demand exact matches for them and a tighter floor
    // for mid-length ones.
    let left_alnum = left_chars.iter().filter(|ch| ch.is_alphanumeric()).count();
    let right_alnum = right_chars.iter().filter(|ch| ch.is_alphanumeric()).count();
    let floor = match left_alnum.min(right_alnum) {
        0..=4 => return 0.0,
        // One OCR misread in a 5-6 char label ("PRAVER" -> "Prayer") lands at
        // ~0.83; anything looser starts matching wrong items.
        5..=6 => 0.83,
        _ => MATCH_FLOOR,
    };

    let distance = levenshtein(&left_chars, &right_chars);
    let max_len = left_chars.len().max(right_chars.len());
    let ratio = 1.0 - distance as f32 / max_len as f32;
    if ratio < floor { 0.0 } else { ratio }
}

/// True when two short labels differ by exactly one character edit on their
/// alphanumeric content — the typical single-glyph OCR misread ("PPE" for
/// "Pipe"). Exact matches return false; use this only as a rescue check.
pub fn short_label_lev1(text: &str, short_name: &str) -> bool {
    let left: Vec<char> = normalize_label(text)
        .chars()
        .filter(|ch| ch.is_alphanumeric())
        .collect();
    let right: Vec<char> = normalize_label(short_name)
        .chars()
        .filter(|ch| ch.is_alphanumeric())
        .collect();
    if left == right {
        return false;
    }
    if !(3..=6).contains(&left.len()) || !(3..=6).contains(&right.len()) {
        return false;
    }
    levenshtein(&left, &right) == 1
}

pub fn normalize_label(text: &str) -> String {
    let mut normalized = String::new();
    let mut last_was_space = true;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !last_was_space {
                normalized.push(' ');
                last_was_space = true;
            }
            continue;
        }
        if ch.is_alphanumeric() || matches!(ch, '-' | '.' | '/' | '+' | '\'') {
            for upper in ch.to_uppercase() {
                normalized.push(upper);
            }
            last_was_space = false;
        }
    }
    // Strip stray punctuation picked up at word edges ("-KATT" -> "KATT").
    normalized
        .split(' ')
        .map(|token| token.trim_matches(['-', '.', '/', '+', '\'']))
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn levenshtein(left: &[char], right: &[char]) -> usize {
    if left.is_empty() {
        return right.len();
    }
    if right.is_empty() {
        return left.len();
    }

    let mut previous: Vec<usize> = (0..=right.len()).collect();
    let mut current = vec![0; right.len() + 1];

    for (row, left_ch) in left.iter().enumerate() {
        current[0] = row + 1;
        for (col, right_ch) in right.iter().enumerate() {
            let substitution = previous[col] + usize::from(left_ch != right_ch);
            current[col + 1] = substitution
                .min(previous[col + 1] + 1)
                .min(current[col] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }

    previous[right.len()]
}

fn ensure_model(models_dir: &Path, file_name: &str, url: &str) -> Result<PathBuf> {
    let path = models_dir.join(file_name);
    if path.exists() {
        return Ok(path);
    }

    std::fs::create_dir_all(models_dir)
        .with_context(|| format!("failed to create {}", models_dir.display()))?;

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(180))
        .build()
        .context("failed to build http client for ocr model download")?;
    let response = client
        .get(url)
        .send()
        .and_then(|response| response.error_for_status())
        .with_context(|| format!("failed to download {url}"))?;
    let bytes = response
        .bytes()
        .with_context(|| format!("failed to read body of {url}"))?;

    let temp_path = path.with_extension("rten.part");
    std::fs::write(&temp_path, &bytes)
        .with_context(|| format!("failed to write {}", temp_path.display()))?;
    std::fs::rename(&temp_path, &path)
        .with_context(|| format!("failed to move model into {}", path.display()))?;

    Ok(path)
}
