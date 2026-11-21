use anyhow::{Result, ensure};
use base64::Engine;
use image::RgbImage;
use serde_json::Value;

pub const IMAGE_PAD: u32 = 248056;

pub struct Picture {
    pub position: usize,
    pub nx: u32,
    pub ny: u32,
    pub rgb: Vec<u8>,
}

pub async fn prepare(part: &Value, maximum: usize) -> Result<Picture> {
    let url = part
        .get("image_url")
        .or_else(|| part.get("image"))
        .unwrap_or(&Value::Null);
    let url = url
        .as_str()
        .or_else(|| url["url"].as_str())
        .ok_or_else(|| anyhow::anyhow!("Missing image URL"))?;
    let data = if url.starts_with("data:") {
        base64::engine::general_purpose::STANDARD.decode(
            url.split_once(',')
                .ok_or_else(|| anyhow::anyhow!("Invalid image data URL"))?
                .1,
        )?
    } else if url.starts_with("http://") || url.starts_with("https://") {
        reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()?
            .get(url)
            .send()
            .await?
            .error_for_status()?
            .bytes()
            .await?
            .to_vec()
    } else {
        tokio::fs::read(url.trim_start_matches("file://")).await?
    };
    tokio::task::spawn_blocking(move || {
        let image = image::load_from_memory(&data)?.to_rgb8();
        let (w, h) = image.dimensions();
        ensure!(
            w > 0 && h > 0 && maximum >= 8,
            "Invalid image dimensions or token limit"
        );
        let (w, h) = (w as f64, h as f64);
        let (mut wb, mut hb) = (
            ((w / 32. + 0.5).floor() as u32).max(1) * 32,
            ((h / 32. + 0.5).floor() as u32).max(1) * 32,
        );
        if wb as u64 * hb as u64 > maximum as u64 * 1024 {
            let scale = (w * h / (maximum as f64 * 1024.)).sqrt();
            wb = ((w / scale / 32.).floor() as u32).max(1) * 32;
            hb = ((h / scale / 32.).floor() as u32).max(1) * 32;
        } else if wb * hb < 8 * 1024 {
            let scale = (8. * 1024. / (w * h)).sqrt();
            wb = (w * scale / 32.).ceil() as u32 * 32;
            hb = (h * scale / 32.).ceil() as u32 * 32;
        }
        Ok(Picture {
            position: 0,
            nx: wb / 32,
            ny: hb / 32,
            rgb: resize(&image, wb, hb),
        })
    })
    .await?
}

fn cubic(mut x: f64) -> f64 {
    x = x.abs();
    if x < 1. {
        ((1.5 * x - 2.5) * x) * x + 1.
    } else if x < 2. {
        ((-0.5 * x + 2.5) * x - 4.) * x + 2.
    } else {
        0.
    }
}

fn coefficients(input: u32, output: u32) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let filter = scale.max(1.);
    (0..output)
        .map(|x| {
            let center = (x as f64 + 0.5) * scale;
            let start = ((center - 2. * filter + 0.5) as i64).max(0) as usize;
            let end = ((center + 2. * filter + 0.5) as u32).min(input) as usize;
            let weights: Vec<_> = (start..end)
                .map(|i| cubic((i as f64 - center + 0.5) / filter))
                .collect();
            let sum: f64 = weights.iter().sum();
            (
                start,
                weights
                    .iter()
                    .map(|v| (v / sum * (1 << 22) as f64).round() as i32)
                    .collect(),
            )
        })
        .collect()
}

// Pillow's RGB bicubic path rounds to 8 bits after each separable pass, with 22-bit coefficients.
pub fn resize(image: &RgbImage, width: u32, height: u32) -> Vec<u8> {
    let mut pixels = image.as_raw().clone();
    if width != image.width() {
        let weights = coefficients(image.width(), width);
        let mut horizontal = vec![0; width as usize * image.height() as usize * 3];
        for y in 0..image.height() as usize {
            for (x, (start, weights)) in weights.iter().enumerate() {
                for c in 0..3 {
                    let sum = weights
                        .iter()
                        .enumerate()
                        .fold(1 << 21, |sum, (i, weight)| {
                            sum + pixels[(y * image.width() as usize + start + i) * 3 + c] as i32
                                * weight
                        });
                    horizontal[(y * width as usize + x) * 3 + c] = (sum >> 22).clamp(0, 255) as u8;
                }
            }
        }
        pixels = horizontal;
    }
    if height != image.height() {
        let mut vertical = vec![0; width as usize * height as usize * 3];
        for (y, (start, weights)) in coefficients(image.height(), height).iter().enumerate() {
            for x in 0..width as usize * 3 {
                let sum = weights
                    .iter()
                    .enumerate()
                    .fold(1 << 21, |sum, (i, weight)| {
                        sum + pixels[(start + i) * width as usize * 3 + x] as i32 * weight
                    });
                vertical[y * width as usize * 3 + x] = (sum >> 22).clamp(0, 255) as u8;
            }
        }
        pixels = vertical;
    }
    pixels
}
