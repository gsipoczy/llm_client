use std::process::Command;
use crate::mods::client::ProviderClient;
use crate::mods::constants::{OLLAMA_MODEL, OPENAI_MODEL, ANTHROPIC_MODEL, OPENAI_IMAGE_MODEL};
use rig_agent::AgentBuilder;
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde::Deserialize;
use std::env;
use crate::mods::client::ClientError;
use image::imageops::FilterType;
use std::io::Cursor;


/// Executes a shell pipeline to find the default network route gateway.
pub fn get_windows_host_ip() -> Option<String> {
    let output = Command::new("sh")
        .arg("-c")
        .arg("ip route | grep default | awk '{print $3}'")
        .output()
        .ok()?;

    if output.status.success() {
        let ip_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !ip_str.is_empty() {
            return Some(ip_str);
        }
    }
    None
}

pub fn builder(client: &ProviderClient) -> AgentBuilder {
    match client {
        ProviderClient::Ollama(c) => {
            AgentBuilder::new(c.completion(OLLAMA_MODEL))
        },
        ProviderClient::OpenAi(c) => {
            AgentBuilder::new(c.completion(OPENAI_MODEL))
        },
        ProviderClient::Anthropic(c) => {
            AgentBuilder::new(c.completion(ANTHROPIC_MODEL))
        },
    }
}

pub fn client_info(client: &ProviderClient) {
    match client {
        ProviderClient::Ollama(_c) => {
            println!("Using Ollama model: {}", OLLAMA_MODEL);
        },
        ProviderClient::OpenAi(_c) => {
            println!("Using OpenAI model: {}", OPENAI_MODEL);
        },
        ProviderClient::Anthropic(_c) => {
            println!("Using Anthropic model: {}", ANTHROPIC_MODEL);

        },
    }
}



#[derive(Deserialize)]
struct OpenAiImageResponse {
    data: Vec<OpenAiImageData>,
}

#[derive(Deserialize)]
struct OpenAiImageData {
    b64_json: Option<String>,
}

/// Generates an image via OpenAI's Image API and downscales it using Nearest-Neighbor
/// to `target_size x target_size` (e.g., 32 or 64) for crisp retro pixel-art sprites.
pub async fn generate_image_png(prompt: &str, target_size: u32) -> Result<Vec<u8>, ClientError> {
    let api_key = env::var("OPENAI_API_KEY").map_err(|_| {
        ClientError::InitializationFailed("OPENAI_API_KEY not set for image generation".into())
    })?;

    let http = reqwest::Client::new();
    let body = serde_json::json!({
        "model": OPENAI_IMAGE_MODEL,
        "prompt": prompt,
        "n": 1,
        "size": "1024x1024",
        "output_format": "png"
    });

    let resp = http
        .post("https://api.openai.com/v1/images/generations")
        .bearer_auth(api_key)
        .json(&body)
        .send()
        .await
        .map_err(|e| ClientError::InitializationFailed(format!("Image HTTP error: {e}")))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let err_text = resp.text().await.unwrap_or_default();
        return Err(ClientError::InitializationFailed(format!(
            "OpenAI Image API ({status}): {err_text}"
        )));
    }

    let parsed: OpenAiImageResponse = resp.json().await.map_err(|e| {
        ClientError::InitializationFailed(format!("Failed to parse image JSON: {e}"))
    })?;

    let b64 = parsed
        .data
        .into_iter()
        .next()
        .and_then(|d| d.b64_json)
        .ok_or_else(|| {
            ClientError::InitializationFailed("No b64_json returned from image API".into())
        })?;

    let raw_bytes = BASE64
        .decode(b64)
        .map_err(|e| ClientError::InitializationFailed(format!("Base64 decode failed: {e}")))?;

    // Downscale to crisp target_size x target_size sprite using Nearest-Neighbor
    let img = image::load_from_memory(&raw_bytes)
        .map_err(|e| ClientError::InitializationFailed(format!("Image decode failed: {e}")))?;

    let resized = img.resize_exact(target_size, target_size, FilterType::Nearest);

    let mut out_bytes = Vec::new();
    resized
        .write_to(&mut Cursor::new(&mut out_bytes), image::ImageFormat::Png)
        .map_err(|e| ClientError::InitializationFailed(format!("PNG encode failed: {e}")))?;

    Ok(out_bytes)
}
