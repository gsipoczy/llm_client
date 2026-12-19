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

#[derive(Deserialize, Default, Clone, Copy)]
struct OpenAiImageUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    total_tokens: u64,
}

#[derive(Deserialize)]
struct OpenAiImageResponse {
    data: Vec<OpenAiImageData>,
    #[serde(default)]
    usage: Option<OpenAiImageUsage>,
}

#[derive(Deserialize)]
struct OpenAiImageData {
    b64_json: Option<String>,
}

pub struct GeneratedIllustration {
    pub bytes: Vec<u8>,
    pub tokens: u64,
    pub usd: f64,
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

    let openai_img_url = ["https://", "api.openai.com", "/v1/images/generations"].concat();
    let resp = http
        .post(&openai_img_url)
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

    let img = image::load_from_memory(&raw_bytes)
        .map_err(|e| ClientError::InitializationFailed(format!("Image decode failed: {e}")))?;

    let resized = img.resize_exact(target_size, target_size, FilterType::Nearest);

    let mut out_bytes = Vec::new();
    resized
        .write_to(&mut Cursor::new(&mut out_bytes), image::ImageFormat::Png)
        .map_err(|e| ClientError::InitializationFailed(format!("PNG encode failed: {e}")))?;

    Ok(out_bytes)
}

/// Creates a Rig `AgentBuilder` for the exact `(provider, model)` pair selected by the user.
pub async fn build_text_agent(provider: &str, model: &str) -> Result<AgentBuilder, ClientError> {
    match provider.to_lowercase().as_str() {
        "ollama" => {
            let mut candidates = vec!["http://localhost:11434".to_string()];
            if let Some(host_ip) = get_windows_host_ip() {
                candidates.push(format!("http://{}:11434", host_ip));
            }
            let http = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(2))
                .build()
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;

            for base_url in candidates {
                if http.get(&base_url).send().await.is_ok_and(|r| r.status().is_success()) {
                    let client = rig::providers::ollama::OllamaConfig::new()
                        .with_base_url(&base_url)
                        .client();
                    return Ok(AgentBuilder::new(client.completion(model)));
                }
            }
            Err(ClientError::InitializationFailed("Ollama not reachable".into()))
        }
        "openai" => {
            let client = rig::providers::openai::OpenAI::from_env()
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
            Ok(AgentBuilder::new(client.completion(model)))
        }
        "anthropic" => {
            let client = rig::providers::anthropic::Anthropic::from_env()
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
            Ok(AgentBuilder::new(client.completion(model)))
        }
        "gemini" => {
            let client = rig::providers::gemini::Gemini::from_env()
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
            Ok(AgentBuilder::new(client.completion(model)))
        }
        other => Err(ClientError::InitializationFailed(format!(
            "Unsupported text provider: {other}"
        ))),
    }
}

/// Generates a pixel-art PNG sprite for the given `(provider, model)` pair (supports "openai" and "gemini").
pub async fn generate_image_for_model(
    provider: &str,
    model: &str,
    prompt: &str,
    target_size: u32,
) -> Result<Vec<u8>, ClientError> {
    let raw_bytes = match provider.to_lowercase().as_str() {
        "openai" => {
            let api_key = env::var("OPENAI_API_KEY").map_err(|_| {
                ClientError::InitializationFailed("OPENAI_API_KEY not set".into())
            })?;
            let http = reqwest::Client::new();
            let mut body = serde_json::json!({
                "model": model,
                "prompt": prompt,
                "n": 1,
                "size": "1024x1024"
            });
            if model.starts_with("dall-e") {
                body["response_format"] = serde_json::json!("b64_json");
            } else {
                body["output_format"] = serde_json::json!("png");
            }

            let openai_img_url = ["https://", "api.openai.com", "/v1/images/generations"].concat();
            let resp = http
                .post(&openai_img_url)
                .bearer_auth(api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err = resp.text().await.unwrap_or_default();
                return Err(ClientError::InitializationFailed(format!(
                    "OpenAI Image API ({status}): {err}"
                )));
            }

            let parsed: OpenAiImageResponse = resp
                .json()
                .await
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
            let b64 = parsed
                .data
                .into_iter()
                .next()
                .and_then(|d| d.b64_json)
                .ok_or_else(|| ClientError::InitializationFailed("Missing b64_json".into()))?;
            BASE64
                .decode(b64)
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?
        }
        "gemini" => {
            let api_key = env::var("GEMINI_API_KEY").map_err(|_| {
                ClientError::InitializationFailed("GEMINI_API_KEY not set".into())
            })?;
            let url = format!(
                "{}generativelanguage.googleapis.com/v1beta/models/{model}:predict?key={api_key}",
                "https://"
            );
            let body = serde_json::json!({
                "instances": [{ "prompt": prompt }],
                "parameters": { "sampleCount": 1, "aspectRatio": "1:1" }
            });
            let resp = reqwest::Client::new()
                .post(&url)
                .json(&body)
                .send()
                .await
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err = resp.text().await.unwrap_or_default();
                return Err(ClientError::InitializationFailed(format!(
                    "Gemini Imagen API ({status}): {err}"
                )));
            }

            let json: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
            let b64 = json["predictions"][0]["bytesBase64Encoded"]
                .as_str()
                .ok_or_else(|| ClientError::InitializationFailed("Missing Imagen bytes".into()))?;
            BASE64
                .decode(b64)
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?
        }
        other => {
            return Err(ClientError::InitializationFailed(format!(
                "Unsupported image provider: {other}"
            )))
        }
    };

    let img = image::load_from_memory(&raw_bytes)
        .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
    let resized = img.resize_exact(target_size, target_size, FilterType::Nearest);
    let mut out_bytes = Vec::new();
    resized
        .write_to(&mut Cursor::new(&mut out_bytes), image::ImageFormat::Png)
        .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
    Ok(out_bytes)
}

/// Generates a high-DPI book illustration PNG (smooth Lanczos3 downscale, e.g. 256x256)
/// for crisp PDF and grayscale paper printing.
pub async fn generate_book_illustration(
    provider: &str,
    model: &str,
    prompt: &str,
    target_size: u32,
    quality: &str,
) -> Result<GeneratedIllustration, ClientError> {
    let (raw_bytes, tokens, usd) = match provider.to_lowercase().as_str() {
        "openai" => {
            let api_key = env::var("OPENAI_API_KEY").map_err(|_| {
                ClientError::InitializationFailed("OPENAI_API_KEY not set".into())
            })?;
            let http = reqwest::Client::new();
            let mut body = serde_json::json!({
                "model": model,
                "prompt": prompt,
                "n": 1,
                "size": "1024x1024"
            });
            if model.starts_with("dall-e") {
                body["response_format"] = serde_json::json!("b64_json");
            } else {
                body["output_format"] = serde_json::json!("png");
                body["quality"] = serde_json::json!(quality);
            }

            let openai_img_url = ["https://", "api.openai.com", "/v1/images/generations"].concat();
            let resp = http
                .post(&openai_img_url)
                .bearer_auth(api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err = resp.text().await.unwrap_or_default();
                return Err(ClientError::InitializationFailed(format!(
                    "OpenAI Image API ({status}): {err}"
                )));
            }

            let parsed: OpenAiImageResponse = resp
                .json()
                .await
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
            let (tokens, usd) = openai_image_price(&parsed);
            let b64 = parsed
                .data
                .into_iter()
                .next()
                .and_then(|d| d.b64_json)
                .ok_or_else(|| ClientError::InitializationFailed("Missing b64_json".into()))?;
            let decoded = BASE64
                .decode(b64)
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
            (decoded, tokens, usd)
            
        }
        /*
        "gemini" => {
            let api_key = env::var("GEMINI_API_KEY").map_err(|_| {
                ClientError::InitializationFailed("GEMINI_API_KEY not set".into())
            })?;
            let url = format!(
                "{}generativelanguage.googleapis.com/v1beta/models/{model}:predict?key={api_key}",
                "https://"
            );
            let body = serde_json::json!({
                "instances": [{ "prompt": prompt }],
                "parameters": { "sampleCount": 1, "aspectRatio": "1:1" }
            });
            let resp = reqwest::Client::new()
                .post(&url)
                .json(&body)
                .send()
                .await
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err = resp.text().await.unwrap_or_default();
                return Err(ClientError::InitializationFailed(format!(
                    "Gemini Imagen API ({status}): {err}"
                )));
            }

            let json: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
            let b64 = json["predictions"][0]["bytesBase64Encoded"]
                .as_str()
                .ok_or_else(|| ClientError::InitializationFailed("Missing Imagen bytes".into()))?;
            BASE64
                .decode(b64)
                .map_err(|e| ClientError::InitializationFailed(e.to_string()))?
        } */
        other => {
            return Err(ClientError::InitializationFailed(format!(
                "Unsupported image provider: {other}"
            )))
        }
    };

    let img = image::load_from_memory(&raw_bytes)
        .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
    let resized = img.resize_exact(target_size, target_size, FilterType::Lanczos3);
    let mut out_bytes = Vec::new();
    resized
        .write_to(&mut Cursor::new(&mut out_bytes), image::ImageFormat::Png)
        .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
    Ok(GeneratedIllustration {
        bytes: out_bytes,
        tokens,
        usd,
    })
}

fn openai_image_price(response: &OpenAiImageResponse) -> (u64, f64) {
    let usage = response.usage.unwrap_or_default();
    let tot_tok = if usage.total_tokens > 0 {
        usage.total_tokens
    } else {
        usage.input_tokens + usage.output_tokens
    };
    let usd = if tot_tok > 0 {
        (usage.input_tokens as f64 * 5.0 + usage.output_tokens as f64 * 30.0) / 1_000_000.0
    } else {
        0.025
    };
    (tot_tok, usd)
}

