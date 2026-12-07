use crate::mods::util::get_windows_host_ip;
use rig::providers::ollama::OllamaConfig;
use std::env;
use std::time::Duration;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProviderModels {
    pub text: Vec<String>,
    pub images: Vec<String>,
}

/// Outer key = provider name ("ollama", "openai", "anthropic", "gemini")
pub type AvailableModelsMap = BTreeMap<String, ProviderModels>;

/// A unified wrapper enum around the specific Rig provider clients.
pub enum ProviderClient {
    Ollama(rig::providers::ollama::Ollama),
    OpenAi(rig::providers::openai::OpenAI),
    Anthropic(rig::providers::anthropic::Anthropic),
}

#[derive(Debug)]
pub enum ClientError {
    NoAvailableProviders,
    InitializationFailed(String),
}

impl std::fmt::Display for ClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAvailableProviders => write!(f, "No functioning LLM provider was found locally or in the environment variables."),
            Self::InitializationFailed(msg) => write!(f, "Failed to initialize provider: {msg}"),
        }
    }
}

impl std::error::Error for ClientError {}

/// Scans for and falls back through available providers:
/// 1. Ollama (Checks if reachable over localhost or default network gateway)
/// 2. OpenAI (Checks for OPENAI_API_KEY)
/// 3. Anthropic (Checks for ANTHROPIC_API_KEY)
pub async fn get_first_working_client() -> Result<ProviderClient, ClientError> {
    // ---- 1. Try Ollama ----
    // Try localhost first, then fall back to the Windows Host IP via WSL network bridges
    let mut candidates = vec!["http://localhost:11434".to_string()];
    if let Some(host_ip) = get_windows_host_ip() {
        candidates.push(format!("http://{}:11434", host_ip));
    }

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;

    for base_url in candidates {
        // Test connectivity by issuing a lightweight health check to Ollama
        let reachable = http
            .get(&base_url)
            .send()
            .await
            .is_ok_and(|resp| resp.status().is_success());

        if reachable {
            let ollama_client = OllamaConfig::new().with_base_url(&base_url).client();
            return Ok(ProviderClient::Ollama(ollama_client));
        }
    }

    // ---- 2. Try OpenAI ----
    if env::var("OPENAI_API_KEY").is_ok() {
        let openai_client = rig::providers::openai::OpenAI::from_env()
            .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
        return Ok(ProviderClient::OpenAi(openai_client));
    }

    // ---- 3. Try Anthropic ----
    if env::var("ANTHROPIC_API_KEY").is_ok() {
        let anthropic_client = rig::providers::anthropic::Anthropic::from_env()
            .map_err(|e| ClientError::InitializationFailed(e.to_string()))?;
        return Ok(ProviderClient::Anthropic(anthropic_client));
    }

    // No operational model frameworks discovered
    Err(ClientError::NoAvailableProviders)
}

pub async fn get_available_models() -> AvailableModelsMap {
    let mut result = AvailableModelsMap::new();
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .build()
        .unwrap_or_default();

    // 1. Ollama (Localhost + WSL gateway)
    let mut ollama_urls = vec!["http://localhost:11434".to_string()];
    if let Some(host_ip) = get_windows_host_ip() {
        ollama_urls.push(format!("http://{}:11434", host_ip));
    }
    for base_url in ollama_urls {
        let tags_url = format!("{base_url}/api/tags");
        if let Ok(resp) = http.get(&tags_url).send().await {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    let mut models: Vec<String> = json["models"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|m| m["name"].as_str().map(String::from))
                        .collect();
                    models.sort();
                    if !models.is_empty() {
                        result.insert(
                            "ollama".to_string(),
                            ProviderModels {
                                text: models,
                                images: Vec::new(),
                            },
                        );
                    }
                }
                break;
            }
        }
    }

        // 2. OpenAI (OPENAI_API_KEY)
    if let Ok(api_key) = env::var("OPENAI_API_KEY") {
        let mut text = Vec::new();
        let mut images = Vec::new();

        if let Ok(resp) = http
            .get("https://api.openai.com/v1/images/generations")
            .bearer_auth(&api_key)
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    if let Some(arr) = json["data"].as_array() {
                        for item in arr {
                            let Some(id) = item["id"].as_str() else { continue };
                            if id.starts_with("gpt-image") || id.starts_with("dall-e") {
                                images.push(id.to_string());
                            } else if (id.starts_with("gpt-")
                                || id.starts_with("o1")
                                || id.starts_with("o3")
                                || id.starts_with("o4"))
                                && !id.contains("realtime")
                                && !id.contains("audio")
                                && !id.contains("transcribe")
                                && !id.contains("tts")
                                && !id.contains("search")
                            {
                                text.push(id.to_string());
                            }
                        }
                    }
                }
            }
        }

        // Fallback if /v1/models was unreachable or timed out while key is set
        if text.is_empty() {
            text = vec!["gpt-4o".into(), "gpt-4.1".into()];
        }
        if images.is_empty() {
            images = vec!["gpt-image-2.6-flare".into(), "gpt-image-2.6-sunburst".into()];
        }
        text.sort();
        images.sort();
        result.insert("openai".to_string(), ProviderModels { text, images });
    }

    // 3. Anthropic (ANTHROPIC_API_KEY)
    if let Ok(api_key) = env::var("ANTHROPIC_API_KEY") {
        let mut text = Vec::new();
        if let Ok(resp) = http
            .get("https://anthropic.com")
            .header("x-api-key", &api_key)
            .header("anthropic-version", "2023-06-01")
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    text = json["data"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|m| m["id"].as_str().map(String::from))
                        .collect();
                }
            }
        }
        if text.is_empty() {
            text = vec!["claude-sonnet-5-5".into()];
        }
        text.sort();
        result.insert(
            "anthropic".to_string(),
            ProviderModels {
                text,
                images: Vec::new(),
            },
        );
    }

    /*
    // 2. OpenAI (OPENAI_API_KEY)
    if let Ok(api_key) = env::var("OPENAI_API_KEY") {
        if let Ok(resp) = http
            .get("https://api.openai.com/v1/images/generations")
            .bearer_auth(&api_key)
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    let mut text = Vec::new();
                    let mut images = Vec::new();

                    if let Some(arr) = json["data"].as_array() {
                        for item in arr {
                            let Some(id) = item["id"].as_str() else { continue };
                            if id.starts_with("gpt-image") || id.starts_with("dall-e") {
                                images.push(id.to_string());
                            } else if (id.starts_with("gpt-")
                                || id.starts_with("o1")
                                || id.starts_with("o3")
                                || id.starts_with("o4"))
                                && !id.contains("realtime")
                                && !id.contains("audio")
                                && !id.contains("transcribe")
                                && !id.contains("tts")
                                && !id.contains("search")
                            {
                                text.push(id.to_string());
                            }
                        }
                    }
                    text.sort();
                    images.sort();
                    result.insert("openai".to_string(), ProviderModels { text, images });
                }
            }
        }
    }

    // 3. Anthropic (ANTHROPIC_API_KEY)
    if let Ok(api_key) = env::var("ANTHROPIC_API_KEY") {
        if let Ok(resp) = http
            .get("https://anthropic.com")
            .header("x-api-key", &api_key)
            .header("anthropic-version", "2023-06-01")
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    let mut text: Vec<String> = json["data"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|m| m["id"].as_str().map(String::from))
                        .collect();
                    text.sort();
                    result.insert(
                        "anthropic".to_string(),
                        ProviderModels {
                            text,
                            images: Vec::new(),
                        },
                    );
                }
            }
        }
    }
    */

    // 4. Google Gemini (GEMINI_API_KEY)
    if let Ok(api_key) = env::var("GEMINI_API_KEY") {
        let url = format!(
            "https://googleapis.com{api_key}"
        );
        if let Ok(resp) = http.get(&url).send().await {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    let mut text = Vec::new();
                    let mut images = Vec::new();

                    if let Some(arr) = json["models"].as_array() {
                        for m in arr {
                            let Some(full_name) = m["name"].as_str() else { continue };
                            let id = full_name.strip_prefix("models/").unwrap_or(full_name);
                            let methods = m["supportedGenerationMethods"].as_array();
                            let supports_generate = methods
                                .map(|list| list.iter().any(|v| v.as_str() == Some("generateContent")))
                                .unwrap_or(false);

                            if id.starts_with("imagen-") {
                                images.push(id.to_string());
                            } else if id.starts_with("gemini-") && supports_generate {
                                text.push(id.to_string());
                            }
                        }
                    }
                    text.sort();
                    images.sort();
                    result.insert("gemini".to_string(), ProviderModels { text, images });
                }
            }
        }
    }

    result
}
