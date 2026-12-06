use crate::mods::util::get_windows_host_ip;
use rig::providers::ollama::OllamaConfig;
use std::env;
use std::time::Duration;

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
