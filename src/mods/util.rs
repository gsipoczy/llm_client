use std::process::Command;
use crate::mods::client::ProviderClient;
use crate::mods::constants::{OLLAMA_MODEL, OPENAI_MODEL, ANTHROPIC_MODEL};
use rig_agent::AgentBuilder;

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