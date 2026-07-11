//! Provider auth + api-key loading for an Anthropic-compatible named profile.

use jcode_base::config::{NamedProviderAuth, NamedProviderConfig};
use jcode_base::provider_catalog::load_api_key_from_env_or_config;
use reqwest::header::HeaderName;

/// Load a named-profile api key: prefer the profile's `env_file`, else the raw env var.
pub fn load_named_profile_api_key(
    env_key: &str,
    profile: &NamedProviderConfig,
) -> Option<String> {
    if let Some(env_file) = profile
        .env_file
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return load_api_key_from_env_or_config(env_key, env_file);
    }
    std::env::var(env_key)
        .ok()
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty())
}

/// Resolved auth to apply to every request. Ported (simplified) from
/// `jcode-provider-openrouter-runtime`.
#[derive(Debug, Clone)]
pub enum ProviderAuth {
    AuthorizationBearer { token: String },
    HeaderValue { header_name: HeaderName, value: String },
    None,
}

impl ProviderAuth {
    pub fn from_profile(profile: &NamedProviderConfig) -> Result<Self, anyhow::Error> {
        let key_env = profile
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty());
        let key_label = key_env.unwrap_or("inline api_key");
        let key = key_env
            .and_then(|name| load_named_profile_api_key(name, profile))
            .or_else(|| profile.api_key.clone());
        Ok(match profile.auth {
            NamedProviderAuth::None => ProviderAuth::None,
            NamedProviderAuth::Bearer => ProviderAuth::AuthorizationBearer {
                token: key.ok_or_else(|| {
                    anyhow::anyhow!("{} not found in environment", key_label)
                })?,
            },
            NamedProviderAuth::Header => ProviderAuth::HeaderValue {
                header_name: HeaderName::from_bytes(
                    profile.auth_header.as_deref().unwrap_or("x-api-key").as_bytes(),
                )?,
                value: key.ok_or_else(|| {
                    anyhow::anyhow!("{} not found in environment", key_label)
                })?,
            },
        })
    }

    pub fn apply(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self {
            Self::AuthorizationBearer { token } => req.bearer_auth(token),
            Self::HeaderValue { header_name, value } => req.header(header_name, value),
            Self::None => req,
        }
    }
}
