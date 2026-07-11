//! Anthropic Messages-compatible provider runtime.
//!
//! Speaks the Anthropic Messages API to a configurable `base_url` with Bearer
//! api-key auth. Reuses [`jcode_provider_anthropic`] for request formatting and
//! the local `sse` module for response parsing. There is no OAuth coupling and
//! no `api.anthropic.com` / global-key assumption: every request goes to the
//! profile's normalized `base_url` with the profile's resolved auth.

mod auth;
pub mod sse;

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use futures::StreamExt;
use jcode_base::config::NamedProviderConfig;
use jcode_base::provider_catalog::normalize_api_base;
use jcode_message_types::{ConnectionPhase, Message, StreamEvent, ToolDefinition};
use jcode_provider_anthropic::{
    build_system_param_split, format_messages, format_messages_with_identity, format_tools,
    ApiRequest,
};
use jcode_provider_core::{
    anthropic_strip_1m_suffix as strip_1m_suffix, context_limit_for_model_with_provider,
    DEFAULT_CONTEXT_LIMIT, EventStream, Provider,
};
use reqwest::Client;
use tokio::sync::{mpsc, RwLock};
use tokio_stream::wrappers::ReceiverStream;

use auth::ProviderAuth;

const API_VERSION: &str = "2023-06-01";
const MAX_TOKENS: u32 = 8192;

pub struct AnthropicCompatibleProvider {
    client: Client,
    model: Arc<RwLock<String>>,
    api_base: String,
    auth: ProviderAuth,
    static_models: Vec<String>,
    static_context_limits: HashMap<String, usize>,
    profile_name: String,
    profile: NamedProviderConfig,
}

impl AnthropicCompatibleProvider {
    /// Construct from a named-provider config (mirrors
    /// `OpenRouterProvider::new_named_openai_compatible`).
    pub fn new_anthropic_compatible(
        profile_name: &str,
        profile: &NamedProviderConfig,
    ) -> Result<Self> {
        let api_base = normalize_api_base(&profile.base_url).ok_or_else(|| {
            anyhow::anyhow!("Provider profile '{}' has invalid base_url", profile_name)
        })?;
        let auth = ProviderAuth::from_profile(profile)?;
        let model = profile
            .default_model
            .clone()
            .unwrap_or_else(|| "claude-sonnet-4-6".to_string());
        let static_models = profile
            .models
            .iter()
            .map(|m| m.id.trim())
            .filter(|id| !id.is_empty())
            .map(ToString::to_string)
            .collect::<Vec<_>>();
        let static_context_limits = profile
            .models
            .iter()
            .filter_map(|m| {
                let id = m.id.trim();
                if id.is_empty() {
                    return None;
                }
                m.context_window.map(|limit| (id.to_ascii_lowercase(), limit))
            })
            .collect::<HashMap<_, _>>();
        Ok(Self {
            client: jcode_provider_core::shared_http_client(),
            model: Arc::new(RwLock::new(model)),
            api_base,
            auth,
            static_models,
            static_context_limits,
            profile_name: profile_name.to_string(),
            profile: profile.clone(),
        })
    }

    fn profile_name_or_default(&self) -> String {
        if self.profile_name.is_empty() {
            "Anthropic-compatible".to_string()
        } else {
            self.profile_name.clone()
        }
    }
}

#[async_trait]
impl Provider for AnthropicCompatibleProvider {
    async fn complete(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        let model = self.model.read().await.clone();
        let wire_model = strip_1m_suffix(&model).to_string();

        // is_oauth = false everywhere: this is an api-key/Bearer provider, not OAuth.
        let api_messages = format_messages_with_identity(
            format_messages(messages, false),
            false,
            false, // cache_ttl_1h
        );
        let api_tools = if tools.is_empty() {
            None
        } else {
            Some(format_tools(tools, false, false))
        };
        let system_param = build_system_param_split(system, "", false, false);
        let request = ApiRequest {
            model: wire_model,
            max_tokens: MAX_TOKENS,
            system: system_param,
            messages: api_messages,
            tools: api_tools,
            metadata: None,
            thinking: None,
            output_config: None,
            temperature: None,
            service_tier: None,
            stream: true,
        };

        let (tx, rx) = mpsc::channel::<Result<StreamEvent>>(100);
        let client = self.client.clone();
        let api_base = self.api_base.clone();
        let auth = self.auth.clone();

        tokio::spawn(async move {
            let _ = tx
                .send(Ok(StreamEvent::ConnectionType {
                    connection: "https/sse".to_string(),
                }))
                .await;
            let _ = tx
                .send(Ok(StreamEvent::ConnectionPhase {
                    phase: ConnectionPhase::Connecting,
                }))
                .await;
            // Clone `tx` for run_stream so this spawn can still forward an error
            // to the consumer on the failure path. The channel is typed
            // Result<StreamEvent> precisely so errors flow rather than being
            // silently swallowed as a bare stream end.
            if let Err(err) = run_stream(client, api_base, auth, request, tx.clone()).await {
                jcode_base::logging::error(&format!(
                    "anthropic-compatible stream ended with error: {err:#}"
                ));
                let _ = tx.send(Err(err)).await;
            }
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
    }

    fn name(&self) -> &str {
        "anthropic-compatible"
    }

    fn display_name(&self) -> String {
        self.profile_name_or_default()
    }

    // Returns "" on lock contention (best-effort sync snapshot; consumers tolerate empty).
    fn model(&self) -> String {
        // Mirror OpenRouterProvider: the trait method is sync, so take a
        // non-blocking snapshot of the async RwLock rather than deadlocking the
        // runtime with a blocking read.
        self.model
            .try_read()
            .map(|m| m.clone())
            .unwrap_or_default()
    }

    fn set_model(&self, model: &str) -> Result<()> {
        // Don't over-restrict: anthropic-compatible endpoints may accept models
        // not listed statically. try_write so the sync trait method can't
        // deadlock the runtime.
        if let Ok(mut current) = self.model.try_write() {
            *current = model.to_string();
        }
        Ok(())
    }

    fn available_models(&self) -> Vec<&'static str> {
        // Static models are owned Strings; return empty here and rely on
        // available_models_display for the dynamic list.
        vec![]
    }

    fn available_models_display(&self) -> Vec<String> {
        self.static_models.clone()
    }

    fn context_window(&self) -> usize {
        // Prefer an explicit per-model limit declared on the profile, then fall
        // back to the shared model-limit catalog, then the global default.
        //
        // `static_context_limits` is keyed by the config model id (lowercased,
        // WITHOUT the `[1m]` suffix, e.g. "glm-5.2"), but the live model name
        // may carry the suffix (e.g. "glm-5.2[1m]"). Strip it before the lookup
        // so the 1M variant still resolves to its declared limit. Stripping a
        // non-present suffix is a no-op, so the regular case is unaffected.
        let current = strip_1m_suffix(&self.model()).to_ascii_lowercase();
        if let Some(limit) = self.static_context_limits.get(&current) {
            return *limit;
        }
        context_limit_for_model_with_provider(&current, Some(self.name()))
            .unwrap_or(DEFAULT_CONTEXT_LIMIT)
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(
            Self::new_anthropic_compatible(&self.profile_name, &self.profile)
                .expect("anthropic-compatible provider fork must reconstruct"),
        )
    }
}

async fn run_stream(
    client: Client,
    api_base: String,
    auth: ProviderAuth,
    request: ApiRequest,
    tx: mpsc::Sender<Result<StreamEvent>>,
) -> Result<()> {
    let url = format!("{api_base}/v1/messages");
    let req = auth.apply(
        client
            .post(&url)
            .header("anthropic-version", API_VERSION)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream"),
    );
    let response = req.json(&request).send().await.context("send request")?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        anyhow::bail!("Anthropic-compatible endpoint returned {status}: {body}");
    }

    let _ = tx
        .send(Ok(StreamEvent::ConnectionPhase {
            phase: ConnectionPhase::Streaming,
        }))
        .await;

    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut state = sse::SseStreamState::default();
    let idle = jcode_base::provider::stream_idle_timeout();

    loop {
        let chunk = match tokio::time::timeout(idle, stream.next()).await {
            Ok(Some(c)) => c.context("read chunk")?,
            Ok(None) => break,
            Err(_) => anyhow::bail!("anthropic-compatible stream idle timeout"),
        };
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(event) = sse::parse_sse_event(&mut buffer) {
            for ev in sse::process_sse_event(&event, &mut state) {
                if tx.send(Ok(ev)).await.is_err() {
                    return Ok(());
                }
            }
        }
    }

    if state.input_tokens.is_some() || state.output_tokens.is_some() {
        let _ = tx
            .send(Ok(StreamEvent::TokenUsage {
                input_tokens: state.input_tokens,
                output_tokens: state.output_tokens,
                cache_read_input_tokens: state.cache_read_input_tokens,
                cache_creation_input_tokens: state.cache_creation_input_tokens,
            }))
            .await;
    }
    Ok(())
}
