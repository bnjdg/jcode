# Anthropic-Compatible Provider Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a general `anthropic-compatible` custom-provider type so any Anthropic Messages-protocol endpoint (Z.AI's `api.z.ai/api/anthropic` first) can be configured as a jcode provider, coexisting with the existing openai-compatible `zai` entry.

**Architecture:** A new crate `jcode-provider-anthropic-compatible-runtime` implements the `Provider` trait. It reuses `jcode-provider-anthropic` for request body formatting and **ports** the Anthropic SSE parser (which is private inside the real-Claude `jcode-provider-anthropic-runtime` and not importable). Dispatch is a parallel factory mirroring the OpenRouter named-profile path. The real-Claude `jcode-provider-anthropic-runtime` crate is **not modified**.

**Tech Stack:** Rust, edition 2024 (cargo 1.97 / rustc 1.97); tokio, reqwest (rustls), async-trait, serde. jcode workspace crates: `jcode-provider-core`, `jcode-provider-anthropic`, `jcode-message-types`, `jcode-base`.

**Spec:** `docs/proposals/2026-07-12-anthropic-compatible-provider.md`

## Global Constraints

- **Edition 2024.** New crate's `Cargo.toml` sets `edition = "2024"`.
- **`jcode-base` default-features = false.** All runtime crates set `jcode-base = { path = "../jcode-base", default-features = false }` so they don't re-enable embeddings/bedrock via feature unification and break `--no-default-features` release targets.
- **`is_oauth = false` everywhere** in calls to `jcode-provider-anthropic` formatting helpers. This is an api-key/Bearer provider, not OAuth.
- **No `/models` catalog fetch.** Anthropic-compatible endpoints may not expose one. Surface only the `[[providers.<name>.models]]` entries from config (static).
- **Model names pass through unchanged.** Normalize user `[1m]` suffix with `jcode_provider_core::anthropic_strip_1m_suffix` before sending on the wire.
- **Do not modify `jcode-provider-anthropic-runtime`.** Task 6 includes a regression guard.
- **Commits are gated on user approval** during execution — batch and confirm before running `git commit` (project workflow).
- **URL:** requests POST to `{api_base}/v1/messages` where `api_base` is the normalized `base_url` (e.g. `https://api.z.ai/api/anthropic`).
- **Headers:** `Authorization: Bearer {token}` (from config `auth = "bearer"`), plus `anthropic-version: 2023-06-01`, `content-type: application/json`, `accept: text/event-stream`. No OAuth beta headers.

## File Structure

**Create:**
- `crates/jcode-provider-anthropic-compatible-runtime/Cargo.toml` — crate manifest (mirrors `jcode-provider-anthropic-runtime/Cargo.toml`).
- `crates/jcode-provider-anthropic-compatible-runtime/src/lib.rs` — `AnthropicCompatibleProvider` struct, constructor, `Provider` impl, request builder, stream driver.
- `crates/jcode-provider-anthropic-compatible-runtime/src/sse.rs` — ported Anthropic SSE parser (event splitter + `process_sse_event` + event structs).
- `crates/jcode-provider-anthropic-compatible-runtime/src/auth.rs` — ported `ProviderAuth` enum + `load_named_profile_api_key`.
- `crates/jcode-provider-anthropic-compatible-runtime/tests/sse.rs` — canned-SSE unit tests (integration test target).
- `crates/jcode-provider-anthropic-compatible-runtime/tests/loopback.rs` — HTTP loopback test driving `complete()`.

**Modify:**
- `crates/jcode-config-types/src/lib.rs` — add `NamedProviderType::AnthropicCompatible` variant + serde alias.
- `Cargo.toml` (root) — add crate to `[workspace] members` and to root `[dependencies]`.
- `crates/jcode-base/src/provider/external.rs` — add `AnthropicCompatibleRuntimeSpec`, `register_anthropic_compatible_factory`, `instantiate_anthropic_compatible_runtime`.
- `crates/jcode-base/src/provider/startup.rs` — branch `NamedProfile` construction on `provider_type`.
- `crates/jcode-base/src/provider/mod.rs` — same branch at the other `NamedProfile` construction sites (~3 sites).
- `src/cli/startup.rs` — register the new factory in `register_external_provider_runtimes`.
- `crates/jcode-base/src/provider/activation.rs` — add `RuntimeProviderId::AnthropicCompatible` **only if** `cargo check` reports a non-exhaustive match.

---

### Task 1: Add the `anthropic-compatible` provider-type variant

**Files:**
- Modify: `crates/jcode-config-types/src/lib.rs:339-346`
- Test: `crates/jcode-config-types/src/lib.rs` (append a `#[test]`)

**Interfaces:**
- Produces: `jcode_base::config::NamedProviderType::AnthropicCompatible` (serde aliases `anthropic-compatible`, `anthropic_compatible`).

- [ ] **Step 1: Write the failing test**

Append to `crates/jcode-config-types/src/lib.rs` (inside the test module, or add `#[cfg(test)]`):

```rust
#[test]
fn anthropic_compatible_type_parses() {
    let toml = r#"
        type = "anthropic-compatible"
        base_url = "https://api.z.ai/api/anthropic"
        api_key_env = "Z_AI_API_KEY"
    "#;
    let cfg: NamedProviderConfig = toml::from_str(toml).expect("parse");
    assert_eq!(cfg.provider_type, NamedProviderType::AnthropicCompatible);
    assert_eq!(cfg.base_url, "https://api.z.ai/api/anthropic");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p jcode-config-types anthropic_compatible_type_parses`
Expected: FAIL — `unknown variant "anthropic-compatible"` (serde error).

- [ ] **Step 3: Add the variant**

In `crates/jcode-config-types/src/lib.rs`, replace the `NamedProviderType` enum (lines 339-346):

```rust
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum NamedProviderType {
    #[serde(alias = "openai-compatible", alias = "openai_compatible")]
    #[default]
    OpenAiCompatible,
    OpenRouter,
    #[serde(alias = "anthropic-compatible", alias = "anthropic_compatible")]
    AnthropicCompatible,
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p jcode-config-types anthropic_compatible_type_parses`
Expected: PASS.

- [ ] **Step 5: Build the dependent crates to confirm no exhaustive-match break yet**

Run: `cargo check -p jcode-base`
Expected: PASS (the new variant is not matched anywhere yet, and no exhaustiveness error because `NamedProviderType` matches in the codebase use a default arm or are not exhaustive over it).

- [ ] **Step 6: Commit (gated on user approval)**

```bash
git add crates/jcode-config-types/src/lib.rs
git commit -m "feat(config): add anthropic-compatible NamedProviderType variant"
```

---

### Task 2: Scaffold the new crate

**Files:**
- Create: `crates/jcode-provider-anthropic-compatible-runtime/Cargo.toml`
- Create: `crates/jcode-provider-anthropic-compatible-runtime/src/lib.rs`
- Modify: root `Cargo.toml` (workspace members + dependencies)

**Interfaces:**
- Produces: crate `jcode-provider-anthropic-compatible-runtime`, lib name `jcode_provider_anthropic_compatible_runtime`.

- [ ] **Step 1: Create the crate manifest**

Create `crates/jcode-provider-anthropic-compatible-runtime/Cargo.toml`:

```toml
[package]
name = "jcode-provider-anthropic-compatible-runtime"
version = "0.1.0"
edition = "2024"
description = "Anthropic Messages-compatible provider runtime (configurable base_url, Bearer api-key, SSE streaming) for jcode, kept downstream of jcode-base so provider edits do not rebuild the app spine"

[lib]
name = "jcode_provider_anthropic_compatible_runtime"
path = "src/lib.rs"

[dependencies]
anyhow = "1"
async-trait = "0.1"
futures = "0.3"
jcode-base = { path = "../jcode-base", default-features = false }
jcode-message-types = { path = "../jcode-message-types" }
jcode-provider-anthropic = { path = "../jcode-provider-anthropic" }
jcode-provider-core = { path = "../jcode-provider-core" }
reqwest = { version = "0.12", default-features = false, features = ["json", "stream", "charset", "http2", "system-proxy", "rustls-tls", "rustls-tls-native-roots"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tokio = { version = "1", features = ["sync", "time", "rt"] }
tokio-stream = "0.1"

[dev-dependencies]
jcode-base = { path = "../jcode-base", features = ["test-support"] }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

- [ ] **Step 2: Create a minimal stub `lib.rs`**

Create `crates/jcode-provider-anthropic-compatible-runtime/src/lib.rs`:

```rust
//! Anthropic Messages-compatible provider runtime.
//!
//! Speaks the Anthropic Messages API to a configurable `base_url` with Bearer
//! api-key auth. Reuses [`jcode_provider_anthropic`] for request formatting and
//! ports the Anthropic SSE parser locally (the one in `jcode-provider-anthropic-runtime`
//! is private and interleaved with OAuth concerns).

mod auth;
mod sse;

pub struct AnthropicCompatibleProvider; // populated in Task 4
```

Create placeholder module files so the crate compiles. `crates/jcode-provider-anthropic-compatible-runtime/src/auth.rs`:

```rust
//! Provider auth + api-key loading. Populated in Task 4.
```

`crates/jcode-provider-anthropic-compatible-runtime/src/sse.rs`:

```rust
//! Anthropic SSE parser (ported, OAuth bits stripped). Populated in Task 3.
```

- [ ] **Step 3: Register the crate in the workspace**

In root `Cargo.toml`, add to the `[workspace] members = [...]` array (alongside the other `jcode-provider-*-runtime` entries):

```toml
    "crates/jcode-provider-anthropic-compatible-runtime",
```

In root `Cargo.toml` `[dependencies]`, add (alongside `jcode-provider-anthropic-runtime`):

```toml
jcode-provider-anthropic-compatible-runtime = { path = "crates/jcode-provider-anthropic-compatible-runtime" }
```

- [ ] **Step 4: Build the new crate**

Run: `cargo build -p jcode-provider-anthropic-compatible-runtime`
Expected: PASS (crate compiles with stubs).

- [ ] **Step 5: Commit (gated on user approval)**

```bash
git add Cargo.toml crates/jcode-provider-anthropic-compatible-runtime
git commit -m "feat(provider): scaffold jcode-provider-anthropic-compatible-runtime crate"
```

---

### Task 3: Port the Anthropic SSE parser

Port the SSE splitter + event processor + response structs from `jcode-provider-anthropic-runtime/src/lib.rs` (lines 2056-2390, per the reference report), stripping the `is_oauth` parameter, the `message_start` model-substitution warning, and `map_tool_name_from_oauth`. This module is self-contained and unit-testable in isolation.

**Files:**
- Modify (fill in): `crates/jcode-provider-anthropic-compatible-runtime/src/sse.rs`
- Test: `crates/jcode-provider-anthropic-compatible-runtime/tests/sse.rs`

**Interfaces:**
- Produces (all `pub(super)` or `pub(crate)` within the crate):
  - `pub fn parse_sse_event(buffer: &mut String) -> Option<SseEvent>`
  - `pub fn process_sse_event(event: &SseEvent, state: &mut SseStreamState) -> Vec<StreamEvent>`
  - `pub struct SseEvent { pub event_type: String, pub data: String }`
  - `pub struct SseStreamState { ... }` + `impl Default`
- Consumes: `jcode_message_types::{StreamEvent, ConnectionPhase}`, `jcode_base::util::sse_data_line`, `jcode_base::logging`.

- [ ] **Step 1: Write the failing test**

Create `crates/jcode-provider-anthropic-compatible-runtime/tests/sse.rs`:

```rust
use jcode_provider_anthropic_compatible_runtime::sse::{
    parse_sse_event, process_sse_event, SseStreamState,
};

#[test]
fn parses_text_delta_message() {
    // A minimal message_start + one text delta + content_block_stop + message_delta(stop) + message_stop.
    let raw = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"glm-5.2\",\"usage\":{\"input_tokens\":10}}}\n\n\
event: content_block_start\n\
data: {\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\n\
data: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n\
event: content_block_stop\n\
data: {\"index\":0}\n\n\
event: message_delta\n\
data: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";

    let mut buf = raw.to_string();
    let mut state = SseStreamState::default();
    let mut events = Vec::new();
    while let Some(ev) = parse_sse_event(&mut buf) {
        events.extend(process_sse_event(&ev, &mut state));
    }
    assert!(events.iter().any(|e| matches!(
        e,
        jcode_message_types::StreamEvent::TextDelta(t) if t == "Hello"
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        jcode_message_types::StreamEvent::MessageEnd { stop_reason: Some(r) } if r == "end_turn"
    )));
    assert!(state.output_tokens == Some(3));
}

#[test]
fn parses_tool_use_block() {
    let raw = "\
event: content_block_start\n\
data: {\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tool_1\",\"name\":\"read_file\"}}\n\n\
event: content_block_delta\n\
data: {\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"/x\\\"}\"}}\n\n\
event: content_block_stop\n\
data: {\"index\":0}\n\n";
    let mut buf = raw.to_string();
    let mut state = SseStreamState::default();
    let mut events = Vec::new();
    while let Some(ev) = parse_sse_event(&mut buf) {
        events.extend(process_sse_event(&ev, &mut state));
    }
    assert!(events.iter().any(|e| matches!(
        e,
        jcode_message_types::StreamEvent::ToolUseStart { id, name } if id == "tool_1" && name == "read_file"
    )));
    assert!(events.iter().any(|e| matches!(e, jcode_message_types::StreamEvent::ToolUseEnd)));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p jcode-provider-anthropic-compatible-runtime --test sse`
Expected: FAIL — compile error (module items not defined / private).

- [ ] **Step 3: Implement the parser**

Replace `crates/jcode-provider-anthropic-compatible-runtime/src/sse.rs` with:

```rust
//! Anthropic Messages SSE parser. Ported from `jcode-provider-anthropic-runtime`
//! with OAuth-specific concerns removed (no `is_oauth` flag, no model-substitution
//! warning, no OAuth tool-name remap).

use jcode_message_types::{ConnectionPhase, StreamEvent};
use serde::Deserialize;

/// Split one complete SSE event (terminated by a blank line) off the front of
/// `buffer`. Returns `None` if no complete event is present yet.
pub fn parse_sse_event(buffer: &mut String) -> Option<SseEvent> {
    let event_end = buffer.find("\n\n")?;
    let event_str = buffer[..event_end].to_string();
    buffer.drain(..event_end + 2);

    let mut event_type = String::new();
    let mut data = String::new();
    for line in event_str.lines() {
        if let Some(rest) = line.strip_prefix("event: ") {
            event_type = rest.to_string();
        } else if let Some(rest) = jcode_base::util::sse_data_line(line) {
            data = rest.to_string();
        }
    }
    if event_type.is_empty() && data.is_empty() {
        return None;
    }
    Some(SseEvent { event_type, data })
}

pub struct SseEvent {
    pub event_type: String,
    pub data: String,
}

#[derive(Default)]
pub struct SseStreamState {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_input_tokens: Option<u64>,
    pub cache_creation_input_tokens: Option<u64>,
    pub current_tool_use: Option<ToolUseAccumulator>,
    pub current_thinking_block: bool,
}

pub struct ToolUseAccumulator {
    pub input_json: String,
}

/// Turn one SSE event into zero or more jcode [`StreamEvent`]s.
pub fn process_sse_event(event: &SseEvent, state: &mut SseStreamState) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    match event.event_type.as_str() {
        "message_start" => {
            if let Ok(parsed) = serde_json::from_str::<MessageStartEvent>(&event.data) {
                if let Some(usage) = parsed.message.usage {
                    state.input_tokens = usage.input_tokens.map(|t| t as u64);
                    state.cache_read_input_tokens = usage.cache_read_input_tokens.map(|t| t as u64);
                    state.cache_creation_input_tokens =
                        usage.cache_creation_input_tokens.map(|t| t as u64);
                }
            }
        }
        "content_block_start" => {
            if let Ok(parsed) = serde_json::from_str::<ContentBlockStartEvent>(&event.data) {
                match parsed.content_block {
                    ApiContentBlockStart::Text { .. } => {}
                    ApiContentBlockStart::Thinking { thinking, .. } => {
                        state.current_thinking_block = true;
                        events.push(StreamEvent::ThinkingStart);
                        if !thinking.is_empty() {
                            events.push(StreamEvent::ThinkingDelta(thinking));
                        }
                    }
                    ApiContentBlockStart::RedactedThinking { .. } => {
                        state.current_thinking_block = true;
                        events.push(StreamEvent::ThinkingStart);
                    }
                    ApiContentBlockStart::ToolUse { id, name } => {
                        state.current_tool_use = Some(ToolUseAccumulator { input_json: String::new() });
                        events.push(StreamEvent::ToolUseStart { id, name });
                    }
                }
            }
        }
        "content_block_delta" => {
            if let Ok(parsed) = serde_json::from_str::<ContentBlockDeltaEvent>(&event.data) {
                match parsed.delta {
                    ApiDelta::Text { text } => events.push(StreamEvent::TextDelta(text)),
                    ApiDelta::InputJson { partial_json } => {
                        if let Some(tool) = state.current_tool_use.as_mut() {
                            tool.input_json.push_str(&partial_json);
                        }
                        events.push(StreamEvent::ToolInputDelta(partial_json));
                    }
                    ApiDelta::Thinking { thinking } => events.push(StreamEvent::ThinkingDelta(thinking)),
                    ApiDelta::Signature { signature } => {
                        events.push(StreamEvent::ThinkingSignatureDelta(signature))
                    }
                }
            }
        }
        "content_block_stop" => {
            if state.current_tool_use.take().is_some() {
                events.push(StreamEvent::ToolUseEnd);
            } else if state.current_thinking_block {
                state.current_thinking_block = false;
                events.push(StreamEvent::ThinkingEnd);
            }
        }
        "message_delta" => {
            if let Ok(parsed) = serde_json::from_str::<MessageDeltaEvent>(&event.data) {
                if let Some(usage) = parsed.usage {
                    state.output_tokens = usage.output_tokens.map(|t| t as u64);
                }
                if let Some(stop_reason) = parsed.delta.stop_reason {
                    events.push(StreamEvent::MessageEnd { stop_reason: Some(stop_reason) });
                }
            }
        }
        "message_stop" => {}
        "ping" => events.push(StreamEvent::ConnectionPhase { phase: ConnectionPhase::Streaming }),
        "error" => {
            jcode_base::logging::error(&format!("Anthropic-compatible stream error: {}", event.data));
            events.push(StreamEvent::Error {
                message: event.data.clone(),
                retry_after_secs: None,
            });
        }
        _ => {}
    }
    events
}

// ---- SSE response structs (serde Deserialize targets) ----

#[derive(Deserialize)]
struct MessageStartEvent {
    message: MessageStartMessage,
}
#[derive(Deserialize)]
struct MessageStartMessage {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    usage: Option<UsageInfo>,
}
#[derive(Deserialize)]
struct ContentBlockStartEvent {
    content_block: ApiContentBlockStart,
}
#[derive(Deserialize)]
#[serde(tag = "type")]
enum ApiContentBlockStart {
    #[serde(rename = "text")]
    Text { #[serde(default, rename = "text")] _text: String },
    #[serde(rename = "thinking")]
    Thinking {
        #[serde(default, rename = "thinking")]
        thinking: String,
        #[serde(default, rename = "signature")]
        _signature: Option<String>,
    },
    #[serde(rename = "redacted_thinking")]
    RedactedThinking { #[serde(default, rename = "data")] _data: String },
    #[serde(rename = "tool_use")]
    ToolUse { id: String, name: String },
}
#[derive(Deserialize)]
struct ContentBlockDeltaEvent {
    delta: ApiDelta,
}
#[derive(Deserialize)]
#[serde(tag = "type")]
enum ApiDelta {
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: String },
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: String },
    #[serde(rename = "signature_delta")]
    Signature { signature: String },
}
#[derive(Deserialize)]
struct MessageDeltaEvent {
    delta: MessageDeltaDelta,
    #[serde(default)]
    usage: Option<UsageInfo>,
}
#[derive(Deserialize)]
struct MessageDeltaDelta {
    #[serde(default)]
    stop_reason: Option<String>,
}
#[derive(Deserialize)]
struct UsageInfo {
    #[serde(default)]
    input_tokens: Option<u32>,
    #[serde(default)]
    output_tokens: Option<u32>,
    #[serde(default)]
    cache_read_input_tokens: Option<u32>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u32>,
}
```

- [ ] **Step 4: Make the module items reachable from the integration test**

In `crates/jcode-provider-anthropic-compatible-runtime/src/lib.rs`, the `mod sse;` declaration must expose items to the integration test. Integration tests only see `pub` items, so re-export the parser API at the crate root. Update `lib.rs`:

```rust
mod auth;
pub mod sse;
```

(`parse_sse_event`, `process_sse_event`, `SseEvent`, `SseStreamState`, `ToolUseAccumulator` are already `pub` inside `sse.rs`; making the module `pub` exposes them.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test -p jcode-provider-anthropic-compatible-runtime --test sse`
Expected: PASS (both tests).

- [ ] **Step 6: Commit (gated on user approval)**

```bash
git add crates/jcode-provider-anthropic-compatible-runtime/src/sse.rs \
        crates/jcode-provider-anthropic-compatible-runtime/src/lib.rs \
        crates/jcode-provider-anthropic-compatible-runtime/tests/sse.rs
git commit -m "feat(provider): port Anthropic SSE parser into anthropic-compatible runtime"
```

---

### Task 4: Implement the provider (constructor, request build, stream driver, `Provider` impl)

**Files:**
- Modify (fill in): `crates/jcode-provider-anthropic-compatible-runtime/src/auth.rs`
- Modify (fill in): `crates/jcode-provider-anthropic-compatible-runtime/src/lib.rs`
- Test: `crates/jcode-provider-anthropic-compatible-runtime/tests/loopback.rs`

**Interfaces:**
- Consumes: `jcode_base::config::{NamedProviderConfig, NamedProviderAuth, NamedProviderType}`, `jcode_base::provider_catalog::{normalize_api_base, load_api_key_from_env_or_config, is_safe_env_file_name}`, `jcode_provider_anthropic::{format_messages, format_tools, build_system_param_split, format_messages_with_identity, ApiRequest}`, `jcode_provider_core::{Provider, EventStream, anthropic_strip_1m_suffix}`, `jcode_provider_core::shared_http_client`, `jcode_message_types::{Message, ToolDefinition, StreamEvent, ConnectionPhase}`, the `sse` module from Task 3.
- Produces: `pub struct AnthropicCompatibleProvider` + `pub fn new_anthropic_compatible(profile_name: &str, profile: &NamedProviderConfig) -> Result<Self>` implementing `Provider` (`complete`, `name`, `fork`, `model`, `set_model`, `available_models`, `available_models_display`).

- [ ] **Step 1: Write the `auth` module**

Replace `crates/jcode-provider-anthropic-compatible-runtime/src/auth.rs`:

```rust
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
```

- [ ] **Step 2: Write the failing loopback test**

Create `crates/jcode-provider-anthropic-compatible-runtime/tests/loopback.rs`. It builds a provider pointed at a local `wiremock`-style server is overkill; instead assert request construction by exposing a pure helper. Add a pure helper `build_api_request` (see Step 3) and test it, plus a smoke test that `complete()` against an in-process HTTP server emits expected stream events. For the in-process server, use `tokio` + a raw `std::net::TcpListener` that writes a canned SSE body:

```rust
use jcode_base::config::{NamedProviderAuth, NamedProviderConfig, NamedProviderType};
use jcode_provider_anthropic_compatible_runtime::AnthropicCompatibleProvider;
use jcode_provider_core::Provider;
use jcode_message_types::{ContentBlock, Message, Role, StreamEvent};
use futures::StreamExt;

fn canned_profile(base_url: String) -> NamedProviderConfig {
    NamedProviderConfig {
        provider_type: NamedProviderType::AnthropicCompatible,
        base_url,
        api: None,
        auth: NamedProviderAuth::None, // loopback: no key needed
        auth_header: None,
        api_key_env: None,
        api_key: None,
        env_file: None,
        default_model: Some("glm-5.2".to_string()),
        requires_api_key: None,
        provider_routing: false,
        model_catalog: false,
        allow_provider_pinning: false,
        models: vec![],
        extra_body: None,
        supports_reasoning_effort: None,
    }
}

#[tokio::test]
async fn complete_streams_text_delta_from_anthropic_sse() {
    // Spin up a tiny TCP server that replies with a fixed Anthropic SSE body.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{}", addr);
    let body = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"model\":\"glm-5.2\",\"usage\":{\"input_tokens\":1}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        "event: message_delta\n",
        "data: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    tokio::spawn(async move {
        let (mut stream, _) = listener.accept().unwrap();
        use std::io::{Read, Write};
        let mut buf = [0u8; 4096];
        let _ = stream.read(&mut buf); // consume request line/headers
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
    });

    let provider = AnthropicCompatibleProvider::new_anthropic_compatible("zaia", &canned_profile(base_url)).unwrap();
    let msgs = vec![Message { role: Role::User, content: vec![ContentBlock::Text { text: "hi".into(), cache_control: None }], timestamp: None, tool_duration_ms: None }];
    let mut stream = provider.complete(&msgs, &[], "system", None).await.unwrap();
    let mut got_text = false;
    let mut got_end = false;
    while let Some(ev) = stream.next().await {
        match ev.unwrap() {
            StreamEvent::TextDelta(t) => { assert_eq!(t, "hi"); got_text = true; }
            StreamEvent::MessageEnd { .. } => { got_end = true; }
            _ => {}
        }
    }
    assert!(got_text, "expected a TextDelta");
    assert!(got_end, "expected a MessageEnd");
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cargo test -p jcode-provider-anthropic-compatible-runtime --test loopback`
Expected: FAIL — `AnthropicCompatibleProvider` / `new_anthropic_compatible` not defined.

- [ ] **Step 4: Implement the provider**

Replace `crates/jcode-provider-anthropic-compatible-runtime/src/lib.rs`:

```rust
//! Anthropic Messages-compatible provider runtime.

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
use jcode_provider_core::{anthropic_strip_1m_suffix as strip_1m_suffix, EventStream, Provider};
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
                if id.is_empty() { return None; }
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

        // is_oauth = false everywhere: api-key/Bearer provider, not OAuth.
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
        let model_for_stream = model.clone();

        tokio::spawn(async move {
            let _ = tx
                .send(Ok(StreamEvent::ConnectionType { connection: "https/sse".to_string() }))
                .await;
            let _ = tx
                .send(Ok(StreamEvent::ConnectionPhase { phase: ConnectionPhase::Connecting }))
                .await;
            if let Err(err) = run_stream(client, api_base, auth, request, tx, model_for_stream).await {
                jcode_base::logging::error(&format!(
                    "anthropic-compatible stream ended with error: {err:#}"
                ));
            }
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
    }

    fn name(&self) -> &str {
        "anthropic-compatible"
    }

    fn display_name(&self) -> String {
        self.profileName_or_default()
    }

    fn model(&self) -> String {
        // Best-effort synchronous snapshot is not possible with an async RwLock;
        // return the static default/last-seen via a blocking read would deadlock the
        // runtime, so surface the configured default. (Routing keys off the route
        // selection, not this label.)
        self.profile.default_model.clone().unwrap_or_default()
    }

    fn set_model(&self, model: &str) -> Result<()> {
        if self.static_models.is_empty() || self.static_models.iter().any(|m| m == model) {
            // mutate the live model
        } else {
            // Still allow it: anthropic-compatible endpoints may accept models not
            // listed statically. Don't over-restrict.
        }
        let lock = self.model.clone();
        let model = model.to_string();
        // Spawn is undesirable here; instead do a try_write (non-blocking).
        if let Ok(mut guard) = lock.try_write() {
            *guard = model;
        }
        Ok(())
    }

    fn available_models(&self) -> Vec<&'static str> {
        // Static models are owned Strings; return empty here and rely on
        // available_models_display (below) for the dynamic list.
        vec![]
    }

    fn available_models_display(&self) -> Vec<String> {
        self.static_models.clone()
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(
            Self::new_anthropic_compatible(&self.profile_name, &self.profile)
                .expect("anthropic-compatible provider fork must reconstruct"),
        )
    }
}

impl AnthropicCompatibleProvider {
    fn profileName_or_default(&self) -> String {
        if self.profile_name.is_empty() {
            "Anthropic-compatible".to_string()
        } else {
            self.profile_name.clone()
        }
    }
}

async fn run_stream(
    client: Client,
    api_base: String,
    auth: ProviderAuth,
    request: ApiRequest,
    tx: mpsc::Sender<Result<StreamEvent>>,
    _model: String,
) -> Result<()> {
    let url = format!("{}/v1/messages", api_base);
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
        .send(Ok(StreamEvent::ConnectionPhase { phase: ConnectionPhase::Streaming }))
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
```

> Note on `set_model`: the body shown avoids an `async` block inside a sync trait method by using `try_write`. If the project's `Provider::set_model` is `async` (re-check `jcode-provider-core/src/lib.rs:164` at execution time; it was `fn set_model` in the reference report), keep it synchronous as written. If it is `async`, change to `*self.model.write().await = model;`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test -p jcode-provider-anthropic-compatible-runtime`
Expected: PASS — both `sse` tests (Task 3) and the `loopback` test.

- [ ] **Step 6: Commit (gated on user approval)**

```bash
git add crates/jcode-provider-anthropic-compatible-runtime/src/auth.rs \
        crates/jcode-provider-anthropic-compatible-runtime/src/lib.rs \
        crates/jcode-provider-anthropic-compatible-runtime/tests/loopback.rs
git commit -m "feat(provider): implement AnthropicCompatibleProvider (complete + stream)"
```

---

### Task 5: Wire dispatch — route `anthropic-compatible` profiles to the new runtime

**Files:**
- Modify: `crates/jcode-base/src/provider/external.rs`
- Modify: `crates/jcode-base/src/provider/startup.rs:183-207`
- Modify: `crates/jcode-base/src/provider/mod.rs` (~3 `NamedProfile` sites)
- Modify: `src/cli/startup.rs:127-167`
- Modify (conditional): `crates/jcode-base/src/provider/activation.rs`

**Interfaces:**
- Produces: `jcode_base::provider::external::AnthropicCompatibleRuntimeSpec`, `register_anthropic_compatible_factory`, `instantiate_anthropic_compatible_runtime`.

- [ ] **Step 1: Add the spec enum + factory plumbing in `external.rs`**

In `crates/jcode-base/src/provider/external.rs`, alongside `OpenRouterRuntimeSpec` and `register_openrouter_factory` (lines 42-84), add:

```rust
#[derive(Debug, Clone)]
pub enum AnthropicCompatibleRuntimeSpec {
    NamedProfile {
        name: String,
        config: crate::config::NamedProviderConfig,
    },
}

type AnthropicCompatibleFactory =
    Arc<dyn Fn(AnthropicCompatibleRuntimeSpec) -> anyhow::Result<Arc<dyn Provider>> + Send + Sync>;

static ANTHROPIC_COMPATIBLE_FACTORY: once_cell::sync::OnceCell<AnthropicCompatibleFactory> =
    once_cell::sync::OnceCell::new();

pub fn register_anthropic_compatible_factory<F>(factory: F)
where
    F: Fn(AnthropicCompatibleRuntimeSpec) -> anyhow::Result<Arc<dyn Provider>> + Send + Sync + 'static,
{
    let _ = ANTHROPIC_COMPATIBLE_FACTORY.set(Arc::new(factory));
}

pub fn instantiate_anthropic_compatible_runtime(
    spec: AnthropicCompatibleRuntimeSpec,
) -> anyhow::Result<Arc<dyn Provider>> {
    let factory = ANTHROPIC_COMPATIBLE_FACTORY
        .get()
        .ok_or_else(|| anyhow::anyhow!("anthropic-compatible factory not registered"))?;
    factory(spec)
}
```

(If `once_cell` is not already a `jcode-base` dependency, check `crates/jcode-base/Cargo.toml`; the codebase already uses `once_cell::sync::OnceCell` for the OpenRouter factory per the reference report — mirror exactly the static/OnceCell pattern `OpenRouterRuntimeSpec` uses. Copy that pattern verbatim and rename.)

- [ ] **Step 2: Branch at the `NamedProfile` construction site in `startup.rs`**

In `crates/jcode-base/src/provider/startup.rs` (lines ~183-207, the `let openrouter = if has_openrouter_creds { ... }` block), replace the inner `let spec = ...` so an anthropic-compatible profile is routed to the new factory:

```rust
            let spec = named_profile
                .as_deref()
                .and_then(|profile_name| {
                    cfg.providers.get(profile_name).map(|profile| {
                        // Route anthropic-compatible profiles to their own runtime.
                        if profile.provider_type
                            == jcode_config_types::NamedProviderType::AnthropicCompatible
                        {
                            match external::instantiate_anthropic_compatible_runtime(
                                external::AnthropicCompatibleRuntimeSpec::NamedProfile {
                                    name: profile_name.to_string(),
                                    config: profile.clone(),
                                },
            ) {
                                Ok(p) => return Some(p);
                                Err(e) => {
                                    crate::logging::info(&format!(
                                        "Failed to initialize anthropic-compatible provider '{}': {}",
                                        profile_name, e
                                    ));
                                    return None;
                                }
                            }
                        }
                        external::instantiate_openrouter_runtime(
                            external::OpenRouterRuntimeSpec::NamedProfile {
                                name: profile_name.to_string(),
                                config: profile.clone(),
                            },
                        )
                        .ok()
                    })
                })
                .flatten();
            // `openrouter` becomes Option<Arc<dyn Provider>>: use `spec` directly.
            let openrouter = spec.or_else(|| {
                // fall back to Default openrouter runtime when no named profile matched
                external::instantiate_openrouter_runtime(external::OpenRouterRuntimeSpec::Default).ok()
            });
```

> Adjust the surrounding code so the binding type is `Option<Arc<dyn Provider>>` rather than the prior OpenRouter-specific shape. Keep behavior identical for non-anthropic-compatible profiles. The goal of this step is: **when `provider_type == AnthropicCompatible`, call the new factory; otherwise the existing path is unchanged.**

- [ ] **Step 3: Apply the same branch at the other `NamedProfile` sites in `mod.rs`**

In `crates/jcode-base/src/provider/mod.rs`, find every `OpenRouterRuntimeSpec::NamedProfile { .. }` construction (reference report cites ~`:903-908`, `:1127`, `:1183`). At each, wrap with the same `provider_type` branch: if `AnthropicCompatible`, build `AnthropicCompatibleRuntimeSpec::NamedProfile` and call `instantiate_anthropic_compatible_runtime`; else the existing OpenRouter call. Use `grep -n "OpenRouterRuntimeSpec::NamedProfile" crates/jcode-base/src/provider/mod.rs` to enumerate the exact lines first.

- [ ] **Step 4: Register the factory in the composition root**

In `src/cli/startup.rs` inside `register_external_provider_runtimes` (lines 127-167), after the `register_openrouter_factory(...)` closure, add:

```rust
    crate::provider::external::register_anthropic_compatible_factory(|spec| {
        use crate::provider::external::AnthropicCompatibleRuntimeSpec;
        use jcode_provider_anthropic_compatible_runtime::AnthropicCompatibleProvider;
        let provider: std::sync::Arc<dyn crate::provider::Provider> = match spec {
            AnthropicCompatibleRuntimeSpec::NamedProfile { name, config } => {
                std::sync::Arc::new(AnthropicCompatibleProvider::new_anthropic_compatible(&name, &config)?)
            }
        };
        Ok(provider)
    });
```

- [ ] **Step 5: Add `RuntimeProviderId::AnthropicCompatible` only if the compiler requires it**

Run: `cargo check -p jcode-base`
- If it compiles, skip to Step 6 (no `RuntimeProviderId` change needed).
- If it reports a non-exhaustive match error on `NamedProviderType` or `RuntimeProviderId`, add the `AnthropicCompatible` arm at each flagged site. For `RuntimeProviderId` (`crates/jcode-base/src/provider/activation.rs:10-25`), add `AnthropicCompatible,` and extend `key()`/`label()`/`apply_env` (`:27-64`, `:159-200`) with a sensible entry (`key: "anthropic-compatible"`, `label: "Anthropic-compatible"`).

- [ ] **Step 6: Build the whole workspace**

Run: `cargo check`
Expected: PASS across all crates.

- [ ] **Step 7: Commit (gated on user approval)**

```bash
git add crates/jcode-base/src/provider/external.rs \
        crates/jcode-base/src/provider/startup.rs \
        crates/jcode-base/src/provider/mod.rs \
        crates/jcode-base/src/provider/activation.rs \
        src/cli/startup.rs
git commit -m "feat(provider): dispatch anthropic-compatible profiles to new runtime"
```

---

### Task 6: Config wiring test + real-Claude regression guard

**Files:**
- Test: `crates/jcode-provider-anthropic-compatible-runtime/tests/wiring.rs`
- Test: `crates/jcode-provider-anthropic-runtime` existing suite (no new file — just run it)

**Interfaces:**
- Consumes: the dispatch wiring from Task 5.

- [ ] **Step 1: Write the wiring test**

Create `crates/jcode-provider-anthropic-compatible-runtime/tests/wiring.rs`:

```rust
use jcode_base::config::{NamedProviderAuth, NamedProviderConfig, NamedProviderType};
use jcode_provider_anthropic_compatible_runtime::AnthropicCompatibleProvider;

#[test]
fn zaia_profile_constructs_and_has_static_models() {
    let profile = NamedProviderConfig {
        provider_type: NamedProviderType::AnthropicCompatible,
        base_url: "https://api.z.ai/api/anthropic".to_string(),
        api: None,
        auth: NamedProviderAuth::Bearer,
        auth_header: None,
        api_key_env: Some("Z_AI_API_KEY".to_string()),
        api_key: None,
        env_file: Some("zai.env".to_string()),
        default_model: Some("glm-5.2".to_string()),
        requires_api_key: Some(true),
        provider_routing: true,
        model_catalog: false,
        allow_provider_pinning: false,
        models: vec![
            jcode_base::config::NamedProviderModelConfig {
                id: "glm-5.2".to_string(),
                context_window: Some(1_000_000),
                input: vec![],
            },
        ],
        extra_body: None,
        supports_reasoning_effort: None,
    };
    // Construction must not require the key to be present at build time only if
    // the env is unset — but from_profile() errors when Bearer + no key. Set a
    // throwaway key for the test.
    std::env::set_var("Z_AI_API_KEY", "test-key");
    let p = AnthropicCompatibleProvider::new_anthropic_compatible("zaia", &profile)
        .expect("constructs zaia profile");
    assert_eq!(p.name(), "anthropic-compatible");
    assert!(p.available_models_display().iter().any(|m| m == "glm-5.2"));
    std::env::remove_var("Z_AI_API_KEY");
}
```

- [ ] **Step 2: Run the new wiring test**

Run: `cargo test -p jcode-provider-anthropic-compatible-runtime --test wiring`
Expected: PASS.

- [ ] **Step 3: Run the real-Claude runtime's existing tests (regression guard)**

Run: `cargo test -p jcode-provider-anthropic-runtime`
Expected: PASS — unchanged. This crate was never modified; this confirms no incidental breakage from the config/dispatch changes.

- [ ] **Step 4: Run the full workspace test suite (fast subset)**

Run: `cargo test --workspace --lib --bins` (or `cargo test --workspace` if time permits)
Expected: PASS (no regressions). Investigate any failure; the most likely is an exhaustive-match site missed in Task 5 Step 5.

- [ ] **Step 5: (Optional, network-gated) provider-doctor e2e probe**

If a live `Z_AI_API_KEY` is available, run the provider doctor against a real `[providers.zaia]` config entry and confirm a plain chat turn completes over `api.z.ai/api/anthropic`. This is a manual, network-gated check — skip in CI. Document the result in the spec's "Risks / open questions" (model-suffix `[1m]` handling).

- [ ] **Step 6: Add the `[providers.zaia]` entry to the user's config (manual, not committed)**

Add to `~/.jcode/config.toml` (local machine only — do not commit this key-bearing file):

```toml
[providers.zaia]
type = "anthropic-compatible"
base_url = "https://api.z.ai/api/anthropic"
auth = "bearer"
api_key_env = "Z_AI_API_KEY"
env_file = "zai.env"
default_model = "glm-5.2"
model_catalog = false
provider_routing = true
allow_provider_pinning = false

[[providers.zaia.models]]
id = "glm-5.2"
context_window = 1000000

[[providers.zaia.models]]
id = "glm-4.7"
context_window = 200000
```

- [ ] **Step 7: Rebuild + restart the jcode server onto the new binary**

Run: `~/.jcode/source/jcode/scripts/install_release.sh --fast`
Expected: builds, installs to `~/.jcode/builds/versions/<hash>/`, reloads/starts the workshop server. Confirm with `~/.local/bin/jcode --version` that the new hash is live, then verify `zaia` appears in the model picker and a turn to `glm-5.2` via `zaia` streams.

- [ ] **Step 8: Commit final task (gated on user approval)**

```bash
git add crates/jcode-provider-anthropic-compatible-runtime/tests/wiring.rs
git commit -m "test(provider): anthropic-compatible config wiring + regression guard"
```

---

## Self-Review (completed during authoring)

**Spec coverage:** spec §1 Architecture → Tasks 2-4; §2 Config → Tasks 1, 6; §3 Data flow → Task 4 (request build + stream); §4 Dispatch wiring → Task 5; §5 Error handling → Task 4 (`run_stream` maps non-2xx → bail, idle → bail; participation in failover is automatic via the existing transport-error classification once the provider is registered); §6 Testing → Tasks 3, 4, 6 (+ optional doctor probe Task 6 Step 5). All spec sections covered.

**Open implementation notes (flagged, not placeholders):**
- `Provider::set_model` sync-vs-async: verified `fn set_model` in the reference report; if execution-time re-read shows `async`, adjust Task 4 Step 4 as noted.
- `once_cell` usage in `external.rs`: mirror the exact pattern the existing `OpenRouterRuntimeSpec` factory uses (the reference report confirms a static `OnceCell`-based registry exists there).
- `RuntimeProviderId::AnthropicCompatible` may not be required if dispatch keys off `provider_type` at the construction sites only — Task 5 Step 5 defers to the compiler.

**Type consistency:** `new_anthropic_compatible`, `AnthropicCompatibleProvider`, `AnthropicCompatibleRuntimeSpec`, `ProviderAuth::from_profile` names are used consistently across Tasks 4-5. `sse::parse_sse_event` / `process_sse_event` / `SseStreamState` consistent across Tasks 3-4.
