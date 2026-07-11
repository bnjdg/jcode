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
