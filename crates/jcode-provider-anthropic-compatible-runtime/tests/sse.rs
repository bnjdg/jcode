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
    assert_eq!(state.input_tokens, Some(10));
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

#[test]
fn parses_thinking_block() {
    // Exercises the `content_block_start` Thinking arm (with empty initial
    // thinking), a `thinking_delta`, and `content_block_stop` -> ThinkingEnd.
    let raw = "\
event: content_block_start\n\
data: {\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n\
event: content_block_delta\n\
data: {\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"reasoning here\"}}\n\n\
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
        jcode_message_types::StreamEvent::ThinkingStart
    )), "expected ThinkingStart, got {events:?}");
    assert!(events.iter().any(|e| matches!(
        e,
        jcode_message_types::StreamEvent::ThinkingDelta(t) if t == "reasoning here"
    )), "expected ThinkingDelta(\"reasoning here\"), got {events:?}");
    assert!(events.iter().any(|e| matches!(
        e,
        jcode_message_types::StreamEvent::ThinkingEnd
    )), "expected ThinkingEnd, got {events:?}");
    assert!(
        !state.current_thinking_block,
        "current_thinking_block should be cleared after content_block_stop"
    );
}
