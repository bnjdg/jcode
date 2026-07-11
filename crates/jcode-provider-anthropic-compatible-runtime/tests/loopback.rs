//! Loopback smoke test: drives the real `complete()` -> HTTP -> SSE-parser path
//! against an in-process TCP server that emits a canned Anthropic SSE body.
//! Asserts a real `TextDelta("hi")` and a `MessageEnd` reach the caller.

use futures::StreamExt;
use jcode_base::config::{NamedProviderAuth, NamedProviderConfig, NamedProviderType};
use jcode_message_types::{ContentBlock, Message, Role, StreamEvent};
use jcode_provider_anthropic_compatible_runtime::AnthropicCompatibleProvider;
use jcode_provider_core::Provider;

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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn complete_streams_text_delta_from_anthropic_sse() {
    // Spin up a tiny TCP server that replies with a fixed Anthropic SSE body.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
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

    let provider =
        AnthropicCompatibleProvider::new_anthropic_compatible("zaia", &canned_profile(base_url))
            .unwrap();
    let msgs = vec![Message {
        role: Role::User,
        content: vec![ContentBlock::Text {
            text: "hi".into(),
            cache_control: None,
        }],
        timestamp: None,
        tool_duration_ms: None,
    }];
    let mut stream = provider
        .complete(&msgs, &[], "system", None)
        .await
        .unwrap();
    let mut got_text = false;
    let mut got_end = false;
    while let Some(ev) = stream.next().await {
        match ev {
            Ok(StreamEvent::TextDelta(t)) => {
                assert_eq!(t, "hi");
                got_text = true;
            }
            Ok(StreamEvent::MessageEnd { .. }) => {
                got_end = true;
            }
            Ok(_) => {}
            Err(e) => {
                panic!("unexpected stream error: {e:?}");
            }
        }
    }
    assert!(got_text, "expected a TextDelta");
    assert!(got_end, "expected a MessageEnd");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn complete_surfaces_http_error_as_stream_err() {
    // Locks the Task-4 Fix-2 contract: an HTTP error from the endpoint must
    // surface as `Err` to the consumer (not be silently swallowed as a bare
    // stream end). Cross-provider failover relies on this signal.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let body = "{}"; // empty/error body
    tokio::spawn(async move {
        let (mut stream, _) = listener.accept().unwrap();
        use std::io::{Read, Write};
        let mut buf = [0u8; 4096];
        let _ = stream.read(&mut buf); // consume request line/headers
        let resp = format!(
            "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
    });

    // `canned_profile` uses auth = None, so no key is needed.
    let provider =
        AnthropicCompatibleProvider::new_anthropic_compatible("zaia", &canned_profile(base_url))
            .unwrap();
    let msgs = vec![Message {
        role: Role::User,
        content: vec![ContentBlock::Text {
            text: "hi".into(),
            cache_control: None,
        }],
        timestamp: None,
        tool_duration_ms: None,
    }];
    let mut stream = provider
        .complete(&msgs, &[], "system", None)
        .await
        .unwrap();
    let mut got_err = false;
    while let Some(ev) = stream.next().await {
        if let Err(e) = ev {
            assert!(
                e.to_string().contains("429"),
                "error should mention 429, got: {e}"
            );
            got_err = true;
            break;
        }
    }
    assert!(
        got_err,
        "expected the stream to surface an Err for the 429 response"
    );
}
