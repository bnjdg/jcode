//! Turn raw HTTP error bodies into the message the provider actually sent.
//!
//! Users want "Usage limit reached for 5 hour. Your limit will reset at ..."
//! rather than a generic "chat request failed" plus connectivity advice.

use serde_json::Value;

const MAX_MESSAGE_CHARS: usize = 300;

/// Best-effort human message from a provider error body. Handles the common
/// shapes: `{"error":{"message":..}}`, `{"error":"..."}`, `{"message":..}`,
/// `{"detail":..}` and `{"error_description":..}`. Falls back to short plain
/// text bodies. Returns `None` for empty or unhelpful bodies.
pub fn provider_error_message(body: &str) -> Option<String> {
    let body = body.trim();
    if body.is_empty() {
        return None;
    }
    let message = match serde_json::from_str::<Value>(body) {
        Ok(json) => message_from_json(&json)?,
        Err(_) => {
            // Plain text or HTML. Only surface short single-line text.
            if body.starts_with('<') || body.lines().count() > 3 {
                return None;
            }
            body.to_string()
        }
    };
    let message = message.split_whitespace().collect::<Vec<_>>().join(" ");
    if message.is_empty() {
        return None;
    }
    Some(truncate(&message))
}

fn message_from_json(json: &Value) -> Option<String> {
    // Some providers wrap errors in an array (e.g. Google).
    if let Some(first) = json.as_array().and_then(|items| items.first()) {
        return message_from_json(first);
    }
    let error = json.get("error");
    let candidates = [
        error.and_then(|e| e.get("message")),
        error.filter(|e| e.is_string()),
        json.get("message"),
        json.get("detail"),
        json.get("error_description"),
        error.and_then(|e| e.get("code")),
    ];
    for candidate in candidates.into_iter().flatten() {
        match candidate {
            Value::String(text) if !text.trim().is_empty() => return Some(text.clone()),
            Value::Object(_) | Value::Array(_) => {
                if let Some(nested) = message_from_json(candidate) {
                    return Some(nested);
                }
            }
            _ => {}
        }
    }
    None
}

fn truncate(message: &str) -> String {
    if message.chars().count() <= MAX_MESSAGE_CHARS {
        return message.to_string();
    }
    let cut: String = message.chars().take(MAX_MESSAGE_CHARS).collect();
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_zai_usage_limit_message() {
        let body = r#"{"error":{"code":"1308","message":"Usage limit reached for 5 hour. Your limit will reset at 2026-11-27 18:47:49"}}"#;
        assert_eq!(
            provider_error_message(body).as_deref(),
            Some("Usage limit reached for 5 hour. Your limit will reset at 2026-11-27 18:47:49")
        );
    }

    #[test]
    fn extracts_common_shapes() {
        assert_eq!(
            provider_error_message(r#"{"error":"Rate limit exceeded."}"#).as_deref(),
            Some("Rate limit exceeded.")
        );
        assert_eq!(
            provider_error_message(r#"{"message":"model not found"}"#).as_deref(),
            Some("model not found")
        );
        assert_eq!(
            provider_error_message(r#"{"detail":"Not Found"}"#).as_deref(),
            Some("Not Found")
        );
        assert_eq!(
            provider_error_message(
                r#"{"type":"error","error":{"type":"FreeUsageLimitError","message":"Free usage limit reached."}}"#
            )
            .as_deref(),
            Some("Free usage limit reached.")
        );
        assert_eq!(
            provider_error_message(r#"[{"error":{"message":"quota"}}]"#).as_deref(),
            Some("quota")
        );
    }

    #[test]
    fn ignores_empty_html_and_codes_without_text() {
        assert_eq!(provider_error_message(""), None);
        assert_eq!(provider_error_message("{}"), None);
        assert_eq!(provider_error_message("<html><body>502</body></html>"), None);
        assert_eq!(
            provider_error_message("upstream timeout").as_deref(),
            Some("upstream timeout")
        );
    }
}
