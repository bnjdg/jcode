use crate::message::{ContentBlock, Message, Role};

const MAX_TEXT_CHARS: usize = 600;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuityCapsule {
    pub objective: Option<String>,
    pub recent_tail: Vec<String>,
    pub tool_summaries: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffMode {
    Full,
    TailWithCapsule,
    CapsuleOnly,
}

pub fn choose_handoff_mode(
    total_messages: usize,
    estimated_tokens: usize,
    cross_provider: bool,
) -> HandoffMode {
    if cross_provider {
        if estimated_tokens >= 200_000 || total_messages >= 500 {
            HandoffMode::CapsuleOnly
        } else if estimated_tokens >= 16_000 || total_messages >= 40 {
            HandoffMode::TailWithCapsule
        } else {
            HandoffMode::Full
        }
    } else if estimated_tokens >= 150_000 || total_messages >= 300 {
        HandoffMode::TailWithCapsule
    } else {
        HandoffMode::Full
    }
}

pub(super) fn provider_neutral_handoff_messages(
    messages: &[Message],
    max_recent_messages: usize,
) -> Vec<Message> {
    let capsule = ContinuityCapsule::from_messages(messages, max_recent_messages).to_prompt();
    let mut handoff = vec![Message::user(&capsule)];
    handoff.extend(
        crate::provider::model_router::normalize_tool_transcript_for_provider_handoff(messages),
    );
    handoff
}

impl ContinuityCapsule {
    pub fn from_messages(messages: &[Message], max_recent_messages: usize) -> Self {
        let objective = messages
            .iter()
            .find(|message| message.role == Role::User)
            .and_then(first_text_block)
            .map(trim_for_capsule);

        let mut tool_names_by_id = std::collections::HashMap::<String, String>::new();
        let mut tool_summaries = Vec::new();
        for message in messages {
            for block in &message.content {
                match block {
                    ContentBlock::ToolUse {
                        id, name, input, ..
                    } => {
                        tool_names_by_id.insert(id.clone(), name.clone());
                        tool_summaries.push(format!(
                            "tool `{}` requested with input: {}",
                            name,
                            trim_for_capsule(&input.to_string())
                        ));
                    }
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } => {
                        let name = tool_names_by_id
                            .get(tool_use_id)
                            .map(String::as_str)
                            .unwrap_or("tool");
                        let status = if is_error.unwrap_or(false) {
                            "error"
                        } else {
                            "success"
                        };
                        tool_summaries.push(format!(
                            "tool `{}` result ({}): {}",
                            name,
                            status,
                            trim_for_capsule(content)
                        ));
                    }
                    _ => {}
                }
            }
        }

        let recent_tail = messages
            .iter()
            .rev()
            .filter_map(message_summary)
            .take(max_recent_messages)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        Self {
            objective,
            recent_tail,
            tool_summaries,
        }
    }

    pub fn to_prompt(&self) -> String {
        let mut out = String::from("# Continuity Capsule\n\n");
        out.push_str("## Current objective\n");
        out.push_str(
            self.objective
                .as_deref()
                .filter(|value| !value.trim().is_empty())
                .unwrap_or("Continue the active task from the provided working state."),
        );
        out.push_str("\n\n## Recent live tail\n");
        if self.recent_tail.is_empty() {
            out.push_str("- (no recent text messages)\n");
        } else {
            for item in &self.recent_tail {
                out.push_str("- ");
                out.push_str(item);
                out.push('\n');
            }
        }
        out.push_str("\n## Tool results that matter\n");
        if self.tool_summaries.is_empty() {
            out.push_str("- (no recent tool activity)\n");
        } else {
            for item in &self.tool_summaries {
                out.push_str("- ");
                out.push_str(item);
                out.push('\n');
            }
        }
        out.push_str("\n## Handoff instruction\nContinue from this working state. Do not re-read broad history unless a missing fact is required.\n");
        out
    }
}

fn first_text_block(message: &Message) -> Option<&str> {
    message.content.iter().find_map(|block| match block {
        ContentBlock::Text { text, .. } => Some(text.as_str()),
        _ => None,
    })
}

fn message_summary(message: &Message) -> Option<String> {
    let text = first_text_block(message)?;
    let role = match message.role {
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    Some(format!("{}: {}", role, trim_for_capsule(text)))
}

fn trim_for_capsule(value: &str) -> String {
    let normalized = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.chars().count() <= MAX_TEXT_CHARS {
        return normalized;
    }
    let mut trimmed: String = normalized.chars().take(MAX_TEXT_CHARS).collect();
    trimmed.push('…');
    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assistant_with_tool() -> Message {
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "toolu_123".to_string(),
                name: "bash".to_string(),
                input: json!({"command":"cat huge.log"}),
                thought_signature: Some("provider-native-signature".to_string()),
            }],
            timestamp: None,
            tool_duration_ms: None,
        }
    }

    fn tool_result() -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "toolu_123".to_string(),
                content: "found reset mismatch at mtk_eth_soc.c:123".to_string(),
                is_error: Some(false),
            }],
            timestamp: None,
            tool_duration_ms: Some(42),
        }
    }

    #[test]
    fn capsule_includes_objective_recent_tail_and_tool_summary() {
        let messages = vec![
            Message::user("Investigate why rain101 eth0 TX stalls"),
            Message::assistant_text("I will compare cleanroom and E5 reset order."),
            assistant_with_tool(),
            tool_result(),
            Message::assistant_text("The likely issue is reset ordering."),
        ];

        let capsule = ContinuityCapsule::from_messages(&messages, 3);
        let prompt = capsule.to_prompt();

        assert_eq!(
            capsule.objective.as_deref(),
            Some("Investigate why rain101 eth0 TX stalls")
        );
        assert!(prompt.contains("# Continuity Capsule"));
        assert!(prompt.contains("Current objective"));
        assert!(prompt.contains("Investigate why rain101 eth0 TX stalls"));
        assert!(prompt.contains("Recent live tail"));
        assert!(prompt.contains("The likely issue is reset ordering."));
        assert!(prompt.contains("Tool results that matter"));
        assert!(prompt.contains("bash"));
        assert!(prompt.contains("found reset mismatch"));
    }

    #[test]
    fn capsule_prompt_excludes_provider_native_tool_protocol() {
        let messages = vec![assistant_with_tool(), tool_result()];
        let prompt = ContinuityCapsule::from_messages(&messages, 4).to_prompt();

        assert!(!prompt.contains("toolu_123"));
        assert!(!prompt.contains("thought_signature"));
        assert!(!prompt.contains("provider-native-signature"));
        assert!(!prompt.contains("ToolUse"));
        assert!(prompt.contains("bash"));
        assert!(prompt.contains("cat huge.log"));
    }

    #[test]
    fn handoff_policy_keeps_small_same_provider_context_full() {
        assert_eq!(choose_handoff_mode(20, 8_000, false), HandoffMode::Full);
    }

    #[test]
    fn handoff_policy_compacts_large_same_provider_context() {
        assert_eq!(
            choose_handoff_mode(400, 180_000, false),
            HandoffMode::TailWithCapsule
        );
    }

    #[test]
    fn handoff_policy_capsules_cross_provider_huge_context() {
        assert_eq!(
            choose_handoff_mode(900, 450_000, true),
            HandoffMode::CapsuleOnly
        );
    }

    #[test]
    fn handoff_policy_uses_tail_and_capsule_for_cross_provider_medium_context() {
        assert_eq!(
            choose_handoff_mode(80, 45_000, true),
            HandoffMode::TailWithCapsule
        );
    }

    #[test]
    fn handoff_policy_boundary_thresholds_are_exact() {
        // Cross-provider: below 16k tokens and under 40 messages stays Full
        assert_eq!(choose_handoff_mode(39, 15_999, true), HandoffMode::Full);
        // Cross-provider: exactly 16k flips to TailWithCapsule
        assert_eq!(
            choose_handoff_mode(39, 16_000, true),
            HandoffMode::TailWithCapsule
        );
        // Cross-provider: exactly 40 messages flips to TailWithCapsule
        assert_eq!(
            choose_handoff_mode(40, 15_999, true),
            HandoffMode::TailWithCapsule
        );
        // Cross-provider: exactly 200k flips to CapsuleOnly
        assert_eq!(
            choose_handoff_mode(10, 200_000, true),
            HandoffMode::CapsuleOnly
        );
        // Cross-provider: exactly 500 messages flips to CapsuleOnly
        assert_eq!(
            choose_handoff_mode(500, 10_000, true),
            HandoffMode::CapsuleOnly
        );
        // Same-provider: below 150k stays Full
        assert_eq!(choose_handoff_mode(299, 149_999, false), HandoffMode::Full);
        // Same-provider: exactly 150k flips to TailWithCapsule
        assert_eq!(
            choose_handoff_mode(299, 150_000, false),
            HandoffMode::TailWithCapsule
        );
        // Same-provider: exactly 300 messages flips to TailWithCapsule
        assert_eq!(
            choose_handoff_mode(300, 10_000, false),
            HandoffMode::TailWithCapsule
        );
        // Same-provider never escalates to CapsuleOnly
        assert_eq!(
            choose_handoff_mode(9999, 999_999, false),
            HandoffMode::TailWithCapsule
        );
    }

    #[test]
    fn provider_neutral_handoff_prepends_capsule_and_removes_raw_tool_blocks() {
        let messages = vec![
            Message::user("Continue rain101 reset investigation"),
            assistant_with_tool(),
            tool_result(),
        ];

        let handoff = provider_neutral_handoff_messages(&messages, 4);

        assert!(handoff.len() >= 2);
        let first_text = first_text_block(&handoff[0]).expect("capsule text");
        assert!(first_text.contains("# Continuity Capsule"));
        assert!(first_text.contains("Continue rain101 reset investigation"));
        assert!(first_text.contains("found reset mismatch"));
        assert!(
            handoff
                .iter()
                .all(|message| message.content.iter().all(|block| {
                    !matches!(
                        block,
                        ContentBlock::ToolUse { .. } | ContentBlock::ToolResult { .. }
                    )
                }))
        );
    }
}
