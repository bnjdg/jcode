//! Vision fusion: preprocess image blocks via a vision model sidecall.
//!
//! When the active model doesn't support image input but a vision model is
//! configured (`[provider.fusion]`), this module:
//!
//! 1. Extracts `ContentBlock::Image` blocks from the message list.
//! 2. Sends each image to the vision model with a "describe this image" prompt.
//! 3. Replaces the image block with a text block containing the description.
//!
//! The result is a message list that any text-only model can process, even
//! though the original conversation contained images.

use crate::message::{ContentBlock, Message, Role};

/// Check whether any message in the list contains image blocks.
pub fn messages_contain_images(messages: &[Message]) -> bool {
    messages.iter().any(|msg| {
        msg.content
            .iter()
            .any(|block| matches!(block, ContentBlock::Image { .. }))
    })
}

/// Count total image blocks across all messages.
pub fn count_images(messages: &[Message]) -> usize {
    messages
        .iter()
        .flat_map(|msg| &msg.content)
        .filter(|block| matches!(block, ContentBlock::Image { .. }))
        .count()
}

/// The system prompt for the vision sidecall. Kept short to minimize latency
/// and token cost.
const VISION_SYSTEM: &str = "You are a vision assistant. Describe the image concisely for a coding agent. Focus on text, errors, UI elements, charts, and relevant technical details. Be thorough but not verbose.";

/// The user prompt for the vision sidecall.
const VISION_PROMPT: &str = "Describe this image in detail. If it contains code, errors, logs, or UI elements, transcribe the key information.";

/// Process messages through vision fusion: replace image blocks with text
/// descriptions from the vision model.
///
/// This function:
/// 1. Finds all image blocks in the messages.
/// 2. For each image, makes a sidecall to the vision model.
/// 3. Replaces image blocks with text blocks containing the descriptions.
///
/// If the sidecall fails for a specific image, that image is replaced with a
/// placeholder text noting the failure, so the turn continues rather than
/// erroring out.
///
/// Returns the modified messages. When no images are present, returns a clone
/// of the original.
pub async fn fuse_images(
    messages: &[Message],
    provider: &dyn crate::provider::Provider,
    vision_model: &str,
    max_images: usize,
) -> Vec<Message> {
    if !messages_contain_images(messages) {
        return messages.to_vec();
    }

    // Save and switch to the vision model.
    let original_model = provider.model();
    let mut switched = false;
    if vision_model != original_model {
        match crate::provider::set_model_with_auth_refresh(provider, vision_model) {
            Ok(()) => switched = true,
            Err(e) => {
                crate::logging::warn(&format!(
                    "Vision fusion: failed to switch to vision model '{}': {}",
                    vision_model, e
                ));
                // Can't switch; return messages as-is (images may be dropped
                // by the base model's request builder).
                return messages.to_vec();
            }
        }
    }

    // Process messages: replace image blocks with vision descriptions.
    let mut processed = Vec::with_capacity(messages.len());
    let mut images_processed = 0usize;

    for msg in messages {
        let mut new_content = Vec::with_capacity(msg.content.len());
        for block in &msg.content {
            match block {
                ContentBlock::Image { media_type, data } => {
                    if images_processed >= max_images {
                        new_content.push(ContentBlock::Text {
                            text: "[image dropped: per-turn image limit reached]".to_string(),
                            cache_control: None,
                        });
                        continue;
                    }
                    images_processed += 1;

                    // Build a single-message request with the image.
                    let image_msg = Message {
                        role: Role::User,
                        content: vec![
                            ContentBlock::Image {
                                media_type: media_type.clone(),
                                data: data.clone(),
                            },
                            ContentBlock::Text {
                                text: VISION_PROMPT.to_string(),
                                cache_control: None,
                            },
                        ],
                        timestamp: None,
                        tool_duration_ms: None,
                    };

                    let description = match describe_image(provider, &image_msg).await {
                        Ok(desc) => desc,
                        Err(e) => {
                            crate::logging::warn(&format!(
                                "Vision fusion: sidecall failed for image {}: {}",
                                images_processed, e
                            ));
                            format!("[vision sidecall failed: {}]", e)
                        }
                    };

                    crate::logging::info(&format!(
                        "Vision fusion: described image {} ({} chars)",
                        images_processed,
                        description.len()
                    ));

                    new_content.push(ContentBlock::Text {
                        text: format!("[image content]: {}", description),
                        cache_control: None,
                    });
                }
                other => new_content.push(other.clone()),
            }
        }
        processed.push(Message {
            role: msg.role.clone(),
            content: new_content,
            timestamp: msg.timestamp,
            tool_duration_ms: msg.tool_duration_ms,
        });
    }

    // Restore the original model.
    if switched && original_model != provider.model() {
        let _ = crate::provider::set_model_with_auth_refresh(provider, &original_model);
    }

    processed
}

/// Send a single image to the vision model and get back a text description.
async fn describe_image(
    provider: &dyn crate::provider::Provider,
    image_msg: &Message,
) -> anyhow::Result<String> {
    use futures::StreamExt;

    let messages = vec![image_msg.clone()];
    let stream = provider
        .complete(&messages, &[], VISION_SYSTEM, None)
        .await?;

    let mut result = String::new();
    tokio::pin!(stream);
    while let Some(event) = stream.next().await {
        match event {
            Ok(crate::message::StreamEvent::TextDelta(text)) => result.push_str(&text),
            Ok(_) => {}
            Err(err) => return Err(err),
        }
    }

    if result.trim().is_empty() {
        anyhow::bail!("vision model returned empty description");
    }

    Ok(result.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user_with_text(text: &str) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: text.to_string(),
                cache_control: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        }
    }

    fn user_with_image() -> Message {
        Message {
            role: Role::User,
            content: vec![
                ContentBlock::Image {
                    media_type: "image/png".to_string(),
                    data: "iVBORw0KGgo=".to_string(),
                },
                ContentBlock::Text {
                    text: "What is this?".to_string(),
                    cache_control: None,
                },
            ],
            timestamp: None,
            tool_duration_ms: None,
        }
    }

    #[test]
    fn detects_images_in_messages() {
        assert!(!messages_contain_images(&[user_with_text("hello")]));
        assert!(messages_contain_images(&[user_with_image()]));
    }

    #[test]
    fn counts_images_correctly() {
        assert_eq!(count_images(&[user_with_text("hello")]), 0);
        assert_eq!(count_images(&[user_with_image()]), 1);
    }

    #[test]
    fn detects_multiple_images() {
        let msg = Message {
            role: Role::User,
            content: vec![
                ContentBlock::Image {
                    media_type: "image/png".to_string(),
                    data: "abc".to_string(),
                },
                ContentBlock::Text {
                    text: "and".to_string(),
                    cache_control: None,
                },
                ContentBlock::Image {
                    media_type: "image/jpeg".to_string(),
                    data: "def".to_string(),
                },
            ],
            timestamp: None,
            tool_duration_ms: None,
        };
        assert_eq!(count_images(&[msg]), 2);
    }
}
