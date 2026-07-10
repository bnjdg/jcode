//! Task-based model routing.
//!
//! When enabled via `[provider.model_routing]`, this module evaluates the
//! current turn's signals (estimated input size, whether the turn is a
//! tool-only continuation) and selects the most appropriate model from the
//! user's configured routes or auto-discovered available models.
//!
//! Routes can specify a single `model` or a list of `models` with a selection
//! strategy (`"first"`, `"cheapest"`, `"round_robin"`, `"most_credits"`,
//! `"balanced"`). When no routes are configured but `enabled = true`, the
//! router auto-discovers available models from the logged-in provider and
//! builds a default balanced profile.

use crate::config::{ModelRouteConfig, ModelRoutingConfig};
use jcode_message_types::{ContentBlock, Message};
use std::sync::atomic::{AtomicU64, Ordering};

/// Per-role round-robin counters for `strategy = "round_robin"`.
static ROUND_ROBIN_COUNTER: AtomicU64 = AtomicU64::new(0);

// =========================================================================
// Model classification
// =========================================================================

/// Classify a model into a capability tier for fitness scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelTier {
    /// Flagship reasoning: claude-opus, claude-fable, gpt-5.5-pro
    Flagship,
    /// Strong reasoning: claude-opus-4-8, glm-5.2, kimi-k2.7-code, gpt-5.5
    Strong,
    /// Mid-tier: claude-sonnet, gpt-5.4
    Mid,
    /// Fast/cheap: claude-haiku, gpt-5.4-mini, gpt-5.4-nano, gpt-5.1/5.2/5.3
    Fast,
    /// Long-context specialist: glm-5.2 (1M), gemini-2.5-pro, [1m] variants
    LongContext,
    /// Unknown / unclassified
    Unknown,
}

impl ModelTier {
    fn from_model(model_spec: &str) -> Self {
        let bare = model_spec.rsplit(':').next().unwrap_or(model_spec).trim();
        let is_1m = bare.ends_with("[1m]");
        let base = bare.strip_suffix("[1m]").unwrap_or(bare);
        let l = base.to_ascii_lowercase();

        // Native long-context specialists (regardless of [1m] suffix).
        if l.contains("gemini") || l.contains("glm") {
            if l.contains("glm-5") || l.contains("gemini-2.5-pro") || l.contains("gemini-3") {
                return ModelTier::LongContext;
            }
        }

        // Any [1m] variant of a strong/flagship model is a long-context model.
        if is_1m {
            if l.contains("fable") || l.contains("gpt-5.5-pro") || l.contains("gpt-5-pro") {
                return ModelTier::LongContext;
            }
            if l.contains("opus") || l == "gpt-5.5" || l.contains("glm-5") || l.contains("sonnet") {
                return ModelTier::LongContext;
            }
        }

        // Flagship reasoning models.
        if l.contains("fable") || l.contains("gpt-5.5-pro") || l.contains("gpt-5-pro") {
            return ModelTier::Flagship;
        }

        // Strong reasoning (opus-class or equivalent).
        if l.contains("opus-4")
            || l.contains("opus-5")
            || l == "glm-5.2"
            || l.contains("kimi-k2.7")
            || l.contains("kimi-k3")
            || l == "gpt-5.5"
            || l.contains("deepseek-v4")
            || l.contains("deepseek-r2")
        {
            return ModelTier::Strong;
        }

        // Mid-tier.
        if l.contains("sonnet") || l == "gpt-5.4" || l.contains("gpt-5.3-codex") {
            return ModelTier::Mid;
        }

        // Fast/cheap.
        if l.contains("haiku")
            || l.contains("mini")
            || l.contains("nano")
            || l.contains("gpt-5.1")
            || l.contains("gpt-5.2")
            || l.contains("gpt-5.3-chat")
        {
            return ModelTier::Fast;
        }

        ModelTier::Unknown
    }
}

// =========================================================================
// Turn signals & routing decision
// =========================================================================

/// Signals extracted from the current turn that the router uses to decide.
#[derive(Debug, Clone)]
pub struct TurnSignals {
    pub estimated_input_tokens: usize,
    pub is_tool_continuation: bool,
    pub is_first_turn: bool,
}

/// The outcome of evaluating routing rules for a turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoutingDecision {
    NoRouting,
    Route {
        role: String,
        model: String,
        description: String,
    },
}

impl RoutingDecision {
    pub fn model(&self) -> Option<&str> {
        match self {
            RoutingDecision::NoRouting => None,
            RoutingDecision::Route { model, .. } => Some(model.as_str()),
        }
    }

    pub fn label(&self) -> &str {
        match self {
            RoutingDecision::NoRouting => "default",
            RoutingDecision::Route { role, .. } => role.as_str(),
        }
    }
}

// =========================================================================
// Model resolution (single route -> one model)
// =========================================================================

fn resolve_model(route: &ModelRouteConfig, role: &str) -> Option<String> {
    let models = route.effective_models();
    if models.is_empty() {
        return None;
    }
    if models.len() == 1 {
        return Some(models[0].to_string());
    }

    match route.strategy.trim().to_ascii_lowercase().as_str() {
        "round_robin" | "round-robin" | "load_balance" | "load-balance" => {
            let idx = ROUND_ROBIN_COUNTER.fetch_add(1, Ordering::Relaxed);
            Some(models[(idx as usize) % models.len()].to_string())
        }
        "cheapest" | "cheap" | "lowest_cost" | "lowest-cost" => {
            resolve_cheapest(&models).or_else(|| Some(models[0].to_string()))
        }
        "most_credits" | "most-credits" | "most_remaining" | "most-remaining" => {
            resolve_most_credits(&models).or_else(|| Some(models[0].to_string()))
        }
        "balanced" | "smart" | "blended" => {
            resolve_balanced(&models, role).or_else(|| Some(models[0].to_string()))
        }
        _ => Some(models[0].to_string()),
    }
}

// =========================================================================
// Pricing
// =========================================================================

fn estimate_model_cost_micros(model_spec: &str) -> Option<u64> {
    let bare = model_spec.rsplit(':').next().unwrap_or(model_spec).trim();
    let base = bare.strip_suffix("[1m]").unwrap_or(bare);
    if let Some(estimate) = jcode_provider_core::pricing::anthropic_api_pricing(base) {
        return estimate.estimated_reference_cost_micros;
    }
    if let Some(estimate) = jcode_provider_core::pricing::openai_api_pricing(base) {
        return estimate.estimated_reference_cost_micros;
    }
    None
}

fn resolve_cheapest(models: &[&str]) -> Option<String> {
    let mut priced: Vec<(u64, &str)> = models
        .iter()
        .filter_map(|m| estimate_model_cost_micros(m).map(|cost| (cost, *m)))
        .collect();
    if priced.is_empty() {
        return None;
    }
    priced.sort_by_key(|(cost, _)| *cost);
    Some(priced[0].1.to_string())
}

// =========================================================================
// Remaining capacity (credits/usage)
// =========================================================================

fn estimate_remaining_capacity(model_spec: &str) -> Option<f32> {
    let bare = model_spec.rsplit(':').next().unwrap_or(model_spec).trim();
    let base = bare.strip_suffix("[1m]").unwrap_or(bare);
    let lower = base.to_ascii_lowercase();

    if lower.contains("claude")
        || lower.contains("haiku")
        || lower.contains("opus")
        || lower.contains("sonnet")
        || lower.contains("fable")
    {
        return anthropic_remaining_capacity();
    }
    if lower.starts_with("gpt")
        || lower.contains("codex")
        || lower.contains("o1")
        || lower.contains("o3")
        || lower.contains("o4")
    {
        return openai_remaining_capacity();
    }
    spend_based_remaining_capacity(model_spec)
}

fn anthropic_remaining_capacity() -> Option<f32> {
    let usage = crate::usage::get_sync();
    if usage.fetched_at.is_none() {
        return None;
    }
    let binding = usage.five_hour.max(usage.seven_day);
    Some(1.0 - binding)
}

fn openai_remaining_capacity() -> Option<f32> {
    let usage = crate::usage::get_openai_usage_sync();
    if usage.fetched_at.is_none() {
        return None;
    }
    let five_hour = usage
        .five_hour
        .as_ref()
        .map(|w| w.usage_ratio)
        .unwrap_or(0.0);
    let seven_day = usage
        .seven_day
        .as_ref()
        .map(|w| w.usage_ratio)
        .unwrap_or(0.0);
    Some(1.0 - five_hour.max(seven_day))
}

fn spend_based_remaining_capacity(model_spec: &str) -> Option<f32> {
    let provider_key = model_spec.rsplit(':').next().unwrap_or(model_spec);
    let spend = crate::provider_activity::spend_snapshot(provider_key)?;
    let day_used = (spend.day_usd / 10.0).min(0.95);
    Some(1.0 - day_used as f32)
}

fn resolve_most_credits(models: &[&str]) -> Option<String> {
    let mut scored: Vec<(f32, &str)> = models
        .iter()
        .filter_map(|m| estimate_remaining_capacity(m).map(|cap| (cap, *m)))
        .collect();
    if scored.is_empty() {
        return None;
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    Some(scored[0].1.to_string())
}

// =========================================================================
// Fitness for role
// =========================================================================

/// Score how well-suited a model is for a routing role, `[0.0, 1.0]`.
///
/// This incorporates model equivalence classes:
/// - **Reasoning tier**: Fable is flagship, but opus-4.8 / glm-5.2 / kimi-k2.7
///   are strong equivalents. User may prefer opus for guardrails or GLM/Kimi
///   for fewer restrictions.
/// - **Fast tier**: haiku / mini / nano / gpt-5.x (non-pro)
/// - **Long-context tier**: glm-5.2 (1M), gemini-2.5-pro, [1m] variants
fn estimate_fitness_for_role(model_spec: &str, role: &str) -> f32 {
    let tier = ModelTier::from_model(model_spec);
    let bare = model_spec.rsplit(':').next().unwrap_or(model_spec).trim();
    let base = bare.strip_suffix("[1m]").unwrap_or(bare);
    let lower = base.to_ascii_lowercase();

    match role {
        "fast" => match tier {
            ModelTier::Fast => 1.0,
            ModelTier::Mid => 0.6,
            ModelTier::Strong => 0.3,
            ModelTier::Flagship => 0.15,
            ModelTier::LongContext => 0.4, // GLM can do fast but is overkill
            ModelTier::Unknown => 0.5,
        },
        "long_context" => match tier {
            ModelTier::LongContext => 1.0,
            ModelTier::Flagship => 0.6,
            ModelTier::Strong => {
                // Opus and GLM handle long context well via [1m].
                if lower.contains("opus") || lower.contains("glm") {
                    0.8
                } else {
                    0.5
                }
            }
            ModelTier::Mid => 0.4,
            ModelTier::Fast => 0.2,
            ModelTier::Unknown => 0.4,
        },
        // "reasoning" or default
        _ => match tier {
            ModelTier::Flagship => 1.0,
            ModelTier::Strong => 0.9,      // opus-4.8, glm-5.2, kimi-k2.7
            ModelTier::LongContext => 0.7, // GLM is strong reasoning + long ctx
            ModelTier::Mid => 0.5,
            ModelTier::Fast => 0.15,
            ModelTier::Unknown => 0.4,
        },
    }
}

// =========================================================================
// Balanced scoring
// =========================================================================

fn blended_score(model_spec: &str, role: &str) -> f32 {
    let fitness = estimate_fitness_for_role(model_spec, role);
    let capacity = estimate_remaining_capacity(model_spec).unwrap_or(0.5);
    let cost_score = estimate_model_cost_micros(model_spec)
        .map(|cost_micros| {
            let cost_usd = cost_micros as f64 / 1_000_000.0;
            1.0 - (cost_usd / 50.0).min(0.95) as f32
        })
        .unwrap_or(0.5);

    fitness * 0.40 + capacity * 0.35 + cost_score * 0.25
}

fn resolve_balanced(models: &[&str], role: &str) -> Option<String> {
    let scored: Vec<(f32, &str)> = models
        .iter()
        .map(|m| (blended_score(m, role), *m))
        .collect();
    if scored.is_empty() {
        return None;
    }
    let mut best = scored[0];
    for entry in &scored[1..] {
        if entry.0 > best.0 {
            best = *entry;
        }
    }
    Some(best.1.to_string())
}

// =========================================================================
// Auto-discovery
// =========================================================================

/// Discover available models from the logged-in provider's route catalog.
/// Returns model names that are currently available for use.
pub fn discover_available_models() -> Vec<String> {
    let Some(provider) = crate::provider::active_provider_fork() else {
        return Vec::new();
    };
    provider
        .model_routes()
        .into_iter()
        .filter(|route| route.available)
        .map(|route| route.model)
        .collect()
}

/// Build auto-discovered route configs for a given role from available models.
/// Filters discovered models by role-appropriate tiers.
fn auto_route_for_role(available: &[String], role: &str) -> Option<ModelRouteConfig> {
    let candidates: Vec<String> = available
        .iter()
        .filter(|model| {
            let tier = ModelTier::from_model(model);
            match role {
                "fast" => matches!(tier, ModelTier::Fast | ModelTier::Mid),
                "long_context" => {
                    matches!(tier, ModelTier::LongContext)
                        || (matches!(tier, ModelTier::Strong | ModelTier::Flagship)
                            && (model.contains("opus")
                                || model.contains("glm")
                                || model.contains("gemini")))
                }
                "reasoning" => {
                    matches!(
                        tier,
                        ModelTier::Flagship | ModelTier::Strong | ModelTier::LongContext
                    )
                }
                _ => false,
            }
        })
        .cloned()
        .collect();

    if candidates.is_empty() {
        return None;
    }

    let description = match role {
        "fast" => {
            "Good for code search, file triage, summaries, small edits, and low-cost parallel subagents"
        }
        "long_context" => {
            "Good for reading large logs, long documents, repository-scale context gathering"
        }
        "reasoning" => {
            "Good for complex architecture analysis, large refactor planning, cross-file reasoning, and high-risk code review"
        }
        _ => "",
    };

    Some(ModelRouteConfig {
        model: String::new(),
        models: candidates,
        strategy: "balanced".to_string(),
        description: description.to_string(),
    })
}

/// When routing is enabled but no routes are configured, auto-discover
/// available models and build default balanced routes.
pub fn auto_discover_routes() -> std::collections::BTreeMap<String, ModelRouteConfig> {
    let available = discover_available_models();
    if available.is_empty() {
        return std::collections::BTreeMap::new();
    }

    let mut routes = std::collections::BTreeMap::new();
    if let Some(route) = auto_route_for_role(&available, "fast") {
        routes.insert("fast".to_string(), route);
    }
    if let Some(route) = auto_route_for_role(&available, "reasoning") {
        routes.insert("reasoning".to_string(), route);
    }
    if let Some(route) = auto_route_for_role(&available, "long_context") {
        routes.insert("long_context".to_string(), route);
    }
    routes
}

// =========================================================================
// Main evaluation entry point
// =========================================================================

/// Evaluate routing rules and return the decision for this turn.
///
/// Priority order:
/// 1. **long_context** - if estimated tokens exceed the threshold.
/// 2. **fast** - if the turn is a tool-only continuation.
/// 3. **reasoning** - normal clean turns, if configured.
/// 4. **NoRouting** - fall through to default model.
///
/// When `enabled = true` but no routes are configured, auto-discovers routes
/// from available logged-in models.
pub fn evaluate(config: &ModelRoutingConfig, signals: &TurnSignals) -> RoutingDecision {
    if !config.enabled {
        return RoutingDecision::NoRouting;
    }

    // Use configured routes, or auto-discover if empty.
    let routes: std::collections::BTreeMap<String, ModelRouteConfig> = if config.routes.is_empty() {
        auto_discover_routes()
    } else {
        config.routes.clone()
    };

    if routes.is_empty() {
        return RoutingDecision::NoRouting;
    }

    // 1. Long-context check (highest priority).
    if signals.estimated_input_tokens >= config.long_context_threshold
        && config.long_context_threshold > 0
    {
        if let Some(route) = routes.get("long_context") {
            if let Some(model) = resolve_model(route, "long_context") {
                return RoutingDecision::Route {
                    role: "long_context".to_string(),
                    model,
                    description: route.description.clone(),
                };
            }
        }
    }

    // 2. Fast-model check for tool-only continuations.
    if config.route_tool_continuations && signals.is_tool_continuation && !signals.is_first_turn {
        if let Some(route) = routes.get("fast") {
            if let Some(model) = resolve_model(route, "fast") {
                return RoutingDecision::Route {
                    role: "fast".to_string(),
                    model,
                    description: route.description.clone(),
                };
            }
        }
    }

    // 3. Reasoning fallback for ordinary clean turns. Do not route generic
    // reasoning on top of a tool-result continuation, because that can still
    // switch providers and invalidate provider-specific function-call history.
    if !signals.is_tool_continuation
        && let Some(route) = routes.get("reasoning")
        && let Some(model) = resolve_model(route, "reasoning")
    {
        return RoutingDecision::Route {
            role: "reasoning".to_string(),
            model,
            description: route.description.clone(),
        };
    }

    RoutingDecision::NoRouting
}

/// Convert provider-native tool protocol blocks into plain text for a
/// cross-provider handoff.
///
/// Providers disagree about how function calls/results must be replayed. Gemini,
/// for example, requires function responses to line up with function calls in the
/// same provider-native conversation, while OpenAI and Anthropic preserve their
/// own reasoning/tool state. When routing switches providers immediately after a
/// tool call, the harness should carry the information forward without replaying
/// another provider's protocol objects. This function is deliberately lossy only
/// for the outbound request. The saved session history keeps the original rich
/// blocks.
pub fn normalize_tool_transcript_for_provider_handoff(messages: &[Message]) -> Vec<Message> {
    messages
        .iter()
        .filter_map(|message| {
            let content: Vec<ContentBlock> = message
                .content
                .iter()
                .filter_map(provider_neutral_block)
                .collect();
            if content.is_empty() {
                None
            } else {
                Some(Message {
                    role: message.role.clone(),
                    content,
                    timestamp: message.timestamp.clone(),
                    tool_duration_ms: message.tool_duration_ms,
                })
            }
        })
        .collect()
}

fn provider_neutral_block(block: &ContentBlock) -> Option<ContentBlock> {
    match block {
        ContentBlock::Text { .. } | ContentBlock::Image { .. } => Some(block.clone()),
        ContentBlock::ToolUse {
            id, name, input, ..
        } => {
            let input = serde_json::to_string_pretty(input).unwrap_or_else(|_| input.to_string());
            Some(ContentBlock::Text {
                text: format!("[Harness tool call]\nid: {id}\nname: {name}\ninput:\n{input}"),
                cache_control: None,
            })
        }
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => Some(ContentBlock::Text {
            text: format!(
                "[Harness tool result]\ntool_use_id: {tool_use_id}\nstatus: {}\ncontent:\n{content}",
                if is_error.unwrap_or(false) {
                    "error"
                } else {
                    "success"
                }
            ),
            cache_control: None,
        }),
        ContentBlock::Reasoning { .. }
        | ContentBlock::ReasoningTrace { .. }
        | ContentBlock::AnthropicThinking { .. }
        | ContentBlock::OpenAIReasoning { .. }
        | ContentBlock::OpenAICompaction { .. } => None,
    }
}

/// Check whether a route's model differs from the current session model.
pub fn route_changes_model(route: &ModelRouteConfig, current: &str) -> bool {
    let models = route.effective_models();
    if models.is_empty() {
        return false;
    }
    models.iter().any(|m| *m != current)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jcode_message_types::Role;
    use serde_json::json;
    use std::collections::BTreeMap;

    fn make_config() -> ModelRoutingConfig {
        let mut routes = BTreeMap::new();
        routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: "gpt-5.5".to_string(),
                ..Default::default()
            },
        );
        routes.insert(
            "long_context".to_string(),
            ModelRouteConfig {
                model: "gemini-2.5-pro".to_string(),
                ..Default::default()
            },
        );
        routes.insert(
            "reasoning".to_string(),
            ModelRouteConfig {
                model: "claude-opus-4-8".to_string(),
                ..Default::default()
            },
        );
        ModelRoutingConfig {
            enabled: true,
            long_context_threshold: 200_000,
            route_tool_continuations: true,
            routes,
        }
    }

    // --- Basic routing tests ---

    #[test]
    fn disabled_config_returns_no_routing() {
        let mut config = make_config();
        config.enabled = false;
        let signals = TurnSignals {
            estimated_input_tokens: 500_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals), RoutingDecision::NoRouting);
    }

    #[test]
    fn empty_routes_returns_no_routing() {
        let config = ModelRoutingConfig {
            enabled: true,
            ..Default::default()
        };
        // Without auto-discovery (no provider registered in test), returns None.
        let signals = TurnSignals {
            estimated_input_tokens: 500_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals), RoutingDecision::NoRouting);
    }

    #[test]
    fn long_context_triggers_above_threshold() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 250_000,
            is_tool_continuation: false,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        assert_eq!(decision.model(), Some("gemini-2.5-pro"));
    }

    #[test]
    fn long_context_does_not_trigger_below_threshold() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 100_000,
            is_tool_continuation: false,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        assert_eq!(decision.label(), "reasoning");
        assert_eq!(decision.model(), Some("claude-opus-4-8"));
    }

    #[test]
    fn tool_continuation_triggers_fast() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals).model(), Some("gpt-5.5"));
    }

    #[test]
    fn tool_continuation_ignored_on_first_turn() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: true,
        };
        assert_eq!(evaluate(&config, &signals), RoutingDecision::NoRouting);
    }

    #[test]
    fn long_context_overrides_tool_continuation() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 300_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        match decision {
            RoutingDecision::Route { role, .. } => assert_eq!(role, "long_context"),
            _ => panic!("Expected long_context route"),
        }
    }

    #[test]
    fn normal_turn_routes_to_reasoning() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 50_000,
            is_tool_continuation: false,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        assert_eq!(decision.label(), "reasoning");
        assert_eq!(decision.model(), Some("claude-opus-4-8"));
    }

    #[test]
    fn zero_threshold_disables_long_context() {
        let mut config = make_config();
        config.long_context_threshold = 0;
        let signals = TurnSignals {
            estimated_input_tokens: 999_999_999,
            is_tool_continuation: false,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        assert_eq!(decision.label(), "reasoning");
        assert_eq!(decision.model(), Some("claude-opus-4-8"));
    }

    #[test]
    fn tool_continuation_allows_cross_provider_fast_candidates() {
        let mut config = make_config();
        config.routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: String::new(),
                models: vec!["gemini-3-flash".to_string(), "gpt-5.4-mini".to_string()],
                strategy: "first".to_string(),
                description: String::new(),
            },
        );
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        assert_eq!(decision.label(), "fast");
        assert_eq!(decision.model(), Some("gemini-3-flash"));
    }

    #[test]
    fn tool_continuation_can_route_to_only_cross_provider_candidate() {
        let mut config = make_config();
        config.routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: String::new(),
                models: vec!["gemini-3-flash".to_string(), "claude-haiku-4-5".to_string()],
                strategy: "first".to_string(),
                description: String::new(),
            },
        );
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        assert_eq!(decision.label(), "fast");
        assert_eq!(decision.model(), Some("gemini-3-flash"));
    }

    // --- Multi-model strategy tests ---

    #[test]
    fn models_list_takes_precedence_over_single_model() {
        let mut config = make_config();
        config.routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: "should-not-be-used".to_string(),
                models: vec!["gpt-5.5".to_string(), "gpt-5.4".to_string()],
                strategy: "first".to_string(),
                description: String::new(),
            },
        );
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals).model(), Some("gpt-5.5"));
    }

    #[test]
    fn cheapest_strategy_picks_lowest_cost() {
        let mut config = make_config();
        config.routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: String::new(),
                models: vec!["gpt-5.5".to_string(), "gpt-5.4-mini".to_string()],
                strategy: "cheapest".to_string(),
                description: String::new(),
            },
        );
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals).model(), Some("gpt-5.4-mini"));
    }

    #[test]
    fn round_robin_strategy_cycles() {
        ROUND_ROBIN_COUNTER.store(0, Ordering::Relaxed);
        let mut config = make_config();
        config.routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: String::new(),
                models: vec![
                    "gpt-5.5".to_string(),
                    "gpt-5.4".to_string(),
                    "gpt-5.4-mini".to_string(),
                ],
                strategy: "round_robin".to_string(),
                description: String::new(),
            },
        );
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals).model(), Some("gpt-5.5"));
        assert_eq!(evaluate(&config, &signals).model(), Some("gpt-5.4"));
        assert_eq!(evaluate(&config, &signals).model(), Some("gpt-5.4-mini"));
        assert_eq!(evaluate(&config, &signals).model(), Some("gpt-5.5"));
    }

    #[test]
    fn cheapest_strategy_falls_back_to_first_when_no_pricing() {
        let mut config = make_config();
        config.routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: String::new(),
                models: vec!["unknown-x".to_string(), "unknown-y".to_string()],
                strategy: "cheapest".to_string(),
                description: String::new(),
            },
        );
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals).model(), Some("unknown-x"));
    }

    // --- Balanced strategy tests ---

    #[test]
    fn balanced_prefers_fit_model_for_fast_role() {
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec![
                "claude-opus-4-8".to_string(),
                "claude-haiku-4-5".to_string(),
            ],
            strategy: "balanced".to_string(),
            description: String::new(),
        };
        assert_eq!(resolve_model(&route, "fast").unwrap(), "claude-haiku-4-5");
    }

    #[test]
    fn balanced_prefers_flagship_for_reasoning_role() {
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec![
                "claude-haiku-4-5".to_string(),
                "claude-opus-4-8".to_string(),
            ],
            strategy: "balanced".to_string(),
            description: String::new(),
        };
        assert_eq!(
            resolve_model(&route, "reasoning").unwrap(),
            "claude-opus-4-8"
        );
    }

    #[test]
    fn balanced_prefers_glm_for_long_context() {
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec!["claude-sonnet-4-6".to_string(), "glm-5.2".to_string()],
            strategy: "balanced".to_string(),
            description: String::new(),
        };
        assert_eq!(resolve_model(&route, "long_context").unwrap(), "glm-5.2");
    }

    // --- Model tier classification tests ---

    #[test]
    fn fable_is_flagship() {
        assert_eq!(ModelTier::from_model("claude-fable-5"), ModelTier::Flagship);
    }

    #[test]
    fn opus_4_8_is_strong() {
        assert_eq!(ModelTier::from_model("claude-opus-4-8"), ModelTier::Strong);
    }

    #[test]
    fn glm_5_2_is_long_context() {
        assert_eq!(ModelTier::from_model("glm-5.2"), ModelTier::LongContext);
    }

    #[test]
    fn kimi_k27_code_is_strong() {
        assert_eq!(ModelTier::from_model("kimi-k2.7-code"), ModelTier::Strong);
    }

    #[test]
    fn haiku_is_fast() {
        assert_eq!(ModelTier::from_model("claude-haiku-4-5"), ModelTier::Fast);
    }

    #[test]
    fn sonnet_is_mid() {
        assert_eq!(ModelTier::from_model("claude-sonnet-4-6"), ModelTier::Mid);
    }

    #[test]
    fn gpt55_is_strong() {
        assert_eq!(ModelTier::from_model("gpt-5.5"), ModelTier::Strong);
    }

    #[test]
    fn gpt54_mini_is_fast() {
        assert_eq!(ModelTier::from_model("gpt-5.4-mini"), ModelTier::Fast);
    }

    #[test]
    fn gemini_25_pro_is_long_context() {
        assert_eq!(
            ModelTier::from_model("gemini-2.5-pro"),
            ModelTier::LongContext
        );
    }

    #[test]
    fn opus_1m_is_long_context() {
        assert_eq!(
            ModelTier::from_model("claude-opus-4-8[1m]"),
            ModelTier::LongContext
        );
    }

    // --- Equivalence class tests ---

    #[test]
    fn opus_and_glm_score_similarly_for_reasoning() {
        // Both are strong reasoning; GLM is LongContext tier (which maps to 0.7
        // for reasoning), opus-4-8 is Strong (0.9). Without usage data, opus
        // wins on pure fitness. But balanced should keep them close.
        let opus_fitness = estimate_fitness_for_role("claude-opus-4-8", "reasoning");
        let glm_fitness = estimate_fitness_for_role("glm-5.2", "reasoning");
        // Opus should score higher but GLM should be competitive.
        assert!(opus_fitness > glm_fitness);
        assert!(glm_fitness >= 0.7); // not heavily penalized
    }

    #[test]
    fn balanced_reasoning_picks_opus_over_haiku() {
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec![
                "claude-haiku-4-5".to_string(),
                "claude-opus-4-8".to_string(),
            ],
            strategy: "balanced".to_string(),
            description: String::new(),
        };
        assert_eq!(
            resolve_model(&route, "reasoning").unwrap(),
            "claude-opus-4-8"
        );
    }

    // --- Auto-discovery tests ---

    #[test]
    fn auto_route_for_role_filters_by_tier() {
        let available = vec![
            "claude-fable-5".to_string(),
            "claude-opus-4-8".to_string(),
            "claude-haiku-4-5".to_string(),
            "gpt-5.4-mini".to_string(),
            "glm-5.2".to_string(),
        ];
        let fast_route = auto_route_for_role(&available, "fast").unwrap();
        assert!(fast_route.models.contains(&"claude-haiku-4-5".to_string()));
        assert!(fast_route.models.contains(&"gpt-5.4-mini".to_string()));
        assert!(!fast_route.models.contains(&"claude-fable-5".to_string()));

        let reasoning_route = auto_route_for_role(&available, "reasoning").unwrap();
        assert!(
            reasoning_route
                .models
                .contains(&"claude-fable-5".to_string())
        );
        assert!(
            reasoning_route
                .models
                .contains(&"claude-opus-4-8".to_string())
        );
        assert!(reasoning_route.models.contains(&"glm-5.2".to_string()));
        assert!(!reasoning_route.models.contains(&"gpt-5.4-mini".to_string()));
    }

    #[test]
    fn auto_route_returns_none_when_no_candidates() {
        let available = vec!["unknown-model".to_string()];
        assert!(auto_route_for_role(&available, "fast").is_none());
    }

    #[test]
    fn auto_route_uses_balanced_strategy() {
        let available = vec!["claude-haiku-4-5".to_string(), "gpt-5.4-mini".to_string()];
        let route = auto_route_for_role(&available, "fast").unwrap();
        assert_eq!(route.strategy, "balanced");
    }

    // --- Utility tests ---

    #[test]
    fn effective_models_prefers_list() {
        let route = ModelRouteConfig {
            model: "single".to_string(),
            models: vec!["a".to_string(), "b".to_string()],
            ..Default::default()
        };
        assert_eq!(route.effective_models(), vec!["a", "b"]);
    }

    #[test]
    fn effective_models_falls_back_to_single() {
        let route = ModelRouteConfig {
            model: "single".to_string(),
            ..Default::default()
        };
        assert_eq!(route.effective_models(), vec!["single"]);
    }

    #[test]
    fn route_changes_model_detects_difference() {
        let route = ModelRouteConfig {
            model: "gpt-5.5".to_string(),
            ..Default::default()
        };
        assert!(route_changes_model(&route, "claude-opus-4-8"));
        assert!(!route_changes_model(&route, "gpt-5.5"));
    }

    #[test]
    fn provider_handoff_normalizes_tool_protocol_blocks_to_text() {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolUse {
                    id: "call_1".to_string(),
                    name: "read".to_string(),
                    input: json!({"file_path":"README.md"}),
                    thought_signature: Some("gemini-signature".to_string()),
                }],
                timestamp: None,
                tool_duration_ms: None,
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "call_1".to_string(),
                    content: "ok".to_string(),
                    is_error: None,
                }],
                timestamp: None,
                tool_duration_ms: Some(12),
            },
        ];

        let normalized = normalize_tool_transcript_for_provider_handoff(&messages);
        assert_eq!(normalized.len(), 2);
        assert!(matches!(
            normalized[0].content[0],
            ContentBlock::Text { .. }
        ));
        assert!(matches!(
            normalized[1].content[0],
            ContentBlock::Text { .. }
        ));

        let rendered = normalized
            .iter()
            .flat_map(|message| &message.content)
            .filter_map(|block| match block {
                ContentBlock::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(rendered.contains("[Harness tool call]"));
        assert!(rendered.contains("name: read"));
        assert!(rendered.contains("[Harness tool result]"));
        assert!(rendered.contains("status: success"));
        assert!(rendered.contains("ok"));
    }
}
