//! Task-based model routing.
//!
//! When enabled via `[provider.model_routing]`, this module evaluates the
//! current turn's signals (estimated input size, whether the turn is a
//! tool-only continuation) and selects the most appropriate model from the
//! user's configured routes.
//!
//! Routes can specify a single `model` or a list of `models` with a selection
//! strategy (`"first"`, `"cheapest"`, `"round_robin"`).
//!
//! The router returns a [`RoutingDecision`] that the caller uses to
//! temporarily switch the active model for a single completion call, then
//! restore the original model afterwards.

use crate::config::{ModelRouteConfig, ModelRoutingConfig};
use std::sync::atomic::{AtomicU64, Ordering};

/// Per-role round-robin counters for `strategy = "round_robin"`.
/// Keyed by route role name (e.g. `"fast"`, `"long_context"`).
static ROUND_ROBIN_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Signals extracted from the current turn that the router uses to decide.
#[derive(Debug, Clone)]
pub struct TurnSignals {
    /// Estimated input token count (chars / 4 heuristic).
    pub estimated_input_tokens: usize,
    /// True when the last message in the conversation is a tool result and the
    /// model is being asked to continue (not a fresh user prompt).
    pub is_tool_continuation: bool,
    /// True when this is the very first turn of the session (initial user
    /// prompt). First turns are never downgraded to the fast route.
    pub is_first_turn: bool,
}

/// The outcome of evaluating routing rules for a turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoutingDecision {
    /// No routing applies. Use the session's normal model.
    NoRouting,
    /// Switch to this model for this turn.
    Route {
        /// Role label that matched (e.g. `"fast"`, `"long_context"`,
        /// `"reasoning"`).
        role: String,
        /// Model spec to switch to.
        model: String,
        /// Human-readable description from the route config.
        description: String,
    },
}

impl RoutingDecision {
    /// Returns the model spec to use, or `None` when no routing applies.
    pub fn model(&self) -> Option<&str> {
        match self {
            RoutingDecision::NoRouting => None,
            RoutingDecision::Route { model, .. } => Some(model.as_str()),
        }
    }

    /// Short label for logging / status display.
    pub fn label(&self) -> &str {
        match self {
            RoutingDecision::NoRouting => "default",
            RoutingDecision::Route { role, .. } => role.as_str(),
        }
    }
}

/// Resolve which concrete model to use from a route, applying its strategy.
///
/// Strategies:
/// - `"first"`: Always pick the first model in the list (default).
/// - `"cheapest"`: Sort by estimated per-call cost (from jcode's pricing
///   tables), pick the cheapest. Falls back to `"first"` when no pricing data
///   is available for any model.
/// - `"round_robin"`: Cycle through models across successive calls. Uses a
///   global atomic counter shared across all sessions.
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
            let picked = models[(idx as usize) % models.len()];
            Some(picked.to_string())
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
        // "first" and any unrecognized strategy.
        _ => Some(models[0].to_string()),
    }
}

/// Estimate the per-call cost of a model in micros, using jcode's pricing
/// tables. Returns `None` when no pricing data is available.
fn estimate_model_cost_micros(model_spec: &str) -> Option<u64> {
    // Strip provider prefix (e.g. "openai-api:gpt-5.5" -> "gpt-5.5") and
    // long-context suffix for pricing lookup.
    let bare = model_spec
        .rsplit(':')
        .next()
        .unwrap_or(model_spec)
        .trim();
    let base = bare.strip_suffix("[1m]").unwrap_or(bare);

    // Try Anthropic API pricing.
    if let Some(estimate) = jcode_provider_core::pricing::anthropic_api_pricing(base) {
        return estimate.estimated_reference_cost_micros;
    }
    // Try OpenAI API pricing.
    if let Some(estimate) = jcode_provider_core::pricing::openai_api_pricing(base) {
        return estimate.estimated_reference_cost_micros;
    }
    None
}

/// Sort models by estimated cost and return the cheapest.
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

/// Estimate remaining capacity for the provider that serves a model spec.
///
/// Returns a score in `[0.0, 1.0]` where **higher = more remaining capacity**.
/// Uses cached subscription utilization ratios when available (lower utilization
/// = more credits remaining). Falls back to `None` when no data exists, in
/// which case the caller should treat all models as equally viable.
///
/// - Anthropic (Claude) models: uses the five-hour and seven-day utilization.
/// - OpenAI models: uses the OpenAI usage windows.
/// - Other providers (API key-based): falls back to local spend as an inverse
///   signal (less spend = more assumed remaining). No data returns `None`.
fn estimate_remaining_capacity(model_spec: &str) -> Option<f32> {
    let bare = model_spec
        .rsplit(':')
        .next()
        .unwrap_or(model_spec)
        .trim();
    let base = bare.strip_suffix("[1m]").unwrap_or(bare);
    let lower = base.to_ascii_lowercase();

    // Anthropic / Claude models.
    if lower.contains("claude") || lower.contains("haiku") || lower.contains("opus")
        || lower.contains("sonnet") || lower.contains("fable")
    {
        return anthropic_remaining_capacity();
    }
    // OpenAI / GPT models.
    if lower.starts_with("gpt") || lower.contains("codex") || lower.contains("o1")
        || lower.contains("o3") || lower.contains("o4")
    {
        return openai_remaining_capacity();
    }
    // Fall back to local spend inversion for API-key providers.
    spend_based_remaining_capacity(model_spec)
}

/// Get Anthropic remaining capacity from cached usage data.
fn anthropic_remaining_capacity() -> Option<f32> {
    let usage = crate::usage::get_sync();
    // No data has ever been fetched: cannot score.
    if usage.fetched_at.is_none() {
        return None;
    }
    // Take the max of five_hour and seven_day utilization (the binding
    // constraint), then invert: 1.0 - utilization = remaining fraction.
    let binding = usage.five_hour.max(usage.seven_day);
    Some(1.0 - binding)
}

/// Get OpenAI remaining capacity from cached usage data.
fn openai_remaining_capacity() -> Option<f32> {
    let usage = crate::usage::get_openai_usage_sync();
    if usage.fetched_at.is_none() {
        return None;
    }
    let five_hour = usage.five_hour.as_ref().map(|w| w.usage_ratio).unwrap_or(0.0);
    let seven_day = usage.seven_day.as_ref().map(|w| w.usage_ratio).unwrap_or(0.0);
    let binding = five_hour.max(seven_day);
    Some(1.0 - binding)
}

/// Estimate remaining capacity for API-key providers from local spend.
/// Less spend = more assumed remaining. Returns `None` when no spend data.
fn spend_based_remaining_capacity(model_spec: &str) -> Option<f32> {
    // Derive the provider activity source key from the model spec.
    // The key format is the provider label or profile name.
    let provider_key = model_spec.rsplit(':').next().unwrap_or(model_spec);
    let spend = crate::provider_activity::spend_snapshot(provider_key)?;
    // Convert day spend to a 0..1 "used" fraction. We use a soft saturation:
    // $5/day maps to ~0.5 used, $10+ maps to ~0.9+. This is a heuristic.
    let day_used = (spend.day_usd / 10.0).min(0.95);
    Some(1.0 - day_used as f32)
}

/// Sort models by remaining capacity (highest first) and return the one with
/// the most remaining credits.
fn resolve_most_credits(models: &[&str]) -> Option<String> {
    let mut scored: Vec<(f32, &str)> = models
        .iter()
        .filter_map(|m| estimate_remaining_capacity(m).map(|cap| (cap, *m)))
        .collect();
    if scored.is_empty() {
        return None;
    }
    // Sort descending by capacity (most remaining first).
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    Some(scored[0].1.to_string())
}

/// Estimate how well-suited a model is for a given routing role, in `[0.0, 1.0]`.
///
/// Higher = better fit. This is a heuristic that maps model families to roles:
/// - `"fast"`: small/cheap models score highest (haiku, mini, nano, gpt-5.1-5.3)
/// - `"long_context"`: models with known large context score highest
/// - `"reasoning"` or default: flagship models score highest (opus, gpt-5.5, fable)
fn estimate_fitness_for_role(model_spec: &str, role: &str) -> f32 {
    let bare = model_spec
        .rsplit(':')
        .next()
        .unwrap_or(model_spec)
        .trim();
    let base = bare.strip_suffix("[1m]").unwrap_or(bare);
    let lower = base.to_ascii_lowercase();

    match role {
        "fast" => {
            // Prefer small/cheap models for fast tasks.
            if lower.contains("mini") || lower.contains("nano") || lower.contains("haiku") {
                return 1.0;
            }
            if lower.contains("5.1") || lower.contains("5.2") || lower.contains("5.3") {
                return 0.8;
            }
            if lower.contains("5.4") && !lower.contains("pro") {
                return 0.7;
            }
            0.3 // flagship models are overkill for fast tasks
        }
        "long_context" => {
            // Models known to support large context.
            if lower.contains("gemini") || lower.contains("glm") {
                return 1.0;
            }
            if lower.ends_with("[1m]") || base != bare {
                return 1.0;
            }
            if lower.contains("opus") || lower.contains("fable") || lower.contains("gpt-5.5") {
                return 0.7;
            }
            0.4
        }
        // "reasoning" or any unknown role: prefer flagship models.
        _ => {
            if lower.contains("opus") || lower.contains("fable") || lower.contains("gpt-5.5") {
                return 1.0;
            }
            if lower.contains("sonnet") || lower.contains("gpt-5.4") {
                return 0.7;
            }
            if lower.contains("haiku") || lower.contains("mini") || lower.contains("nano") {
                return 0.2;
            }
            0.5 // unknown models get neutral fitness
        }
    }
}

/// Blended score combining cost, remaining capacity, and role fitness.
///
/// Returns a composite score in `[0.0, 1.0]` where **higher = better choice**.
/// Weights:
/// - 40% fitness for role (is this model good at the task?)
/// - 35% remaining capacity (will this provider have headroom?)
/// - 25% inverse cost (is this model cheap?)
///
/// When a signal is unavailable (no pricing, no usage data), it gets a neutral
/// 0.5 score so it neither helps nor hurts.
fn blended_score(model_spec: &str, role: &str) -> f32 {
    let fitness = estimate_fitness_for_role(model_spec, role);

    let capacity = estimate_remaining_capacity(model_spec).unwrap_or(0.5);

    let cost_score = estimate_model_cost_micros(model_spec)
        // Cheaper = higher score. Map cost to [0, 1] with $50/reference-call
        // as the saturation ceiling.
        .map(|cost_micros| {
            let cost_usd = cost_micros as f64 / 1_000_000.0;
            1.0 - (cost_usd / 50.0).min(0.95) as f32
        })
        .unwrap_or(0.5);

    fitness * 0.40 + capacity * 0.35 + cost_score * 0.25
}

/// Resolve which model to use by picking the highest blended score.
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

/// Evaluate routing rules and return the decision for this turn.
///
/// Priority order (first match wins):
/// 1. **long_context** - if estimated tokens exceed the threshold.
/// 2. **fast** - if the turn is a tool-only continuation and the option is on.
/// 3. **NoRouting** - fall through to the session's default model.
///
/// The `reasoning` route is the implicit default: when no other route matches,
/// the session's configured default model is used (which the user is expected
/// to set to their strongest reasoning model).
pub fn evaluate(config: &ModelRoutingConfig, signals: &TurnSignals) -> RoutingDecision {
    if !config.enabled || config.routes.is_empty() {
        return RoutingDecision::NoRouting;
    }

    // 1. Long-context check (highest priority).
    if signals.estimated_input_tokens >= config.long_context_threshold
        && config.long_context_threshold > 0
    {
        if let Some(route) = config.routes.get("long_context") {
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
    if config.route_tool_continuations
        && signals.is_tool_continuation
        && !signals.is_first_turn
    {
        if let Some(route) = config.routes.get("fast") {
            if let Some(model) = resolve_model(route, "fast") {
                return RoutingDecision::Route {
                    role: "fast".to_string(),
                    model,
                    description: route.description.clone(),
                };
            }
        }
    }

    // 3. Fall through: use the session's default model (reasoning route is
    //    implicit - it's whatever the user set as default_model).
    RoutingDecision::NoRouting
}

/// Check whether a route's model differs from the current session model.
/// Returns `true` only when the route has at least one model and the selected
/// model differs from `current`.
pub fn route_changes_model(route: &ModelRouteConfig, current: &str) -> bool {
    let models = route.effective_models();
    if models.is_empty() {
        return false;
    }
    // For multi-model routes, any selected model that differs counts.
    models.iter().any(|m| *m != current)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn make_config() -> ModelRoutingConfig {
        let mut routes = BTreeMap::new();
        routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: "gpt-5.5".to_string(),
                models: Vec::new(),
                strategy: "first".to_string(),
                description: "Good for code search, file triage".to_string(),
            },
        );
        routes.insert(
            "long_context".to_string(),
            ModelRouteConfig {
                model: "gemini-2.5-pro".to_string(),
                models: Vec::new(),
                strategy: "first".to_string(),
                description: "Good for large logs and documents".to_string(),
            },
        );
        routes.insert(
            "reasoning".to_string(),
            ModelRouteConfig {
                model: "claude-opus-4-8".to_string(),
                models: Vec::new(),
                strategy: "first".to_string(),
                description: "Good for complex analysis".to_string(),
            },
        );
        ModelRoutingConfig {
            enabled: true,
            long_context_threshold: 200_000,
            route_tool_continuations: true,
            routes,
        }
    }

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
        match decision {
            RoutingDecision::Route { role, model, .. } => {
                assert_eq!(role, "long_context");
                assert_eq!(model, "gemini-2.5-pro");
            }
            _ => panic!("Expected long_context route"),
        }
    }

    #[test]
    fn long_context_does_not_trigger_below_threshold() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 100_000,
            is_tool_continuation: false,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals), RoutingDecision::NoRouting);
    }

    #[test]
    fn tool_continuation_triggers_fast() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        match decision {
            RoutingDecision::Route { role, model, .. } => {
                assert_eq!(role, "fast");
                assert_eq!(model, "gpt-5.5");
            }
            _ => panic!("Expected fast route"),
        }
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
            RoutingDecision::Route { role, .. } => {
                assert_eq!(role, "long_context");
            }
            _ => panic!("Expected long_context route"),
        }
    }

    #[test]
    fn normal_turn_returns_no_routing() {
        let config = make_config();
        let signals = TurnSignals {
            estimated_input_tokens: 50_000,
            is_tool_continuation: false,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals), RoutingDecision::NoRouting);
    }

    #[test]
    fn route_changes_model_detects_difference() {
        let route = ModelRouteConfig {
            model: "gpt-5.5".to_string(),
            ..Default::default()
        };
        assert!(route_changes_model(&route, "claude-opus-4-8"));
        assert!(!route_changes_model(&route, "gpt-5.5"));
        assert!(!route_changes_model(
            &ModelRouteConfig {
                model: String::new(),
                ..Default::default()
            },
            "anything"
        ));
    }

    #[test]
    fn disabled_tool_continuation_routing_still_allows_long_context() {
        let mut config = make_config();
        config.route_tool_continuations = false;
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        assert_eq!(evaluate(&config, &signals), RoutingDecision::NoRouting);

        let signals_large = TurnSignals {
            estimated_input_tokens: 300_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals_large);
        assert!(matches!(decision, RoutingDecision::Route { .. }));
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
        assert_eq!(evaluate(&config, &signals), RoutingDecision::NoRouting);
    }

    // ---- Multi-model strategy tests ----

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
        let decision = evaluate(&config, &signals);
        match decision {
            RoutingDecision::Route { model, .. } => {
                assert_eq!(model, "gpt-5.5"); // first in list
            }
            _ => panic!("Expected fast route"),
        }
    }

    #[test]
    fn cheapest_strategy_picks_lowest_cost() {
        let mut config = make_config();
        // gpt-5.4-mini ($0.75/$4.50) is cheaper than gpt-5.5 ($5/$30).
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
        let decision = evaluate(&config, &signals);
        match decision {
            RoutingDecision::Route { model, .. } => {
                assert_eq!(model, "gpt-5.4-mini");
            }
            _ => panic!("Expected fast route"),
        }
    }

    #[test]
    fn cheapest_strategy_falls_back_to_first_when_no_pricing() {
        let mut config = make_config();
        config.routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: String::new(),
                models: vec![
                    "unknown-model-x".to_string(),
                    "another-unknown".to_string(),
                ],
                strategy: "cheapest".to_string(),
                description: String::new(),
            },
        );
        let signals = TurnSignals {
            estimated_input_tokens: 10_000,
            is_tool_continuation: true,
            is_first_turn: false,
        };
        let decision = evaluate(&config, &signals);
        match decision {
            RoutingDecision::Route { model, .. } => {
                assert_eq!(model, "unknown-model-x"); // falls back to first
            }
            _ => panic!("Expected fast route"),
        }
    }

    #[test]
    fn round_robin_strategy_cycles() {
        // Reset counter for deterministic test.
        ROUND_ROBIN_COUNTER.store(0, Ordering::Relaxed);

        let mut config = make_config();
        config.routes.insert(
            "fast".to_string(),
            ModelRouteConfig {
                model: String::new(),
                models: vec![
                    "model-a".to_string(),
                    "model-b".to_string(),
                    "model-c".to_string(),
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

        // First call should pick index 0, second index 1, third index 2,
        // fourth wraps to index 0.
        let d1 = evaluate(&config, &signals);
        let d2 = evaluate(&config, &signals);
        let d3 = evaluate(&config, &signals);
        let d4 = evaluate(&config, &signals);

        assert_eq!(d1.model(), Some("model-a"));
        assert_eq!(d2.model(), Some("model-b"));
        assert_eq!(d3.model(), Some("model-c"));
        assert_eq!(d4.model(), Some("model-a"));
    }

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
            models: Vec::new(),
            ..Default::default()
        };
        assert_eq!(route.effective_models(), vec!["single"]);
    }

    #[test]
    fn effective_models_empty_when_both_unset() {
        let route = ModelRouteConfig::default();
        assert!(route.effective_models().is_empty());
    }

    #[test]
    fn cheapest_with_anthropic_models() {
        // claude-haiku-4-5 ($1/$5) is cheaper than claude-opus-4-8 ($5/$25).
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec!["claude-opus-4-8".to_string(), "claude-haiku-4-5".to_string()],
            strategy: "cheapest".to_string(),
            description: String::new(),
        };
        let model = resolve_model(&route, "fast").unwrap();
        assert_eq!(model, "claude-haiku-4-5");
    }

    #[test]
    fn cheapest_with_mixed_providers() {
        // gpt-5.4-nano ($0.2/$1.25) is cheaper than claude-haiku-4-5 ($1/$5).
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec![
                "claude-haiku-4-5".to_string(),
                "gpt-5.4-nano".to_string(),
            ],
            strategy: "cheapest".to_string(),
            description: String::new(),
        };
        let model = resolve_model(&route, "fast").unwrap();
        assert_eq!(model, "gpt-5.4-nano");
    }

    #[test]
    fn most_credits_falls_back_to_first_without_usage_data() {
        // Without any usage data loaded, most_credits should fall back to first.
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec!["gpt-5.5".to_string(), "claude-opus-4-8".to_string()],
            strategy: "most_credits".to_string(),
            description: String::new(),
        };
        let model = resolve_model(&route, "fast").unwrap();
        // Without usage data, falls back to first model.
        assert_eq!(model, "gpt-5.5");
    }

    #[test]
    fn most_credits_strategy_alias_works() {
        // Verify the alias is accepted without panicking.
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec!["model-a".to_string()],
            strategy: "most-remaining".to_string(),
            description: String::new(),
        };
        let model = resolve_model(&route, "fast").unwrap();
        assert_eq!(model, "model-a");
    }

    #[test]
    fn balanced_strategy_prefers_fit_model_for_fast_role() {
        // For the "fast" role, claude-haiku-4-5 (fitness=1.0, cheap) should
        // beat claude-opus-4-8 (fitness=0.3, expensive) even without usage data.
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec![
                "claude-opus-4-8".to_string(),
                "claude-haiku-4-5".to_string(),
            ],
            strategy: "balanced".to_string(),
            description: String::new(),
        };
        let model = resolve_model(&route, "fast").unwrap();
        assert_eq!(model, "claude-haiku-4-5");
    }

    #[test]
    fn balanced_strategy_prefers_flagship_for_reasoning_role() {
        // For the "reasoning" role, opus (fitness=1.0) should beat haiku
        // (fitness=0.2) even though haiku is cheaper.
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec![
                "claude-haiku-4-5".to_string(),
                "claude-opus-4-8".to_string(),
            ],
            strategy: "balanced".to_string(),
            description: String::new(),
        };
        let model = resolve_model(&route, "reasoning").unwrap();
        assert_eq!(model, "claude-opus-4-8");
    }

    #[test]
    fn balanced_strategy_prefers_long_context_models_for_that_role() {
        // For long_context, GLM (fitness=1.0) should beat claude-sonnet
        // (fitness=0.4).
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec![
                "claude-sonnet-4-6".to_string(),
                "glm-5.2".to_string(),
            ],
            strategy: "balanced".to_string(),
            description: String::new(),
        };
        let model = resolve_model(&route, "long_context").unwrap();
        assert_eq!(model, "glm-5.2");
    }

    #[test]
    fn balanced_strategy_handles_unknown_models() {
        // Unknown models get neutral fitness; balanced should still work.
        let route = ModelRouteConfig {
            model: String::new(),
            models: vec!["unknown-model-x".to_string()],
            strategy: "balanced".to_string(),
            description: String::new(),
        };
        let model = resolve_model(&route, "fast").unwrap();
        assert_eq!(model, "unknown-model-x");
    }
}
