//! Task-based model routing.
//!
//! When enabled via `[provider.model_routing]`, this module evaluates the
//! current turn's signals (estimated input size, whether the turn is a
//! tool-only continuation) and selects the most appropriate model from the
//! user's configured routes.
//!
//! The router returns a [`RoutingDecision`] that the caller uses to
//! temporarily switch the active model for a single completion call, then
//! restore the original model afterwards.

use crate::config::{ModelRouteConfig, ModelRoutingConfig};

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
            return RoutingDecision::Route {
                role: "long_context".to_string(),
                model: route.model.clone(),
                description: route.description.clone(),
            };
        }
    }

    // 2. Fast-model check for tool-only continuations.
    if config.route_tool_continuations
        && signals.is_tool_continuation
        && !signals.is_first_turn
    {
        if let Some(route) = config.routes.get("fast") {
            return RoutingDecision::Route {
                role: "fast".to_string(),
                model: route.model.clone(),
                description: route.description.clone(),
            };
        }
    }

    // 3. Fall through: use the session's default model (reasoning route is
    //    implicit - it's whatever the user set as default_model).
    RoutingDecision::NoRouting
}

/// Check whether a route's model differs from the current session model.
/// Returns `true` only when the route model is set and differs from `current`.
pub fn route_changes_model(route: &ModelRouteConfig, current: &str) -> bool {
    !route.model.is_empty() && route.model != current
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
                description: "Good for code search, file triage".to_string(),
            },
        );
        routes.insert(
            "long_context".to_string(),
            ModelRouteConfig {
                model: "gemini-2.5-pro".to_string(),
                description: "Good for large logs and documents".to_string(),
            },
        );
        routes.insert(
            "reasoning".to_string(),
            ModelRouteConfig {
                model: "claude-opus-4-8".to_string(),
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
            description: String::new(),
        };
        assert!(route_changes_model(&route, "claude-opus-4-8"));
        assert!(!route_changes_model(&route, "gpt-5.5"));
        assert!(!route_changes_model(
            &ModelRouteConfig {
                model: String::new(),
                description: String::new(),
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
        // Tool continuation is disabled, so this should fall through.
        assert_eq!(evaluate(&config, &signals), RoutingDecision::NoRouting);

        // But long context should still work.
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
}
