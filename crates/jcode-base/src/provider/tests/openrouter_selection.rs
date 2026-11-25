use super::*;

fn isolated_provider() -> MultiProvider {
    MultiProvider {
        anthropic: RwLock::new(None),
        openai: RwLock::new(None),
        copilot_api: RwLock::new(None),
        antigravity: RwLock::new(None),
        gemini: RwLock::new(None),
        cursor: RwLock::new(None),
        bedrock: RwLock::new(None),
        openrouter: RwLock::new(None),
        openai_compatible_profiles: RwLock::new(std::collections::HashMap::new()),
        active_openai_compatible_profile: RwLock::new(None),
        session_id: RwLock::new(None),
        active: RwLock::new(ActiveProvider::Claude),
        startup_notices: RwLock::new(Vec::new()),
        initial_provider: None,
        catalog_scope: next_catalog_scope(),
        routes_memo: std::sync::Mutex::new(None),
        post_auth_refreshes_pending: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    }
}

fn openrouter_route(model: &str, provider: &str, method: &str) -> RouteSelection {
    RouteSelection::from_model_route(&ModelRoute {
        model: model.to_string(),
        provider: provider.to_string(),
        api_method: method.to_string(),
        available: true,
        detail: String::new(),
        usage: None,
        cheapness: None,
    })
}

fn activate_compatible(provider: &MultiProvider, model: &str) {
    let profile = crate::provider_catalog::OPENROUTER_OPENAI_COMPAT_PROFILE;
    let runtime = external::instantiate_openrouter_runtime(
        external::OpenRouterRuntimeSpec::CompatibleProfile(profile),
    )
    .unwrap();
    runtime.set_model(model).unwrap();
    let registry = ProviderRegistry::new(provider);
    registry.install_compatible_profile("openrouter", runtime);
    registry.set_active_compatible_profile("openrouter");
    provider.set_active_provider(ActiveProvider::OpenRouter);
}

#[test]
fn structured_openrouter_routes_leave_same_model_compatible_profile() {
    with_clean_provider_test_env(|| {
        let model = "vendor/future-chat";
        crate::env::set_var("OPENROUTER_API_KEY", "test-openrouter-key");
        let provider = isolated_provider();
        activate_compatible(&provider, model);
        assert_eq!(
            ProviderRegistry::new(&provider)
                .active_compatible_profile_id()
                .as_deref(),
            Some("openrouter")
        );

        for endpoint in ["auto", "ExampleEndpoint"] {
            activate_compatible(&provider, model);
            let selection = openrouter_route(model, endpoint, "openrouter");
            provider
                .set_route_selection(&selection)
                .expect("native OpenRouter picker route should select native runtime");
            assert_eq!(
                ProviderRegistry::new(&provider).active_compatible_profile_id(),
                None
            );
            let active = provider.active_openrouter_execution_provider().unwrap();
            assert!(active.supports_provider_routing_features());
            assert_eq!(active.model(), model);
            assert_eq!(
                active.explicit_provider_pin_for_current_model().as_deref(),
                if endpoint == "auto" {
                    None
                } else {
                    Some(endpoint)
                }
            );
        }
    });
}

#[test]
fn failed_native_openrouter_selection_preserves_compatible_profile() {
    with_clean_provider_test_env(|| {
        let model = "vendor/future-chat";
        crate::env::set_var("OPENROUTER_API_KEY", "test-openrouter-key");
        let provider = isolated_provider();
        activate_compatible(&provider, model);
        crate::env::remove_var("OPENROUTER_API_KEY");
        assert!(
            provider
                .set_route_selection(&openrouter_route(model, "auto", "openrouter"))
                .is_err()
        );
        assert_eq!(
            ProviderRegistry::new(&provider)
                .active_compatible_profile_id()
                .as_deref(),
            Some("openrouter")
        );
        assert_eq!(provider.model(), model);
    });
}
