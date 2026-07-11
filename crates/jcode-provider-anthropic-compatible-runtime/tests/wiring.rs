//! Config wiring test: constructs a `zaia` anthropic-compatible profile the
//! same way `jcode-base`'s startup wiring does, and asserts the resulting
//! `AnthropicCompatibleProvider` reports the expected `name()` and static
//! model list. This is the Task 6 contract test — it locks in (a) that the
//! `NamedProviderType::AnthropicCompatible` -> `AnthropicCompatibleProvider`
//! construction path works end-to-end, and (b) that the static `models`
//! declared on the profile surface through `available_models_display()`.
//!
//! Bearer auth requires a key to be present, so we temporarily set
//! `Z_AI_API_KEY` for the duration of the test and restore the prior value
//! on drop (including on panic) so no other workspace test is affected.

use jcode_base::config::{
    NamedProviderAuth, NamedProviderConfig, NamedProviderModelConfig, NamedProviderType,
};
use jcode_provider_anthropic_compatible_runtime::AnthropicCompatibleProvider;
use jcode_provider_core::Provider;

/// RAII guard that restores the prior value of an env var (or removes it if
/// it was unset) when dropped. Ensures the test cannot leak `Z_AI_API_KEY`
/// into sibling tests in the same `cargo test` process, even on panic.
struct EnvVarGuard {
    key: &'static str,
    prior: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let prior = std::env::var(key).ok();
        // SAFETY: the default test harness runs tests in parallel, so env
        // mutation is NOT generally safe across tests. It is safe HERE
        // because this test binary contains a single `#[test]` (this one)
        // that touches `Z_AI_API_KEY` — no sibling test in this binary
        // reads or writes that key, so there is no concurrent access. The
        // `Drop` impl restores the prior value (or removes it) on exit,
        // including on panic, so the mutation cannot leak to other test
        // binaries in the same `cargo test` invocation.
        unsafe { std::env::set_var(key, value) };
        Self { key, prior }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: same single-test-in-binary reasoning as `set` — this is
        // the only test in this binary touching `Z_AI_API_KEY`, so the
        // restore here is race-free within the process. The guard also
        // runs under panic unwinding, ensuring no leak.
        match self.prior.take() {
            Some(value) => unsafe { std::env::set_var(self.key, value) },
            None => unsafe { std::env::remove_var(self.key) },
        }
    }
}

#[test]
fn zaia_profile_constructs_and_has_static_models() {
    let profile = NamedProviderConfig {
        provider_type: NamedProviderType::AnthropicCompatible,
        base_url: "https://api.z.ai/api/anthropic".to_string(),
        api: None,
        auth: NamedProviderAuth::Bearer,
        auth_header: None,
        api_key_env: Some("Z_AI_API_KEY".to_string()),
        api_key: None,
        env_file: Some("zai.env".to_string()),
        default_model: Some("glm-5.2".to_string()),
        requires_api_key: Some(true),
        provider_routing: true,
        model_catalog: false,
        allow_provider_pinning: false,
        models: vec![NamedProviderModelConfig {
            id: "glm-5.2".to_string(),
            context_window: Some(1_000_000),
            input: vec![],
        }],
        extra_body: None,
        supports_reasoning_effort: None,
    };
    // Bearer auth + no inline key -> from_profile() errors unless the env var
    // is set. Set a throwaway key for the duration of the test; the guard
    // restores (or removes) it on drop, including on panic.
    let _guard = EnvVarGuard::set("Z_AI_API_KEY", "test-key");

    let provider =
        AnthropicCompatibleProvider::new_anthropic_compatible("zaia", &profile)
            .expect("constructs zaia profile");

    // `Provider::name()` identifies the provider kind (hard-coded in the
    // impl), NOT the profile name — the profile name surfaces via
    // `display_name()`. Assert both to make the distinction explicit.
    assert_eq!(provider.name(), "anthropic-compatible");
    assert_eq!(provider.display_name(), "zaia");
    assert!(
        provider
            .available_models_display()
            .iter()
            .any(|m| m == "glm-5.2"),
        "static models should contain glm-5.2, got {:?}",
        provider.available_models_display()
    );
}
