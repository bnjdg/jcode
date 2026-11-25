//! Live model discovery and persistent catalog lifecycle.

use super::*;

impl AnthropicProvider {
    /// Fetch the live Anthropic model catalog using the resolved credential.
    ///
    /// Mirrors [`Provider::prefetch_models`] but returns the model ids to the
    /// caller (rather than only persisting them) so the doctor can assert the
    /// live `GET /v1/models` endpoint works and that the model under test is in
    /// the live catalog.
    pub async fn fetch_live_model_ids_for_doctor(&self) -> Result<Vec<String>> {
        let oauth_scope = self.catalog_scope_for_route(true);
        let api_scope = self.catalog_scope_for_route(false);
        let (token, is_oauth) = self.get_access_token().await?;
        let scope = if is_oauth { oauth_scope } else { api_scope };
        if token.trim().is_empty() {
            anyhow::bail!("resolved an empty Anthropic access token");
        }
        let catalog = if is_oauth {
            jcode_base::provider::fetch_anthropic_model_catalog_oauth(&token).await?
        } else {
            jcode_base::provider::fetch_anthropic_model_catalog(&token).await?
        };
        // Persist so the rest of the process benefits from the warm catalog,
        // exactly like the runtime's own prefetch.
        jcode_base::provider::persist_anthropic_model_catalog_for_scope(&scope, &catalog);
        if !catalog.context_limits.is_empty() {
            jcode_base::provider::populate_context_limits(catalog.context_limits.clone());
        }
        if !catalog.available_models.is_empty() {
            jcode_base::provider::populate_anthropic_models_for_scope(
                &scope,
                catalog.available_models.clone(),
            );
        }
        Ok(catalog.available_models)
    }

    pub(super) async fn refresh_catalogs(&self, force: bool) -> Result<()> {
        // Custom messages gateways must never leak their API keys to the
        // official catalog. Genuine subscription OAuth may still discover
        // directly even when messages are routed through a local proxy.
        let custom_gateway = self.direct_transport.api_url != API_URL;
        let mut errors = Vec::new();
        // Catalog discovery must not mutate the selected chat credential mode.
        // A failed API route must not suppress discovery via OAuth.
        for oauth in [false] {
            if custom_gateway && !oauth {
                continue;
            }
            let configured = if oauth {
                auth::claude::load_credentials().is_ok()
            } else {
                self.direct_api_key().is_ok()
            };
            if !configured {
                continue;
            }
            let scope = self.catalog_scope_for_route(oauth);
            let started = if force {
                jcode_base::provider::begin_forced_anthropic_model_catalog_refresh_for_scope(&scope)
            } else {
                jcode_base::provider::begin_anthropic_model_catalog_refresh_for_scope(&scope)
            };
            if !started {
                continue;
            }
            let result = self.refresh_model_catalog_for_route(oauth, &scope).await;
            jcode_base::provider::finish_anthropic_model_catalog_refresh_for_scope(&scope);
            if let Err(err) = result {
                let message = format!(
                    "Anthropic {} model catalog refresh failed; keeping cached list: {err}",
                    if oauth { "OAuth" } else { "API key" }
                );
                jcode_base::logging::warn(&message);
                errors.push(message);
            }
        }
        if let Err(err) = self.refresh_oauth_catalogs_with(force, &|token| async move {
            jcode_base::provider::fetch_anthropic_model_catalog_oauth(&token).await
        }).await {
            errors.push(err.to_string());
        }
        if force && !errors.is_empty() {
            anyhow::bail!("{}", errors.join("; "));
        }
        Ok(())
    }

    /// Refresh each saved OAuth account independently, without changing the
    /// session's provider binding or its cached credentials. Legacy external
    /// credentials retain their original implicit route when no accounts exist.
    async fn refresh_oauth_catalogs_with<F, Fut>(&self, force: bool, fetch: &F) -> Result<()>
    where
        F: Fn(String) -> Fut + Sync,
        Fut: std::future::Future<Output = Result<jcode_base::provider::AnthropicModelCatalog>>,
    {
        let accounts = auth::claude::list_accounts()?;
        let targets: Vec<Option<String>> = if accounts.is_empty() {
            if self.load_oauth_credentials().is_ok() { vec![None] } else { vec![] }
        } else {
            accounts.into_iter().map(|account| Some(account.label)).collect()
        };
        let results = futures::future::join_all(targets.into_iter().map(|label| async move {
            let provider = self.catalog_account_provider(label.as_deref())?;
            let scope = provider.catalog_scope_for_route(true);
            let started = if force {
                jcode_base::provider::begin_forced_anthropic_model_catalog_refresh_for_scope(&scope)
            } else {
                jcode_base::provider::begin_anthropic_model_catalog_refresh_for_scope(&scope)
            };
            if !started { return Ok(()); }
            let result: Result<()> = async {
                let (token, _) = provider.get_oauth_access_token().await?;
                let catalog = match fetch(token).await {
                    Ok(catalog) => catalog,
                    Err(err) if is_oauth_catalog_auth_error(&err.to_string()) => {
                        let token = force_refresh_oauth_token(
                            Arc::clone(&provider.credentials), &provider.oauth_refresh_label()
                        ).await?;
                        fetch(token).await?
                    }
                    Err(err) => return Err(err),
                };
                jcode_base::provider::persist_anthropic_model_catalog_for_scope(&scope, &catalog);
                if !catalog.context_limits.is_empty() {
                    jcode_base::provider::populate_context_limits(catalog.context_limits);
                }
                jcode_base::provider::populate_anthropic_models_for_scope(&scope, catalog.available_models);
                Ok(())
            }.await;
            jcode_base::provider::finish_anthropic_model_catalog_refresh_for_scope(&scope);
            result.with_context(|| format!("Anthropic OAuth catalog refresh failed for {scope}; keeping cached list"))
        })).await;
        let errors: Vec<String> = results.into_iter().filter_map(|result| result.err().map(|e| format!("{e:#}"))).collect();
        if !errors.is_empty() {
            jcode_base::logging::warn(&errors.join("; "));
            if force { anyhow::bail!("{}", errors.join("; ")); }
        }
        Ok(())
    }

    fn catalog_account_provider(&self, label: Option<&str>) -> Result<Self> {
        let provider = Self {
            client: self.client.clone(),
            model: Arc::new(std::sync::RwLock::new(self.model())),
            reasoning_effort: Arc::new(std::sync::RwLock::new(self.stored_reasoning_effort())),
            service_tier: Arc::new(std::sync::RwLock::new(self.service_tier())),
            credentials: Arc::new(RwLock::new(None)),
            oauth_account: std::sync::RwLock::new(None),
            credential_mode: Arc::new(RwLock::new(self.credential_mode_snapshot())),
            request_credential: Arc::new(AtomicU8::new(0)),
            max_tokens_override: self.max_tokens_override,
            oauth_session_id: self.oauth_session_id.clone(),
            oauth_preflight_done: Arc::new(AtomicBool::new(false)),
            direct_transport: self.direct_transport.clone(),
            profile_api_key: self.profile_api_key.clone(),
            profile_models: self.profile_models.clone(),
        };
        provider.set_oauth_account(label)?;
        Ok(provider)
    }

    pub(super) async fn refresh_model_catalog_for_route(
        &self,
        oauth: bool,
        scope: &str,
    ) -> Result<()> {
        let catalog = if oauth {
            let (token, _) = self.get_oauth_access_token().await?;
            match jcode_base::provider::fetch_anthropic_model_catalog_oauth(&token).await {
                Ok(catalog) => catalog,
                Err(err) if is_oauth_catalog_auth_error(&err.to_string()) => {
                    let token = force_refresh_oauth_token(
                        Arc::clone(&self.credentials),
                        &self.oauth_refresh_label(),
                    )
                    .await?;
                    jcode_base::provider::fetch_anthropic_model_catalog_oauth(&token).await?
                }
                Err(err) => return Err(err),
            }
        } else {
            jcode_base::provider::fetch_anthropic_model_catalog(&self.direct_api_key()?).await?
        };
        jcode_base::provider::persist_anthropic_model_catalog_for_scope(scope, &catalog);
        if !catalog.context_limits.is_empty() {
            jcode_base::provider::populate_context_limits(catalog.context_limits);
        }
        jcode_base::provider::populate_anthropic_models_for_scope(scope, catalog.available_models);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn imported_accounts_discover_separate_catalogs_and_force_refresh_preserves_last_good() {
        let _lock = jcode_base::storage::lock_test_env();
        let home = tempfile::tempdir_in(std::env::var_os("JCODE_SCRATCH_DIR").unwrap_or_else(|| std::env::var_os("HOME").unwrap())).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(home.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let old_home = std::env::var_os("JCODE_HOME");
        let old_override = auth::claude::get_active_account_override();
        jcode_base::env::set_var("JCODE_HOME", home.path());
        auth::claude::set_active_account_override(None);
        jcode_base::provider::models::reset_model_catalog_services_for_tests();

        let save = |name: &str, token: &str| {
            auth::claude::upsert_account(auth::claude::AnthropicAccount {
                label: name.into(), access: token.into(), refresh: "".into(),
                expires: i64::MAX, email: None, subscription_type: Some("max".into()),
                scopes: vec!["user:inference".into()],
            }).unwrap()
        };
        let first = save("catalog-first", "first-test-token");
        auth::claude::set_active_account(&first).unwrap();
        let provider = AnthropicProvider::new();
        provider.set_oauth_account(Some(&first)).unwrap();
        assert_eq!(provider.get_oauth_access_token().await.unwrap().0, "first-test-token");
        // Account imported after the live provider has already been initialized.
        let second = save("catalog-second", "second-test-token");
        let calls = Mutex::new(Vec::new());
        let fetch = |token: String| {
            calls.lock().unwrap().push(token.clone());
            async move {
                let id = if token == "first-test-token" { "claude-future-first-987" }
                    else if token == "second-test-token" { "claude-future-second-987" }
                    else { anyhow::bail!("wrong account token") };
                Ok(jcode_base::provider::AnthropicModelCatalog {
                    available_models: vec![id.to_string()],
                    context_limits: [(id.to_string(), 200000)].into_iter().collect(),
                })
            }
        };
        provider.refresh_oauth_catalogs_with(false, &fetch).await.unwrap();
        for (label, expected, unexpected) in [
            (&first, "claude-future-first-987", "claude-future-second-987"),
            (&second, "claude-future-second-987", "claude-future-first-987"),
        ] {
            let models = jcode_base::provider::cached_anthropic_model_ids_for_scope(&format!("oauth::{label}")).unwrap();
            assert!(models.iter().any(|m| m == expected), "{label}: {models:?}");
            assert!(!models.iter().any(|m| m == unexpected), "{label}: {models:?}");
        }
        assert_eq!(calls.lock().unwrap().len(), 2);
        provider.refresh_oauth_catalogs_with(false, &fetch).await.unwrap();
        assert_eq!(calls.lock().unwrap().len(), 2, "fresh caches should avoid prefetch");
        provider.refresh_oauth_catalogs_with(true, &fetch).await.unwrap();
        assert_eq!(calls.lock().unwrap().len(), 4, "explicit refresh bypasses fresh caches");
        let fail = |_token: String| async { anyhow::bail!("catalog unavailable") };
        assert!(provider.refresh_oauth_catalogs_with(true, &fail).await.is_err());
        let retained = jcode_base::provider::cached_anthropic_model_ids_for_scope(&format!("oauth::{second}")).unwrap();
        assert!(retained.iter().any(|m| m == "claude-future-second-987"));
        assert_eq!(provider.oauth_account_label().as_deref(), Some(first.as_str()));
        assert_eq!(provider.get_oauth_access_token().await.unwrap().0, "first-test-token");
        assert_eq!(auth::claude::active_account_label().as_deref(), Some(first.as_str()));

        auth::claude::set_active_account_override(old_override);
        match old_home { Some(value) => jcode_base::env::set_var("JCODE_HOME", value), None => jcode_base::env::remove_var("JCODE_HOME") }
        jcode_base::provider::models::reset_model_catalog_services_for_tests();
    }
}
