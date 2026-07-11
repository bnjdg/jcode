# Anthropic-compatible custom provider type (Proposed)

Status: Proposed (design only, not implemented)

## Problem

jcode can only reach model backends that speak the **OpenAI Chat Completions**
protocol through its custom-provider layer. The custom-provider `type` field
(`[providers.<name>]`) accepts exactly two values — `openai-compatible` and
`openrouter` (`crates/jcode-config-types/src/lib.rs:341-346`). Setting any
other value is a config-parse error.

This forces a poor choice for backends that expose a **native Anthropic
Messages API**. The concrete victim is **Z.AI / Zhipu GLM**, which exposes two
distinct APIs on `api.z.ai`:

| Endpoint | Protocol | jcode status |
| --- | --- | --- |
| `https://api.z.ai/api/coding/paas/v4` | OpenAI-compatible | Used today (`ZAI_PROFILE`, `crates/jcode-provider-metadata/src/catalog.rs:28`) — intermittently slow to first byte (~1.3% of calls hang past 50s) |
| `https://api.z.ai/api/anthropic` | Anthropic Messages | **Cannot be used by jcode at all** — proven reliable by Claude Code riding it with `ANTHROPIC_BASE_URL=https://api.z.ai/api/anthropic` |

jcode *has* an Anthropic Messages transport (`jcode-provider-anthropic-runtime`),
but it is pinned to `api.anthropic.com`, OAuth/`x-api-key` global key loading,
and two module-level URL constants. It cannot be aimed at a custom base URL, and
the custom-provider layer cannot speak the Anthropic protocol. So the reliable
Z.AI path is unreachable from jcode, and users are stuck on the flaky
OpenAI-compatible coding-PaaS tier.

The same gap affects any other gateway that exposes an Anthropic-protocol
surface (e.g. self-hosted proxies, other vendors offering Anthropic-compatible
endpoints).

## Goal

Add a general **`anthropic-compatible`** custom-provider type so any
Anthropic-protocol endpoint can be configured as a jcode provider, with Z.AI's
Anthropic endpoint as the first user. The real-Claude provider path
(`jcode-provider-anthropic-runtime`, OAuth, `api.anthropic.com`) must remain
**untouched** — zero blast radius on the working Claude flow.

This pairs with the already-built multi-model routing / cross-provider failover
so a reliable Z.AI path joins the failover pool and per-provider limits become
invisible to the user.

## Non-goals

- No OAuth support in the new runtime. The `anthropic-compatible` type uses
  Bearer api-key auth only. Real Anthropic OAuth continues to be handled by the
  existing `anthropic-runtime`.
- No changes to the real-Claude (`anthropic-runtime`) code path.
- No model-name translation layer in v1. Model ids pass through unchanged.
- Not a provider for delegating whole agent loops (that would be an ACP-client
  provider, a separate, larger effort — intentionally out of scope).

## Existing building blocks (verified in code)

| Building block | Where | Why it matters |
| --- | --- | --- |
| Custom-provider config struct | `crates/jcode-config-types/src/lib.rs:374-415` (`NamedProviderConfig`: `type`, `base_url`, `auth`, `api_key_env`, `env_file`, `models`, …) | Add the new variant here; all fields the new runtime needs already exist. |
| Provider-type enum | `crates/jcode-config-types/src/lib.rs:341-346` (`NamedProviderType` with `OpenAiCompatible`, `OpenRouter`) | Add `AnthropicCompatible` variant + serde alias. |
| Provider trait | `crates/jcode-provider-core/src/lib.rs:69` (`pub trait Provider: Send + Sync`) | The interface the new runtime crate implements. |
| Runtime dispatch id | `crates/jcode-base/src/provider/activation.rs:17` (`RuntimeProviderId`) + `crates/jcode-base/src/provider/selection.rs` | Add an arm + selection mapping, mirroring `OpenAiCompatible`. |
| OpenAI-compatible runtime (template) | `crates/jcode-provider-openrouter-runtime/src/lib.rs` — `OpenRouterProvider` (`:963`), `new_named_openai_compatible` (`:1288`), `load_named_profile_api_key` (`:183`), `normalize_api_base` | The new crate mirrors this structure: read `base_url` + key from a `NamedProviderConfig`. |
| Lower-level Anthropic formatting (reuse) | `crates/jcode-provider-anthropic/src/lib.rs` — `format_messages` (`:12`), `format_tools` (`:356`), `build_system_param` (`:550`), `ApiRequest` (`:463`), `ApiMessage` (`:709`), `add_message_cache_breakpoint` (`:641`), `format_messages_with_identity` (`:618`) | The hard parts (Anthropic message/tool/system formatting, cache breakpoints) are inherited; the new runtime only adds HTTP/streaming glue. |
| Anthropic request shape (reference) | `crates/jcode-provider-anthropic-runtime/src/lib.rs` — URL select (`:1703`), `API_VERSION` (`:351`), Bearer header (`:1729`), `x-api-key` header (`:1745`), `strip_1m_suffix` (`:1686`) | Reference for headers, version, model-suffix handling. The new runtime builds the same request shape but with a configurable URL and Bearer api-key (no OAuth). |
| Transport error / failover classification | `crates/jcode-provider-core/src/transport.rs`, `crates/jcode-provider-core/src/fallback_pick.rs` | Reused so the new provider participates in cross-provider failover identically to others. |
| Provider e2e harness | `crates/jcode-provider-doctor/src/provider_e2e.rs` | Existing pattern for probing a runtime end-to-end; add a probe for the new runtime. |

## Design

### 1. Architecture

A new crate **`jcode-provider-anthropic-compatible-runtime`** that implements
the `Provider` trait. It depends on the lower-level `jcode-provider-anthropic`
crate for all Anthropic-format work and builds its own HTTP request against a
**configurable `base_url`** with **Bearer api-key auth**. It contains:

- no OAuth code,
- no `load_anthropic_api_key()` global,
- no `api.anthropic.com` constant,
- no `is_oauth` credential-mode threading.

Layering mirrors the existing split between `jcode-provider-openai-runtime`
(native) and `jcode-provider-openrouter-runtime` (compatible). The real-Claude
`jcode-provider-anthropic-runtime` is untouched.

### 2. Config

New enum variant plus a coexisting provider entry (the existing
openai-compatible `zai` entry is kept as a fallback):

```toml
[providers.zaia]
type = "anthropic-compatible"        # new NamedProviderType variant
base_url = "https://api.z.ai/api/anthropic"
auth = "bearer"
api_key_env = "Z_AI_API_KEY"
env_file = "zai.env"
default_model = "glm-5.2"
provider_routing = true
model_catalog = true
allow_provider_pinning = false

[[providers.zaia.models]]
id = "glm-5.2"
context_window = 1000000

[[providers.zaia.models]]
id = "glm-4.7"
context_window = 200000
```

The existing `[providers.zai]` (openai-compatible) is left unchanged.

### 3. Data flow (request)

`Message`s + `ToolDefinition`s + system prompt
→ `jcode_provider_anthropic::format_messages(_, is_oauth=false)`,
   `format_tools(_, is_oauth=false, cache_ttl_1h)`,
   `build_system_param(_, is_oauth=false, cache_ttl_1h)`
→ assembled into an `ApiRequest`
→ `POST {base_url}/v1/messages` with headers:
  - `Authorization: Bearer {api_key}`
  - `anthropic-version: 2023-06-01`
  - `content-type: application/json`
  - `accept: text/event-stream`
→ SSE response stream parsed into jcode `StreamEvent`s.

Model name is passed through **unchanged** (e.g. `glm-5.2`, `glm-5.2[1m]`),
matching the Claude Code path that is proven to work against this endpoint.
`is_oauth=false` is used for all lower-level formatting calls (api-key path,
not OAuth).

`base_url` normalization reuses `normalize_api_base`; the runtime appends
`/v1/messages`. Trailing slashes in `base_url` are tolerated by the normalizer.

### 4. Dispatch wiring

- `NamedProviderType::AnthropicCompatible` + `#[serde(alias = "anthropic-compatible", alias = "anthropic_compatible")]` in `jcode-config-types`.
- `RuntimeProviderId::AnthropicCompatible` in `activation.rs`, with display label `"Anthropic-compatible"`.
- `selection.rs`: map the new type to the new runtime (mirroring how `OpenAiCompatible` resolves).
- Factory: a branch that builds `AnthropicCompatibleProvider::new(profile)` — same shape as `OpenRouterProvider::new_named_openai_compatible` (resolve `base_url`, load key via `load_named_profile_api_key`, build a `reqwest::Client`).

### 5. Error handling

Reuses the existing `jcode-provider-core` transport-error and fallback-pick
classification so `zaia` participates in cross-provider failover identically to
other providers:

- `401`/`403` → auth error → route away from this provider.
- `429` → rate limit → fail over to another provider in the pool.
- Stream idle / first-byte timeout → fallback (the failure mode currently seen
  on the openai-compatible coding-PaaS endpoint).

This is the mechanism that makes per-provider limits invisible: when Z.AI's
anthropic endpoint is healthy it is the preferred route; if it degrades, routing
falls through to the openai-compatible `zai` entry and the other providers.

### 6. Testing

- **Unit:** URL construction (`base_url + /v1/messages`, trailing-slash
  tolerance), Bearer header construction, model-name pass-through, correct
  `is_oauth=false` formatting selection.
- **SSE loopback:** feed a canned Anthropic event stream (reusing jcode's
  existing test fixtures) → assert the emitted `StreamEvent`s.
- **Integration:** add a `provider-doctor` e2e probe for the new runtime pointed
  at Z.AI's anthropic endpoint, matching how other runtimes are exercised.
- **Regression guard:** a test asserting `jcode-provider-anthropic-runtime`
  (real Claude) still builds and its request URL/auth are unchanged.

## Risks / open questions

- **Model-suffix handling:** Claude Code sends `glm-5.2[1m]` and it works, so v1
  passes the model name through unchanged. If Z.AI's anthropic endpoint ever
  rejects the `[1m]` suffix, the runtime may need to strip it (helper already
  exists at `anthropic-runtime/lib.rs:1686`). Decide on real traffic during the
  integration probe.
- **Tool-use / streaming completeness:** the Anthropic Messages protocol is the
  same one jcode's real-Claude path uses, so tool-calling and SSE semantics are
  expected to carry over. The integration probe must verify tool-call turns
  end-to-end, not just plain chat.
- **Reasoning params:** no Anthropic-specific thinking/`reasoning_effort` params
  are sent unless a model opts in; Z.AI GLM does not require them. Revisit if a
  reasoning-capable anthropic-compatible model is added later.

## Out of scope (deferred)

- ACP-as-provider (consuming a full agent loop as a backend) — separate effort.
- Migrating the openai-compatible `zai` entry away — it stays as fallback.
- Generalizing the real-Claude `anthropic-runtime` to accept a custom base URL
  (Approach 1) — rejected to keep the Claude path untouched.
