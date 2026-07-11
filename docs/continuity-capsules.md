# Continuity Capsules and Memory Reconciliation

Jcode has its own project memory graph under `~/.jcode/memory`. Claude Code installations that use `claude-mem` also keep an archival SQLite/FTS memory store under `~/.claude-mem`. These systems should not both act as live automatic injectors.

## Source of truth

Jcode memory is the canonical live memory source for Jcode sessions. It stores project-scoped facts, preferences, entities, corrections, tags, graph edges, and embeddings. Jcode injects recalled memory as an ephemeral `<system-reminder>` by default, controlled by `features.persist_memory_injections = false`.

`claude-mem` is best treated as an archive for older Claude Code work. It contains observations, session summaries, and prompts from Claude Code sessions. Pull from it on demand, then promote only useful facts into Jcode memory with provenance tags such as `source:claude-mem` and the original observation id.

## Model switch continuity

Usage limits and deliberate model specialization make model switching unavoidable. The goal is not to avoid tokens entirely. The goal is to avoid sending stale full transcripts when a compact working state is enough.

On provider-neutral routed handoffs after tool results, Jcode now prepends a continuity capsule before the normalized transcript. A capsule contains:

- Current objective.
- Recent live tail.
- Plain-text summaries of tool calls and tool results.
- A handoff instruction to continue from the working state instead of rediscovering broad history.

Provider-native tool protocol blocks are normalized to text for cross-provider safety. Raw tool call ids, signatures, and provider-specific tool state are not required for the target model to understand the work.

## Handoff modes

Jcode uses a conservative policy helper:

- `Full`: small contexts can keep normal history.
- `TailWithCapsule`: medium or large contexts use recent tail plus capsule.
- `CapsuleOnly`: huge cross-provider contexts prefer the capsule over full transcript replay.

This first slice wires capsules into model-routed tool continuation handoffs. Future work can reuse the same helper for explicit model picker switches, usage-limit fallbacks, and session restore decisions.

## Practical workflow

- Keep `persist_memory_injections = false` unless debugging replay behavior.
- Use Jcode memory for live recall.
- Query `claude-mem` only when older Claude Code history is needed.
- Promote durable findings from `claude-mem` into Jcode memory instead of injecting both systems every turn.
- Prefer subagents or scoped handoff packets for specialized model work inside huge sessions.
