# Continuity Capsules Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make inevitable model/provider switches continue from a compact working-state packet instead of resending huge transcripts whenever possible.

**Architecture:** Add a focused continuity-capsule builder in app-core that summarizes session state from recent messages, memory injection metadata, and tool results into plain text. Wire it first as reusable logic and tests, then use it for provider handoff normalization paths and future switch/fallback hooks.

**Tech Stack:** Rust, existing `jcode-app-core` message/session types, existing cargo tests.

## Global Constraints

- Preserve existing full-transcript behavior unless a cross-provider or compact handoff path explicitly asks for a capsule.
- Memory injections remain ephemeral by default (`persist_memory_injections = false`).
- Cross-provider handoff text must avoid provider-native tool protocol blocks.
- No claude-mem direct import in this first slice. Design leaves an interface for future archive recall.

---

### Task 1: Add continuity capsule builder

**Files:**
- Create: `crates/jcode-app-core/src/agent/continuity.rs`
- Modify: `crates/jcode-app-core/src/agent.rs`

**Interfaces:**
- Produces: `ContinuityCapsule::from_messages(messages: &[Message], max_recent_messages: usize) -> ContinuityCapsule`
- Produces: `ContinuityCapsule::to_prompt(&self) -> String`

**Steps:**
- [ ] Write tests that a capsule includes objective, recent tail, tool summary, and excludes raw tool blocks.
- [ ] Implement minimal `ContinuityCapsule` extraction from message text/tool blocks.
- [ ] Re-export module from `agent.rs`.
- [ ] Run `cargo test -p jcode-app-core continuity`.
- [ ] Commit.

### Task 2: Add switch handoff policy helper

**Files:**
- Modify: `crates/jcode-app-core/src/agent/continuity.rs`

**Interfaces:**
- Produces: `HandoffMode` enum with `Full`, `TailWithCapsule`, `CapsuleOnly`.
- Produces: `choose_handoff_mode(total_messages: usize, estimated_tokens: usize, cross_provider: bool) -> HandoffMode`.

**Steps:**
- [ ] Write tests for small same-provider, large same-provider, and cross-provider behavior.
- [ ] Implement threshold helper with conservative constants.
- [ ] Run continuity tests.
- [ ] Commit.

### Task 3: Integrate with provider-neutral tool handoff

**Files:**
- Modify: `crates/jcode-app-core/src/agent/turn_streaming_mpsc.rs`
- Modify: `crates/jcode-app-core/src/agent/turn_loops.rs`

**Interfaces:**
- Consumes: `ContinuityCapsule::from_messages` and `to_prompt`.
- Behavior: when model routing switches after tool results, prepend a capsule text message to normalized handoff messages.

**Steps:**
- [ ] Add tests if existing turn-level tests allow it. Otherwise add unit tests around the pure message builder.
- [ ] Replace raw normalized handoff-only path with capsule plus normalized recent messages.
- [ ] Run `cargo test -p jcode-app-core tool::task::tests continuity` and route tests.
- [ ] Commit.

### Task 4: Document claude-mem/Jcode reconciliation

**Files:**
- Create: `docs/continuity-capsules.md`

**Steps:**
- [ ] Document Jcode memory as canonical live injection.
- [ ] Document claude-mem as archival recall source.
- [ ] Document model switch handoff modes.
- [ ] Run `cargo fmt --check`.
- [ ] Commit.
