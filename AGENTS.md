# Repository Agent Instructions (`cellgemma-experiments`)

## Mandatory Pre-Prompt Roadmap Check

1. **Read `ROADMAP.md` first:** Before executing any user prompt in this repository, read [ROADMAP.md](./ROADMAP.md) to check the **Active Phase**, **Immediate Next Step**, **Non-Negotiable Constraints**, and **Experiment Ledger**.
2. **Step-by-step model check & `Low`-tier delegation:** When executing a multi-step plan, **stop after every step** to confirm with the user which model / effort tier should be used for the next step. Delegate **`Low`-tier steps** (mechanical scripting, data fetching, routine tests, doc updates) to a `flash` or `flash_lite` subagent (`invoke_subagent(..., Model="flash")` or `Model="flash_lite"`), keeping `Medium`-tier steps on the main agent.
3. **Guardrails:** If a requested change conflicts with any constraint in `ROADMAP.md` (such as `benchmarks/PROTOCOL.md` zero-leakage rules, Modal profile `ananimm052`, or the no-push policy), flag the conflict clearly before proceeding.
4. **Update `ROADMAP.md` after work:** Whenever you complete a checklist item, advance a phase, or run a benchmark evaluation, update the **Current Status**, phase checkboxes, and **Experiment Ledger** in `ROADMAP.md` before finishing your turn.
