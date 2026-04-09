# Agent Instructions

Scope: everything under `/data/qc/dlrm/ORT/CPU_Perf_Model`.

## Required Workflow

Before making any change anywhere in this repository:

1. Read [AGENT_WORKLOG.md](/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md).
2. Read the latest `Project Snapshot` and the latest `Change History` entries.
3. If the task matches a local skill under `.codex/skills/`, read that skill before editing.

Do not skip the worklog. It is the current source of truth for project scope, parity status, artifact contracts, and recent decisions.

## After Every Change

1. Append a new dated entry to [AGENT_WORKLOG.md](/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md).
2. Record:
   - request summary
   - files changed
   - behavior changes
   - validation run
   - open risks
3. Create a git commit in the independent repository rooted at `/data/qc/dlrm/ORT/CPU_Perf_Model`.

## Git Rules

- Stage only files relevant to the task.
- Do not sweep unrelated parent-repository files into the nested commit.
- Do not commit generated `artifacts/` outputs unless the user explicitly asks for them.
- Do not amend an earlier commit unless the user explicitly asks.

## Local Skills

- `.codex/skills/cpu-perf-model-workflow/SKILL.md`
  Use for any implementation or documentation change inside this repository.
- `.codex/skills/cpu-perf-model-parity-validation/SKILL.md`
  Use when reproducing or comparing outputs against the legacy `static_pipeline_eval` package.

## Notes

- This directory is a nested repository inside the parent `ORT` repository.
- Parent-repository agents must still follow `/data/qc/dlrm/ORT/AGENTS.md`, but nested work must be committed here separately.
