---
name: cpu-perf-model-workflow
description: Use when modifying anything under /data/qc/dlrm/ORT/CPU_Perf_Model. Before changing files there, first read CPU_Perf_Model/AGENTS.md and CPU_Perf_Model/AGENT_WORKLOG.md to understand the project snapshot, parity status, local conventions, and recent edits. After changes, append a dated worklog entry and create a git commit in the nested CPU_Perf_Model repository.
---

# CPU Perf Model Workflow

This skill is the workflow guardrail for `/data/qc/dlrm/ORT/CPU_Perf_Model`.

## Required first step

Before editing anything in this repository:

1. Read `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENTS.md`
2. Read `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md`

Do not skip the worklog. It records the current project scope, artifact contract, parity status, and recent changes.

## While working

- Keep the repository self-contained.
- Prefer updating local reusable docs or skills when a workflow becomes stable.
- Treat generated `artifacts/` outputs as disposable unless the user explicitly asks to check them in.

## Before finishing

1. Append a new dated entry to `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md`
2. Record:
   - request summary
   - files changed
   - behavior changes
   - validation run
   - open risks
3. Create a git commit in `/data/qc/dlrm/ORT/CPU_Perf_Model`

## Commit discipline

- Stage only nested-repository files relevant to the task.
- Do not pull parent `ORT` repository files into the nested commit.
- Do not amend a previous commit unless the user explicitly asks.
