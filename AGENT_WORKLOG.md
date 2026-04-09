# Agent Worklog

This file is the persistent handoff and change record for `/data/qc/dlrm/ORT/CPU_Perf_Model`.

Future agents working in this repository must read this file before changing code.

## Project Snapshot

### Purpose

`CPU_Perf_Model` is the self-contained ORT CPU performance-model delivery repository. It consolidates the end-to-end chain that used to be split across other directories:

- dataset build / dataset reuse
- analytical model train / frozen-parameter infer
- single and classed MLP train / frozen-model infer
- static pipeline evaluation
- CPU single-only report generation

### Main Components

- `cli.py`
  Unified entry point exposing `dataset`, `analytical`, `mlp`, `pipeline`, `report`, and `run`.
- `cpu_perf_model/dataset_builder.py`
  Builds or normalizes the dataset contract consumed by analytical and MLP stages.
- `cpu_perf_model/analytical/`
  Builds analytical features, runs grouped-holdout evaluation, and exports frozen deploy parameters.
- `cpu_perf_model/single_fair.py` and `cpu_perf_model/train_mlp.py`
  Train or run the fair single MLP path used by the single-only package.
- `cpu_perf_model/classed/`
  Builds classed datasets, trains grouped models, and merges classed inference outputs.
- `cpu_perf_model/pipeline_runner.py`
  Replays the static schedule and emits end-to-end combo metrics.
- `cpu_perf_model/report_runner.py` and `cpu_perf_model/report_shared.py`
  Generate tables, figures, summaries, manifests, and the CPU single-only draft.

### Artifact Contract

Default output roots live under `artifacts/latest/`:

- `dataset_all_78910_nodrop`
- `analytical_model`
- `classed_mlp_with_analytical`
- `single_mlp_fair`
- `cpu_pipeline_eval`
- `cpu_single_only_report`

Generated artifacts are deployment outputs, not source. Do not commit them unless the user explicitly requests a checked-in snapshot.

### Current Validation Status

The repository has already been validated against the legacy target package:

- target package:
  `/data/qc/dlrm/ORT/static_pipeline_eval/artifacts/latest/chapter4_cpu_single_only_2`
- validation package:
  `/data/qc/dlrm/ORT/CPU_Perf_Model/artifacts/latest/cpu_single_only_report_validation`

Known parity result:

- file tree matches `80/80`
- single-op fair single MLP metrics match exactly
- end-to-end metrics match exactly
- ablation and timeline core results match exactly
- remaining diffs are limited to manifest/report path fields and the compacted OOD generalization reference schema

### Workflow Conventions

- Read this file before changing anything in this repository.
- After every completed task, append a dated entry here.
- Commit every completed task in the nested repository rooted at `/data/qc/dlrm/ORT/CPU_Perf_Model`.
- When a task changes a reusable workflow, contract, or validation recipe, update or add a local skill under `.codex/skills/`.

## Change History

### 2026-04-09 - Add isolated machine optimizer package

Request summary:
- Implement an isolated CPU best-machine optimizer under `CPU_Perf_Model/machine_optimizer/`.
- Keep the existing root CLI, core package, and default artifact chain unchanged.

Files changed:
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/__init__.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/contracts.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/config_loader.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/candidate_space.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/constraints.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/host_aggregation.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/scoring.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/search.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/reporting.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/cli.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/README.md`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/examples/base_hardware.json`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/examples/design_space.json`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/examples/price_sheet.json`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md`

Behavior changes:
- Added a fully isolated `machine_optimizer/` package with its own CLI and examples.
- Implemented config normalization, candidate generation, hard-constraint auditing, host throughput aggregation, one-factor sweep, iterative search, and report export.
- Wired the scorer to reuse existing analytical, classed dataset, frozen single-MLP, and pipeline modules by import only, while keeping the root `cli.py` and `cpu_perf_model/` untouched.
- Added isolated artifact outputs under `artifacts/latest/machine_optimizer/` with per-run and per-candidate work directories.

Validation run:
- `python -m py_compile ORT/CPU_Perf_Model/machine_optimizer/*.py`
- `python ORT/CPU_Perf_Model/machine_optimizer/cli.py validate-config --base-hardware ORT/CPU_Perf_Model/machine_optimizer/examples/base_hardware.json --design-space ORT/CPU_Perf_Model/machine_optimizer/examples/design_space.json --price-sheet ORT/CPU_Perf_Model/machine_optimizer/examples/price_sheet.json`
- Attempted baseline scoring smoke runs for the new scorer and CLI; config resolution and hardware-profile materialization succeeded, but the analytical export stage did not complete within the current tool-session observation path, so no full end-to-end scored run was confirmed in this turn.

Open risks:
- The isolated package compiles and validates config discovery, but the full analytical-to-pipeline scoring path still needs one confirmed end-to-end baseline run in this environment.
- Example pricing and replica-memory values are placeholders and should be replaced before using the optimizer for official recommendation outputs.

### 2026-04-09 - Document the default MLP feature contract

Request summary:
- Confirm whether the current MLP input features match the provided 30-feature list.
- Add an independent repository document that records the default MLP feature contract.

Files changed:
- `/data/qc/dlrm/ORT/CPU_Perf_Model/MLP_FEATURES.md`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md`

Behavior changes:
- Added a stable feature-contract document for default single and classed MLP inputs.
- Documented that the provided 30-feature list exactly matches the default single MLP feature pool.
- Documented that default classed MLP uses the same 6 categorical features plus per-group subsets of the 24 numeric features, rather than all 30 at once.

Validation run:
- Read and cross-checked feature definitions in:
  - `cpu_perf_model/single_fair.py`
  - `cpu_perf_model/classed/contracts.py`
  - `cpu_perf_model/train_mlp.py`
- `git -C /data/qc/dlrm/ORT/CPU_Perf_Model diff --check`

Open risks:
- This document reflects the current default `with_analytical` / fair-single configuration. If future work changes the feature branch or single-feature-pool construction, the document must be updated together with the code.

### 2026-04-09 - Establish nested repository workflow, worklog, and local skills

Request summary:
- Split `CPU_Perf_Model` into its own git-managed delivery repository.
- Add a persistent local worklog that future agents must read first.
- Create reusable local skills so important workflows are preserved inside the project.

Files changed:
- `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENTS.md`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/.gitignore`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/.codex/skills/cpu-perf-model-workflow/SKILL.md`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/.codex/skills/cpu-perf-model-parity-validation/SKILL.md`

Behavior changes:
- Future agent tasks inside `CPU_Perf_Model` now have a repository-local workflow contract.
- The repository now carries a persistent project snapshot plus change-history ledger.
- Important recurring workflows now have dedicated local skills for implementation and parity validation.

Validation run:
- `git -C /data/qc/dlrm/ORT/CPU_Perf_Model diff --cached --check`
- `python -m py_compile /data/qc/dlrm/ORT/CPU_Perf_Model/cli.py /data/qc/dlrm/ORT/CPU_Perf_Model/run_all_cpu_single_only.py /data/qc/dlrm/ORT/CPU_Perf_Model/cpu_perf_model/report_runner.py /data/qc/dlrm/ORT/CPU_Perf_Model/cpu_perf_model/report_shared.py`

Open risks:
- The nested repository push to the external GitHub remote still depends on network access and remote permissions.
- Future agents must honor both the parent `ORT` workflow and this nested repository workflow.

### 2026-04-09 - Expand machine optimizer README with hardware parameter and CLI documentation

Request summary:
- Clarify which hardware parameters are currently involved in `machine_optimizer`.
- Expand the isolated `machine_optimizer` README so it explains available subcommands, core inputs, and examples in plain language.

Files changed:
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/README.md`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md`

Behavior changes:
- Documented the current hardware parameter surface across `numa_tile`, `host`, `cost`, and derived constraint metrics.
- Explained the intent and behavior of `validate-config`, `sweep`, `search`, `report`, and `run`.
- Added concrete descriptions for `base_hardware`, `design_space`, `price_sheet`, runtime override flags, and common example commands.
- Clarified which parameters are supported by the optimizer versus which ones are actively swept in the default example configuration.

Validation run:
- `git -C /data/qc/dlrm/ORT/CPU_Perf_Model diff --check`

Open risks:
- The README reflects the current v1 implementation surface. If future work extends candidate schemas, pricing rules, or the search pipeline, the documentation must be updated together with those contract changes.

### 2026-04-09 - Extend machine optimizer CPU requirement coverage

Request summary:
- Raise the isolated `machine_optimizer` CPU scope so it basically satisfies the CPU-side optimization requirements in `Requirements.md`.
- Ensure the default example search space reaches the analytical model for the required CPU variables and that config validation can report requirement coverage directly.

Files changed:
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/contracts.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/config_loader.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/constraints.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/scoring.py`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/examples/base_hardware.json`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/examples/design_space.json`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/machine_optimizer/README.md`
- `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md`

Behavior changes:
- Added an explicit supported-parameter contract so `design_space` now rejects unsupported or non-propagating variables.
- Extended the normalized hardware schema with the current instruction-latency proxy field `numa_tile.fp_latency_cycles_vector_sp_add`.
- Wired that instruction-latency field into the generated hardware profile so it propagates into analytical feature rebuilding.
- Corrected host-total-bandwidth derivation to honor an explicit host override when provided.
- Expanded the example search space to cover CPU-side requirement variables including core count, cache latencies, memory latency, and instruction latency.
- Enabled the example `core_mem_ratio`, `core_width_ratio`, and `single_core_compute_cap` optional constraints.
- Extended `validate-config` so it emits `cpu_requirement_alignment`, summarizing whether CPU requirement variable groups and constraints are covered by the current config.

Validation run:
- `python -m py_compile ORT/CPU_Perf_Model/machine_optimizer/*.py`
- `python ORT/CPU_Perf_Model/machine_optimizer/cli.py validate-config --base-hardware ORT/CPU_Perf_Model/machine_optimizer/examples/base_hardware.json --design-space ORT/CPU_Perf_Model/machine_optimizer/examples/design_space.json --price-sheet ORT/CPU_Perf_Model/machine_optimizer/examples/price_sheet.json`
- `git -C /data/qc/dlrm/ORT/CPU_Perf_Model diff --check`

Open risks:
- CPU-side requirement coverage is now much closer to the requested optimization formulation, but TB-scale embedding tiered storage, all2all communication, and heterogeneous CPU+NPU modeling are still out of scope for this isolated CPU-only package.
- The current instruction-latency variable is a practical proxy (`vector_sp_add`) because that is what the analytical code path explicitly consumes today; broader instruction microarchitecture coverage would require extending the underlying analytical feature formulas.
