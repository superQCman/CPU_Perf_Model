---
name: cpu-perf-model-parity-validation
description: Use when validating or comparing /data/qc/dlrm/ORT/CPU_Perf_Model outputs against the legacy static_pipeline_eval CPU single-only package. Read the local AGENT_WORKLOG first, then reuse the documented target artifact roots and compare file tree parity, summary JSON parity, and key table parity before concluding.
---

# CPU Perf Model Parity Validation

Use this skill when the task is to reproduce or compare `CPU_Perf_Model` outputs against the legacy CPU single-only package.

## Required first step

1. Read `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENTS.md`
2. Read `/data/qc/dlrm/ORT/CPU_Perf_Model/AGENT_WORKLOG.md`

## Default validation targets

- Legacy target package:
  `/data/qc/dlrm/ORT/static_pipeline_eval/artifacts/latest/chapter4_cpu_single_only_2`
- Local validation output:
  `/data/qc/dlrm/ORT/CPU_Perf_Model/artifacts/latest/cpu_single_only_report_validation`

## Preferred validation order

1. Check file-tree parity.
2. Compare summary JSONs for:
   - `single_op_core_summary.json`
   - `single_op_fair_baseline_summary.json`
   - `single_op_ood_summary.json`
   - `single_op_ablation_summary.json`
   - `e2e_core_summary.json`
   - `e2e_sum_baseline_summary.json`
   - `timeline_cases_summary.json`
3. Compare key CSVs for:
   - `table_4_5_e2e_static_summary.csv`
   - `table_4_6_e2e_sum_baseline.csv`
   - `table_4_6_timeline_case_summary.csv`
   - `table_4_7_single_op_ablation_summary.csv`
4. Call out expected non-semantic differences:
   - path/root fields in manifests and summaries
   - compacted OOD generalization reference schema

## Known parity expectation

- Single-op fair-single metrics should match exactly.
- E2E metrics should match exactly.
- Ablation and timeline core metrics should match exactly.
- OOD reference content may differ in schema formatting even when numeric rows are preserved.

## Before finishing

1. Update the local worklog if the validation uncovered a new stable rule.
2. Commit repository changes in the nested `CPU_Perf_Model` repo.
