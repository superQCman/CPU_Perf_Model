# Cross-Hardware Analytical V2

这套实现是 `CPU_Perf_Model` 现有 analytical 主链之外的一条并行实验路径，目标是：

- zero-shot 优先
- few-shot 只允许极少量全局校准
- 真机微基准是可选 override，而不是必需输入

核心入口：

- `scripts/build_hw_signature.py`
- `scripts/run_zero_shot_eval.py`
- `scripts/run_few_shot_eval.py`
- `scripts/run_uncertainty_eval.py`
- `scripts/run_leave_one_hardware_out.py`
- `scripts/run_graph_eval.py`
- `scripts/validate_zero_shot_contract.py`
- `scripts/run_family_onboarding_eval.py`

补充文档：

- `ANALYTICAL_V2_IMPLEMENTATION_AND_ZERO_SHOT_VALIDATION.md`
- `FAMILY_PRIOR_ONBOARDING_VALIDATION.md`

最小 zero-shot 示例：

```bash
python ORT/CPU_Perf_Model/cross_hw_v2/scripts/run_zero_shot_eval.py \
  --dataset-csv /data/qc/dlrm/ORT/single_op_stage1_mlp/artifacts/latest/dataset_all_78910_nodrop/dataset_full.csv \
  --hardware-profile /data/qc/dlrm/ORT/CPU_Perf_Model/cpu_perf_model/hardware_profile/kunpeng920_single_numa.yaml \
  --output-dir /tmp/cross_hw_v2_zero_shot
```

few-shot 示例：

```bash
python ORT/CPU_Perf_Model/cross_hw_v2/scripts/run_few_shot_eval.py \
  --dataset-csv /data/qc/dlrm/ORT/single_op_stage1_mlp/artifacts/latest/dataset_all_78910_nodrop/dataset_full.csv \
  --hardware-profile /data/qc/dlrm/ORT/CPU_Perf_Model/cpu_perf_model/hardware_profile/kunpeng920_single_numa.yaml \
  --output-dir /tmp/cross_hw_v2_few_shot \
  --k 16
```

注意：

- `run_zero_shot_eval.py` 现在是严格 `spec_only` 路线，不接受 measured override。
- 如果提供真机微基准汇总结果，只能走非 zero-shot 路线，例如 `build_hw_signature.py --measured-override ...` 或 few-shot / uncertainty 分析路径。
- 如果是新的 hardware family，希望把 family prior 从 generic bootstrap 搜到新的冻结 entry，请走 `run_family_onboarding_eval.py`。
