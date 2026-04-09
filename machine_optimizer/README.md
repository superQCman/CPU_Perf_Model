# Machine Optimizer

`machine_optimizer/` 是 `CPU_Perf_Model` 下独立的新目录，用于做 `CPU` 最佳机型搜索，不修改现有根 `cli.py` 和 `cpu_perf_model/` 主链路。

运行入口固定为：

```bash
python ORT/CPU_Perf_Model/machine_optimizer/cli.py <subcommand> [args]
```

可用子命令：

- `validate-config`
- `sweep`
- `search`
- `report`
- `run`

核心输入有三类：

- `--base-hardware`
- `--design-space`
- `--price-sheet`

常用示例：

```bash
python ORT/CPU_Perf_Model/machine_optimizer/cli.py validate-config \
  --base-hardware ORT/CPU_Perf_Model/machine_optimizer/examples/base_hardware.json \
  --design-space ORT/CPU_Perf_Model/machine_optimizer/examples/design_space.json \
  --price-sheet ORT/CPU_Perf_Model/machine_optimizer/examples/price_sheet.json
```

```bash
python ORT/CPU_Perf_Model/machine_optimizer/cli.py search \
  --base-hardware ORT/CPU_Perf_Model/machine_optimizer/examples/base_hardware.json \
  --design-space ORT/CPU_Perf_Model/machine_optimizer/examples/design_space.json \
  --price-sheet ORT/CPU_Perf_Model/machine_optimizer/examples/price_sheet.json
```

默认行为：

- 自动复用 `CPU_Perf_Model/artifacts/latest/analytical_model` 的固定 analytical 参数。
- 自动从 analytical manifest 推断 dataset 根目录。
- 优先复用 `cpu_single_only_report_validation` 下的冻结 `single_fair` 模型。
- 候选工作目录写到 `artifacts/latest/machine_optimizer/<run_id>/work/<candidate_id>/`。

当前约束实现：

- 默认启用：频率、cache 容量、cache latency、SIMD 位宽、pipeline width、总内存、总带宽、分项成本、总成本。
- 仅保留接口、默认关闭：`core_mem_ratio`、`core_width_ratio`、`single_core_compute_cap`。

输出文件：

- `best_machine.json`
- `candidate_scores.csv`
- `pareto_front.csv`
- `constraint_audit.csv`
- `parameter_curves/*.csv`
- `optimization_summary.md`

说明：

- v1 只做 `CPU` 机型优化，不接入 `910B/310P` 联合优化。
- 机型目标函数采用 `Analytical + Single MLP + Pipeline` 链路。
- 整机吞吐按“单 NUMA 副本复制到整机”的口径聚合。
