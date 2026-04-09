# Machine Optimizer

`machine_optimizer/` 是 `CPU_Perf_Model` 下独立的新目录，用于做 `CPU` 最佳机型搜索，不修改现有根 `cli.py` 和 `cpu_perf_model/` 主链路。

运行入口固定为：

```bash
python ORT/CPU_Perf_Model/machine_optimizer/cli.py <subcommand> [args]
```

**可用子命令**

- `validate-config`
  只做配置加载、归一化和运行时路径解析，不执行搜索。适合先确认 `base_hardware`、`design_space`、`price_sheet` 是否合法，以及默认数据路径能否被自动发现。
- `sweep`
  从基线机型出发，对 `design_space` 里的每个参数分别做 one-factor sweep，输出参数曲线、单参数排序和候选打分结果。
- `search`
  执行完整迭代搜索。流程是 baseline 评分、one-factor sweep、TOP 参数排序、knee-point 锁定、邻域联合 refinement，最后产出最佳候选和报告。
- `report`
  对一个已经存在的 `run_dir` 重新生成汇总报告，不重新跑候选评分。适合只重建 `best_machine.json`、`candidate_scores.csv`、`optimization_summary.md` 等结果文件。
- `run`
  `search` 的别名，行为与 `search` 完全一致。

**核心输入**

- `--base-hardware`
  基线硬件画像。定义当前参考机型的完整硬件参数，包括 `numa_tile`、`host` 和 `cost` 三层。这些值一部分会直接注入建模链路，一部分会用于整机聚合和成本约束。
- `--design-space`
  搜索空间定义。每个可调参数用点路径表示，例如 `numa_tile.cpu_clock_ghz`、`numa_tile.l3_latency_cycles`、`host.total_memory_gb`，每个路径对应一组离散候选值。这里还可以覆盖约束上限、开启可选约束、配置搜索超参数。当前实现会拒绝不具备真实传播路径的“死变量”。
- `--price-sheet`
  价格表。当前支持 `cpu_cost_per_core`、`memory_cost_per_gb`、`ssd_cost_per_gb`、`system_base_cost`。优化器会根据候选机型自动换算出 `cpu_cost`、`memory_cost`、`ssd_cost` 和 `total_cost`。

运行时还支持以下常用覆盖参数：

- `--dataset-root`
  指向 `dataset_full.csv` 所在目录。未传入时，默认从 analytical manifest 自动推断。
- `--analytical-root`
  analytical 产物根目录。未传入时默认使用 `artifacts/latest/analytical_model`。
- `--analytical-parameters-json`
  analytical 参数 JSON。未传入时默认从 analytical 产物目录自动发现。
- `--single-model-dir`
  冻结 `single_fair` MLP 模型目录。未传入时优先从 `cpu_single_only_report_validation` 等默认目录发现。
- `--output-root`
  `machine_optimizer` 独立 artifact 根目录。未传入时默认使用 `artifacts/latest/machine_optimizer`。
- `--template-profile`
  基础 hardware profile 模板。优化器会基于该模板为每个候选生成临时 profile。
- `--split`
  评分用数据切分，默认是 `test`。
- `--provider`
  ONNX 推理 provider，默认是 `cpu`。
- `--infer-batch-size`
  冻结模型 inference 使用的 batch size，默认是 `4096`。
- `--run-id`
  手动指定输出运行目录名。
- `--force`
  即使已有缓存也重新计算候选中间产物。

**当前涉及的硬件参数**

优化器当前把硬件参数分为四类：直接输入、搜索候选、成本项和派生约束。

`base_hardware.numa_tile` 当前涉及：

- `architecture`
- `vendor`
- `model_name`
- `threads_per_core`
- `cores_per_tile`
- `cpu_clock_ghz`
- `l1i_kib_per_core`
- `l1d_kib_per_core`
- `l2_kib_per_core`
- `l3_mib_per_tile`
- `l1_latency_cycles`
- `l2_latency_cycles`
- `l3_latency_cycles`
- `memory_bandwidth_gb_s`
- `memory_latency_ns`
- `remote_memory_latency_ns`
- `simd_width_bits`
- `pipeline_width`
- `fp_latency_cycles_vector_sp_add`
- `cacheline_bytes`

其中：

- `cores_per_tile`、`cpu_clock_ghz`、`simd_width_bits`、`pipeline_width` 代表单 NUMA 的计算与执行宽度。
- `l1/l2/l3` 容量和 latency 代表 cache 层级能力。
- `memory_bandwidth_gb_s`、`memory_latency_ns`、`remote_memory_latency_ns` 代表 NUMA 内存侧能力。
- `fp_latency_cycles_vector_sp_add` 是当前 analytical 链路里显式使用的指令延时代理变量，对应向量 FP add latency。
- `architecture`、`vendor`、`model_name`、`threads_per_core`、`cacheline_bytes` 当前主要用于 profile 物化和上下文记录，不直接作为默认搜索维度。

`base_hardware.host` 当前涉及：

- `socket_count`
- `numa_tiles`
- `numa_tiles_per_socket`
- `total_memory_gb`
- `ssd_capacity_gb`
- `replica_memory_gb`
- `memory_bandwidth_gb_s_total`（可选，如果不提供则由 `numa_tiles * numa_tile.memory_bandwidth_gb_s` 推导）

其中：

- `numa_tiles` 和 `replica_memory_gb` 用于计算整机可部署副本数。
- `total_memory_gb`、`ssd_capacity_gb` 既可以作为搜索变量，也会进入容量与成本约束。
- `socket_count`、`numa_tiles_per_socket` 当前主要用于整机结构描述和输出解释。

`base_hardware.cost` 当前涉及：

- `cpu_cost`
- `memory_cost`
- `ssd_cost`

这三项通常不需要手填最终值；优化器会结合 `price_sheet` 自动计算。如果 `base_hardware.cost` 里提供了初始值，它会作为基线记录保留。

派生指标与当前实现的硬约束：

- `derived.replica_count`
- `derived.host_total_bandwidth_gb_s`
- `derived.total_cost`

默认启用的约束包括：

- `numa_tile.cpu_clock_ghz`
- `numa_tile.l1d_kib_per_core`
- `numa_tile.l2_kib_per_core`
- `numa_tile.l3_mib_per_tile`
- `numa_tile.l1_latency_cycles`
- `numa_tile.l2_latency_cycles`
- `numa_tile.l3_latency_cycles`
- `numa_tile.simd_width_bits`
- `numa_tile.pipeline_width`
- `host.total_memory_gb`
- `derived.replica_count`
- `derived.host_total_bandwidth_gb_s`
- `cost.cpu_cost`
- `cost.memory_cost`
- `cost.ssd_cost`
- `derived.total_cost`

contract 层仅保留接口、默认关闭的可选约束包括：

- `core_mem_ratio`
- `core_width_ratio`
- `single_core_compute_cap`

当前示例 `design_space` 实际在搜索的参数子集是：

- `numa_tile.cores_per_tile`
- `numa_tile.cpu_clock_ghz`
- `numa_tile.l1d_kib_per_core`
- `numa_tile.l2_kib_per_core`
- `numa_tile.l3_mib_per_tile`
- `numa_tile.l1_latency_cycles`
- `numa_tile.l2_latency_cycles`
- `numa_tile.l3_latency_cycles`
- `numa_tile.memory_bandwidth_gb_s`
- `numa_tile.memory_latency_ns`
- `numa_tile.simd_width_bits`
- `numa_tile.pipeline_width`
- `numa_tile.fp_latency_cycles_vector_sp_add`
- `host.numa_tiles`
- `host.total_memory_gb`
- `host.ssd_capacity_gb`

也就是说，README 里列出的硬件字段是“当前优化器支持并理解的全部字段”，而不是“默认示例一定都会扫到的字段”。

当前默认示例已经尽量贴近 `Requirements.md` 里的 CPU 约束优化口径：

- cache 容量、cache latency、memory bandwidth、memory latency、instruction width、instruction latency、CPU 频率、pipeline width 都已经进入搜索空间。
- `host.numa_tiles` 也进入了默认搜索空间，用于避免在固定 8 个 NUMA tile 时出现“核存比/核宽比无可行解”的空设计空间。
- `core_mem_ratio`、`core_width_ratio`、`single_core_compute_cap` 在示例配置中默认开启。
- `validate-config` 输出会附带 `cpu_requirement_alignment`，用于直接检查当前搜索变量和约束是否覆盖了 CPU requirement 的关键项。

**示例**

先做配置校验：

```bash
python ORT/CPU_Perf_Model/machine_optimizer/cli.py validate-config \
  --base-hardware ORT/CPU_Perf_Model/machine_optimizer/examples/base_hardware.json \
  --design-space ORT/CPU_Perf_Model/machine_optimizer/examples/design_space.json \
  --price-sheet ORT/CPU_Perf_Model/machine_optimizer/examples/price_sheet.json
```

这个命令会输出归一化后的配置摘要，以及自动解析到的 `dataset_root`、`analytical_parameters_json`、`single_model_dir`、`template_profile` 等运行时路径。它适合在正式跑搜索前先确认环境和配置契约。当前输出还会包含 `cpu_requirement_alignment`，可直接看到哪些 CPU requirement 已被搜索变量覆盖、哪些约束已经启用。

执行完整搜索：

```bash
python ORT/CPU_Perf_Model/machine_optimizer/cli.py search \
  --base-hardware ORT/CPU_Perf_Model/machine_optimizer/examples/base_hardware.json \
  --design-space ORT/CPU_Perf_Model/machine_optimizer/examples/design_space.json \
  --price-sheet ORT/CPU_Perf_Model/machine_optimizer/examples/price_sheet.json
```

这个命令会跑完整 `Analytical + Single MLP + Pipeline` 评分链路，产出单参数曲线、候选打分表、Pareto 前沿、最佳机型 JSON 和最终总结文档。默认输出目录是：

```text
ORT/CPU_Perf_Model/artifacts/latest/machine_optimizer/<run_id>/
```

对已有运行目录重新生成报告：

```bash
python ORT/CPU_Perf_Model/machine_optimizer/cli.py report \
  --run-dir ORT/CPU_Perf_Model/artifacts/latest/machine_optimizer/search_YYYYMMDD_HHMMSS
```

这个命令不会重新执行候选评分，只会根据已有结果文件重建汇总产物。

**默认行为**

- 自动复用 `CPU_Perf_Model/artifacts/latest/analytical_model` 的固定 analytical 参数。
- 自动从 analytical manifest 推断 dataset 根目录。
- 优先复用 `cpu_single_only_report_validation` 下的冻结 `single_fair` 模型。
- 候选工作目录写到 `artifacts/latest/machine_optimizer/<run_id>/work/<candidate_id>/`。

**输出文件**

- `best_machine.json`
- `candidate_scores.csv`
- `pareto_front.csv`
- `constraint_audit.csv`
- `parameter_curves/*.csv`
- `optimization_summary.md`

**说明**

- v1 只做 `CPU` 机型优化，不接入 `910B/310P` 联合优化。
- 机型目标函数采用 `Analytical + Single MLP + Pipeline` 链路。
- 整机吞吐按“单 NUMA 副本复制到整机”的口径聚合。
