# Standalone Op Dataset Contract

目标：让独立于 DLRM 的单算子 sweep 数据，仍然能够直接进入 `CPU_Perf_Model` 的 `dataset -> analytical -> mlp` 链路，而不改 downstream 训练格式。

## 入口

使用 `source-manifest` 驱动数据发现：

```bash
python ORT/CPU_Perf_Model/cli.py dataset \
  --source-manifest ORT/CPU_Perf_Model/examples/standalone_source_manifest.json \
  --output-dir ORT/CPU_Perf_Model/artifacts/latest/standalone_dataset
```

manifest 模式下，builder 不再要求数据必须位于 `features_extensible_case_*` / `sweep_runs_extensible_*`。

如果希望直接生成 standalone 单算子 sweep source，再自动汇总成兼容数据集，可使用：

```bash
python ORT/CPU_Perf_Model/cli.py standalone \
  --output-root ORT/CPU_Perf_Model/artifacts/latest/standalone_sources \
  --ops all \
  --sweep-config ORT/CPU_Perf_Model/configs/standalone_op_sweep.default.json \
  --numa-node 0 \
  --thread-values 1,2,4,8 \
  --max-combos-per-op 32 \
  --num-batches 5 \
  --dataset-output-dir ORT/CPU_Perf_Model/artifacts/latest/standalone_dataset_all_ops
```

这个命令会：

1. 为当前支持的 standalone op family 生成单算子 ONNX
2. 运行 ORT CPU profiling
3. 导出 `features/`、`op_shapes/`、`onnx_profiles/`、`logs/`
4. 自动写出 `standalone_source_manifest.json`
5. 将实际使用的 sweep 配置快照落盘为 `standalone_sweep_config_resolved.json`
6. 可选继续构建最终 `dataset_full.csv`

默认情况下，`cli.py standalone` 现在会强制使用：

- `numactl --cpunodebind=<node> --membind=<node>`

也就是不仅把执行线程限制在单个 NUMA node，还把内存分配固定在同一个 node，避免“建模口径是 single-NUMA，但实际执行被 OS 调度到跨 NUMA”这种污染。默认 node 是 `0`，可通过：

- `--numa-node <id>`

切换到其他本地 NUMA node；如果确实想关闭强制单 NUMA 约束，可显式传：

- `--numa-node -1`

实际生效的 NUMA 绑定信息会写进：

- `standalone_sweep_summary.json`
- 每个 combo 的 `logs/<combo>/run_ort.log`

## Sweep Config

standalone 参数范围不再写死在 Python 中，默认配置放在：

- `ORT/CPU_Perf_Model/configs/standalone_op_sweep.default.json`

如果想直接使用更激进的高泛化预设，可用：

- `ORT/CPU_Perf_Model/configs/standalone_op_sweep.generalization_strong.yaml`
- `ORT/CPU_Perf_Model/examples/run_standalone_generalization_strong.sh`

如果你要把 standalone 数据和：

- `ORT/single_op_stage1_mlp/artifacts/latest/dataset_all_78910_nodrop`

合并训练，并且希望：

- standalone 规模明显更大
- 尽量避开 DLRM 数据里已经覆盖过的 `(batch_size, num_indices_per_lookup)` 支持域

则优先使用：

- `ORT/CPU_Perf_Model/configs/standalone_op_sweep.merge_ready.yaml`
- `ORT/CPU_Perf_Model/examples/generate_merge_ready_standalone_config.py`
- `ORT/CPU_Perf_Model/examples/run_standalone_merge_ready.sh`

`cli.py standalone` 支持：

- `--sweep-config <path>`
- `--numa-node <id>`
  - 默认 `0`
  - 通过 `numactl --cpunodebind --membind` 强制单 NUMA 启动
  - 传 `-1` 可关闭

配置文件支持：

- `.json`
- `.yaml`
- `.yml`

推荐做法是：

1. 保留仓库里的默认 JSON 作为基线。
2. 高泛化训练直接切到 `generalization_strong.yaml`。
3. 再按实验需要写一个只覆盖部分算子的 override YAML/JSON。
4. 运行时通过 `--sweep-config` 传入，runner 会先加载默认配置，再做递归覆盖。

`generalization_strong.yaml` 相比默认配置，主要增强了：

- `Add/Mul`: 更多 rank 和 broadcast pattern
- `Relu/Sigmoid/Shape`: 更多 tensor 尺寸层级，覆盖更宽 working set
- `MatMul/Gemm`: 增加 square / skinny / tall / wide 多种矩阵形状
- `Concat/Transpose`: 增加更多 axis 和 layout pattern
- `Flatten/Reshape/Unsqueeze`: 增加更多结构变换模式
- `ReduceSum`: 增加更多 axis 组合和 `keepdims` 变化
- `Gather`: 扩大 `table_size / dim / batch_size / lookup_count` 的笛卡尔覆盖

例如，只想扩 `Gather` 和 `MatMul` 的范围，可以写：

```yaml
ops:
  Gather:
    configs:
      - table_size: 4096
        dim: 64
        batch_size: 128
        lookup_count: 16
      - table_size: 65536
        dim: 256
        batch_size: 2048
        lookup_count: 128
  MatMul:
    dims:
      - m: 128
        k: 64
        n: 32
      - m: 2048
        k: 512
        n: 128
```

然后执行：

```bash
python ORT/CPU_Perf_Model/cli.py standalone \
  --output-root ORT/CPU_Perf_Model/artifacts/latest/standalone_sources_custom \
  --ops Gather MatMul \
  --sweep-config /path/to/standalone_override.yaml \
  --numa-node 0 \
  --thread-values 1,2,4,8 \
  --max-combos-per-op 64 \
  --dataset-output-dir ORT/CPU_Perf_Model/artifacts/latest/standalone_dataset_custom
```

如果你当前目标就是尽快构建一套“别人不容易挑 coverage 毛病”的训练集，建议直接跑仓库里现成的高泛化脚本：

```bash
bash ORT/CPU_Perf_Model/examples/run_standalone_generalization_strong.sh
```

它默认会使用：

- `configs/standalone_op_sweep.generalization_strong.yaml`
- `--numa-node 0`
- `--thread-values 1,2,4,8,16`
- `--max-combos-per-op 96`
- `--warmup-runs 2`
- `--num-batches 5`

如果你当前目标是“和 `dataset_all_78910_nodrop` 合并训练，同时尽量少重复它已有支持域”，建议直接跑 merge-ready 脚本：

```bash
bash ORT/CPU_Perf_Model/examples/run_standalone_merge_ready.sh
```

这条脚本会先：

1. 读取 `dataset_all_78910_nodrop/dataset_full.csv`
2. 提取其中已有的 `(batch_size, num_indices_per_lookup)` 组合
3. 生成一个更大规模的 standalone sweep 配置
4. 在生成配置时尽量过滤这些已覆盖组合
5. 再启动 standalone sweep 和 dataset builder

默认输出：

- source root:
  - `ORT/CPU_Perf_Model/artifacts/latest/standalone_sources_merge_ready`
- dataset root:
  - `ORT/CPU_Perf_Model/artifacts/latest/standalone_dataset_merge_ready`

默认运行参数：

- `--numa-node 0`
- `--thread-values 1,2,4,8,16`
- `--max-combos-per-op 0`
  - 表示不再额外截断，直接使用生成脚本产出的完整大配置
- `--warmup-runs 2`
- `--num-batches 5`

## Manifest Schema

manifest 可以是 JSON array，也可以是：

```json
{
  "sources": [
    {
      "...": "..."
    }
  ]
}
```

每个 source 支持这些字段：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `source_name` | 是 | 数据源名，进入最终数据集的 `source_name`。 |
| `feature_root` | 是 | 存放每个 combo feature CSV 的目录。 |
| `case_id` | 否 | 最终数据集里的 `case_id`。默认等于 `source_name`。 |
| `source_mode` | 否 | 最终数据集里的 `source_mode`。建议对独立算子使用 `standalone`。 |
| `feature_glob` | 否 | 用来发现 feature CSV 的 glob。默认 `bs*_nip*.csv`。 |
| `sweep_dir` | 否 | 若目录结构与旧 case 完全一致，可直接给 sweep 根目录，自动推导 `op_shapes/`、`onnx_profiles/`、`logs/`。 |
| `op_shapes_root` | 否 | `op_shapes_*.csv` 所在目录。若未显式提供且给了 `sweep_dir`，默认用 `<sweep_dir>/op_shapes`。 |
| `profile_root` | 否 | `<combo>/branch_parallel_op_timeline.csv` 所在根目录。若未显式提供且给了 `sweep_dir`，默认用 `<sweep_dir>/onnx_profiles`。 |
| `log_root` | 否 | `<combo>/run_ort.log` 所在根目录。若未显式提供且给了 `sweep_dir`，默认用 `<sweep_dir>/logs`。 |

## 每个 Combo 至少需要什么

对每个 combo，builder 现在仍然需要三类输入：

1. `feature_root/<combo>.csv`
2. `op_shapes_root/op_shapes_<batch>_<nip>.csv`
3. `profile_root/<combo>/branch_parallel_op_timeline.csv`

可选：

4. `log_root/<combo>/run_ort.log`

如果 feature CSV 中已经包含 `num_threads`，则 `run_ort.log` 可以缺失；否则 builder 会尝试从日志里的 `Intra threads:` 恢复。

## Feature CSV Contract

`feature_root/<combo>.csv` 不需要已经是最终训练集格式，但至少要能让 `dataset_builder.py` 识别这些原始字段中的一部分：

- `batch_size`
- `num_indices_per_lookup`
- `arch_embedding_size`
- `arch_mlp_bot`
- `arch_mlp_top`
- `node_idx`
- `node_name`
- `op_type`
- `trace_op_name`
- `num_threads`
- `has_cpu_profile`
- `dur_us`
- `output_size`
- `activation_size`
- `parameter_size`

如果是 no-trace 路径，最接近现有 contract 的做法是直接复用或仿照：

- `ORT/onnx_operator_analysis/build_training_features_no_trace.py`

也就是说，独立算子 sweep 结束后，先把 profile 聚合成一张“一行一个 op”的 feature CSV，再交给 `CPU_Perf_Model` 的 dataset builder。

如果希望后续直接进入 `cross_hw_v2` 的 zero-shot / few-shot / uncertainty 评估，建议在 feature CSV 或其 sidecar 汇总结果中额外稳定提供这些字段：

- hardware identity:
  - `hardware_id`
  - `hardware_family`
  - `hardware_profile_name`
  - `backend_family`
- op attrs:
  - `op_attrs_json`
  - `attr_axis`
  - `attr_perm_json`
  - `attr_axes_json`
  - `attr_keepdims`
- Gather 专属统计:
  - `gather_unique_idx_count`
  - `gather_working_set_eff_bytes`

这些字段的设计原则是：

- `hardware_*` 用于跨硬件分组、leave-one-hardware-out 协议和 zero-shot/few-shot 标识，不参与旧 analytical 主链的稳定输入契约。
- `op_attrs_json` 保留完整 attrs 原文，便于后续兼容新算子或补充规则。
- `attr_*` 是常用结构属性的拆列版本，方便 `Transpose`、`Concat`、`ReduceSum` 等算子直接读取。
- `gather_*` 优先写真实统计；若老数据没有这些列，`cross_hw_v2` 会退回 shape-based fallback。

## 保持下游兼容的关键点

最终训练仍依赖这些 builder 生成的列：

- metadata:
  - `row_uid`
  - `case_id`
  - `source_name`
  - `source_mode`
  - `combo`
  - `sample_group`
  - `hardware_id`
  - `hardware_family`
  - `hardware_profile_name`
  - `backend_family`
- categorical features:
  - `op_type`
  - `node_scope`
  - `node_name_normalized`
  - `arch_embedding_size`
  - `arch_mlp_bot`
  - `arch_mlp_top`
- structural attrs / metadata passthrough:
  - `op_attrs_json`
  - `attr_axis`
  - `attr_perm_json`
  - `attr_axes_json`
  - `attr_keepdims`
  - `gather_unique_idx_count`
  - `gather_working_set_eff_bytes`
- numeric features:
  - 由 `feature_engineering.py` 和 analytical 特征构造自动补齐
- labels:
  - `label_operator_actual_dur_us`
  - `label_operator_residual_log`

因此 standalone 路径的核心原则是：

- 让独立算子数据在进入 dataset builder 前，至少具备“节点名 + op 类型 + shape/profile sidecar + 标签时间线”这套最低契约。
- 不要直接绕过 dataset builder 手工拼最终训练 CSV；否则很容易和当前 feature contract 漂移。

## 推荐做法

为了提高算子泛化性，建议把 standalone sweep 按 `op_type` 拆成多个 source：

- `standalone_gather_*`
- `standalone_reducesum_*`
- `standalone_gemm_*`
- `standalone_concat_*`

每个 source 内部系统性扩展：

- 输入 rank / 维度组合
- reduction axes / concat axis
- M/N/K 或 lookup count
- 数据大小与 working set 跨 L1/L2/L3/DRAM
- 线程数
- 不同 provider / kernel path

只要最终 sidecar 落盘满足上面的 contract，`CPU_Perf_Model` 后续训练代码不需要改。
