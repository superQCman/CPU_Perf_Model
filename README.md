# CPU_Perf_Model

`CPU_Perf_Model` 是 ORT CPU 性能建模的自包含交付目录，统一收口以下链路：

- 数据构建 / 数据复用
- analytical model 训练 / 固定参数推理
- MLP single / classed 训练 / 固定模型推理
- static pipeline 评估
- CPU single-only 报告生成

主入口：

```bash
python ORT/CPU_Perf_Model/cli.py <subcommand> [args]
```

可用子命令：

- `dataset`
- 构建或复用单算子数据集，输出 `dataset_full.csv`、`train/val/test.csv`、`feature_columns.json` 和 `manifest.json`。适合在已有 case/profile 数据上重新整理训练数据，或者直接把既有数据集接到后续链路。
- `analytical`
- analytical model 入口。`train` 模式会先做固定 `7:3 grouped holdout` 评测，再对全量数据重拟合并固化 deploy 参数；`infer` 模式直接加载已有固定参数做特征导出和推理。
- `mlp`
- MLP 入口，支持 `single` 和 `classed` 两个 family，以及 `train` / `infer` 两种模式。`train` 会训练并固定模型参数，`infer` 会直接加载冻结模型生成预测结果。
- `pipeline`
- 静态 pipeline 聚合入口，消费单算子预测结果、`op_shapes` 和 timeline/sweep 信息，输出整图 `full_combo_metrics.csv`、`partial_combo_metrics.csv` 和 `summary.json`。
- `report`
- 生成 CPU single-only 交付报告，整理 tables、figures、single-op/e2e summaries 和 draft 文稿。这个命令默认读取前面几个阶段已经准备好的 artifact。
- `run`
- 全链路串行入口，从 dataset 到 report 一次跑完。适合做完整复现或交付时的一键执行。

常用示例：

```bash
python ORT/CPU_Perf_Model/cli.py dataset \
  --output-dir ORT/CPU_Perf_Model/artifacts/latest/dataset_all_78910_nodrop \
  --profile-instability-threshold 2.0
```

这个示例用于重新整理数据集。若不显式传 `--dataset-root`，命令会按默认 case/profile 来源构建数据，并把规范化后的数据集写到 `--output-dir`。

```bash
python ORT/CPU_Perf_Model/cli.py analytical \
  --dataset-root ORT/CPU_Perf_Model/artifacts/latest/dataset_all_78910_nodrop \
  --output-dir ORT/CPU_Perf_Model/artifacts/latest/analytical_model
```

这个示例使用现成数据集训练 analytical model。输出目录里会包含 `evaluation_metrics.json`、`evaluation_parameters.json`、`deploy/full_data_parameters.json`、`analytical_features_full.csv` 等结果，其中 `deploy/` 下的参数可直接给后续部署推理使用。

```bash
python ORT/CPU_Perf_Model/cli.py mlp \
  --family single \
  --mode train \
  --dataset-root ORT/CPU_Perf_Model/artifacts/latest/dataset_all_78910_nodrop \
  --analytical-root ORT/CPU_Perf_Model/artifacts/latest/analytical_model
```

这个示例训练 single MLP。训练完成后会固化模型、preprocessor 和预测结果，便于后续直接推理或送入 pipeline。若切换到 `--family classed`，则会走 classed MLP 的数据组装、分组训练和合并预测流程。

```bash
python ORT/CPU_Perf_Model/cli.py pipeline \
  --family single \
  --classed-data-root ORT/CPU_Perf_Model/artifacts/latest/classed_mlp_with_analytical \
  --single-model-root ORT/CPU_Perf_Model/artifacts/latest/single_mlp_fair
```

这个示例基于 single MLP 的单算子预测运行静态 pipeline 聚合，输出整图预测结果。若使用 classed MLP，可改成传入 classed 模型根目录，让 pipeline 消费合并后的 classed predictions。

```bash
python ORT/CPU_Perf_Model/cli.py report
```

这个示例直接基于默认 artifact 根目录生成报告。适合前面几个阶段都已经完成、只需要重新整理表图和 draft 的场景。

```bash
python ORT/CPU_Perf_Model/cli.py run \
  --dataset-root /data/qc/dlrm/ORT/single_op_stage1_mlp/artifacts/latest/dataset_all_78910_nodrop \
  --mlp-family single
```

这个示例执行完整链路，但复用现有数据集作为起点，避免重复做 dataset build。通常这是最省事的复现方式：指定数据集，选定 single 或 classed MLP family，然后让工具自动完成 analytical、MLP、pipeline 和 report。

硬件参数接口：

- 通过 `--hardware-json <path>` 传入 JSON。
- CLI 会把 JSON 落成当前阶段的 `hardware_profile_resolved.yaml`，并在 manifest 中记录输入快照。

如果不传 `--hardware-json`，命令会使用默认硬件画像。需要迁移到其他机器或改动缓存/带宽/核数参数时，建议显式传入 JSON，这样每个阶段的 artifact 都会记录本次使用的硬件配置，方便复现实验来源。

默认 artifact 根目录：

- `ORT/CPU_Perf_Model/artifacts/latest/dataset_all_78910_nodrop`
- `ORT/CPU_Perf_Model/artifacts/latest/analytical_model`
- `ORT/CPU_Perf_Model/artifacts/latest/classed_mlp_with_analytical`
- `ORT/CPU_Perf_Model/artifacts/latest/single_mlp_fair`
- `ORT/CPU_Perf_Model/artifacts/latest/cpu_pipeline_eval`
- `ORT/CPU_Perf_Model/artifacts/latest/cpu_single_only_report`
