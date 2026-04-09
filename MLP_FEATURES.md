# MLP Feature Contract

本文档记录 `CPU_Perf_Model` 中默认 MLP 输入特征的稳定约定。

## 结论

- 默认 `single` MLP:
  输入特征就是下面这 30 个特征，即 6 个类别特征加 24 个数值特征。
- 默认 `classed` MLP:
  不是每个子模型都同时输入这 30 个特征。
  默认 `with_analytical` 分支下，所有子模型共享同一组 6 个类别特征，再按 `model_group` 从下面 24 个数值特征里选子集。

换句话说，你给出的这份列表与当前项目的默认 MLP 特征池是一致的；区别只在于：

- `single` MLP 使用这 30 个特征的并集。
- `classed` MLP 使用这 30 个特征池中的分组子集。

## 默认 Single MLP 输入特征

默认 fair single MLP 使用以下 30 个输入特征。

### 类别特征

| 特征名 | 含义 |
| --- | --- |
| `op_type` | ONNX 算子类型，用于静态路由和类内建模。 |
| `node_scope` | 节点所属的图内作用域或模块上下文，近似反映节点位置和调用背景。 |
| `node_name_normalized` | 归一化后的节点名，近似反映节点身份和固定 kernel/dispatch 模式。 |
| `arch_embedding_size` | DLRM embedding 维度配置。 |
| `arch_mlp_bot` | bottom MLP 结构配置。 |
| `arch_mlp_top` | top MLP 结构配置。 |

### 数值特征

| 特征名 | 含义 |
| --- | --- |
| `batch_size` | DLRM batch size。 |
| `num_indices_per_lookup` | 每次 lookup 的索引数配置。 |
| `num_threads` | intra-op 线程数。 |
| `inter_threads` | inter-op 线程数这种静态并发配置。 |
| `output_size` | 输出张量字节量。 |
| `activation_size` | 输入激活张量字节量。 |
| `parameter_size` | 参数张量字节量。 |
| `feat_io_bytes_sum` | 总 I/O 字节量，即 `output_size + activation_size + parameter_size`。 |
| `feat_lookup_count` | Gather 的真实请求元素数。优先由节点自身 indices tensor shape 推导；只有 shape 缺失时才回退到旧的全局配置近似。 |
| `ana_calib_mem_us` | 校准 analytical 访存主项时延。 |
| `feat_output_elements_per_batch` | 每个 batch 的输出元素规模。 |
| `ana_calib_total_us` | 校准 analytical 总时延。 |
| `feat_output_input_bytes_ratio` | 输出相对输入的比例。 |
| `feat_reduction_axes_count` | 被归约轴数量。 |
| `feat_reduction_work_items` | 归约/聚合类核心工作量。 |
| `feat_reduction_axes_product` | 被归约维度乘积。 |
| `feat_reduction_input_rank` | 归约前张量 rank。 |
| `feat_reduction_output_rank` | 归约后张量 rank。 |
| `feat_gemm_m` | Gemm/MatMul 的 M 维。 |
| `feat_gemm_n` | Gemm/MatMul 的 N 维。 |
| `feat_gemm_k` | Gemm/MatMul 的 K 维。 |
| `feat_gemm_mac_count` | 矩阵乘总 MAC 数。 |
| `feat_gemm_bytes_per_mac` | 每个 MAC 对应的字节开销。 |
| `ana_calib_compute_us` | 校准 analytical 计算主项时延。 |

## 默认 Classed MLP 输入特征

默认 `classed` MLP 在 `with_analytical` 分支下：

- 共享类别特征始终是这 6 个：
  `op_type`、`node_scope`、`node_name_normalized`、`arch_embedding_size`、`arch_mlp_bot`、`arch_mlp_top`
- 数值特征按 `model_group` 选子集。

### `gather`

`batch_size`、`num_indices_per_lookup`、`num_threads`、`inter_threads`、`output_size`、`activation_size`、`parameter_size`、`feat_io_bytes_sum`、`feat_lookup_count`、`ana_calib_mem_us`

### `layout_move`

`batch_size`、`num_threads`、`output_size`、`activation_size`、`feat_io_bytes_sum`、`feat_output_elements_per_batch`、`ana_calib_total_us`

### `view_meta`

`batch_size`、`num_threads`、`output_size`、`activation_size`

### `mixed_balanced`

`batch_size`、`num_threads`、`inter_threads`、`output_size`、`activation_size`、`feat_io_bytes_sum`、`feat_output_elements_per_batch`、`feat_output_input_bytes_ratio`、`feat_reduction_axes_count`、`feat_reduction_work_items`、`feat_reduction_axes_product`、`feat_reduction_input_rank`、`feat_reduction_output_rank`、`ana_calib_total_us`

### `compute_dominant`

`batch_size`、`num_threads`、`output_size`、`activation_size`、`parameter_size`、`feat_io_bytes_sum`、`feat_gemm_m`、`feat_gemm_n`、`feat_gemm_k`、`feat_gemm_mac_count`、`feat_gemm_bytes_per_mac`、`ana_calib_compute_us`

## 代码来源

- single MLP 的共享特征池并集构造：
  `cpu_perf_model/single_fair.py`
- classed MLP 的分组特征定义：
  `cpu_perf_model/classed/contracts.py`
- 训练时真正读取 `feature_columns.json` 的入口：
  `cpu_perf_model/train_mlp.py`
