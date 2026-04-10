# Family Prior Onboarding Validation

## 1. Why This Validation Exists

当前 `cross_hw_v2` 的 strict zero-shot 路线已经可以做到：

- 部署时不读取目标机 label
- 不做目标机校准
- 只用 `hardware_profile + family_prior`

但如果 `family_prior` 只是手写常数表，别人很自然会质疑：

- 这些值是不是拍脑袋写的
- 换一个新 hardware family 时还能不能迁移

这一轮验证回答的是另一个问题：

`如果把 family prior 改成“理论/经验给范围 + bounded search onboarding”，还能不能保住现在的精度？`

答案是：可以，至少在当前 Kunpeng-920 family 的 held-out 部署验证上，精度基本保住了。

## 2. What Is Being Validated

这里验证的不是 strict cold-start zero-shot，而是：

1. 把目标 family 当作“新 family”
2. 先不用现有 `FAMILY_PRIOR_TABLE` 里的 family-specific entry
3. 只用 `DEFAULT_PRIOR` 作为 generic bootstrap
4. 从 train split 里抽一个很小的结构化 onboarding 集
5. 在有物理/经验边界的参数范围内做一次 bounded search
6. 冻结搜索得到的 family prior
7. 用冻结 prior 在 test split 上部署预测

也就是说，这里验证的是：

`new-family onboarding -> freeze prior -> zero-shot deployment on held-out rows`

而不是：

`完全没有任何 onboarding 的 cold-start strict zero-shot`

## 3. Search Space Source

搜索空间定义在：

- [family_priors.py](/data/qc/dlrm/ORT/CPU_Perf_Model/cross_hw_v2/models/family_priors.py)

入口函数：

- `onboarding_search_space(num_cores)`

当前第一版只搜索实际主导 `operators_v2.py` 误差的那部分 family-level proxy 参数，例如：

- `rho_copy_inf`
- `tau_dispatch`
- `reduce_threads_sat`
- `reduce_mem_gain`
- `relu_threads_sat`
- `relu_bw_gain`
- `rho_relu_inf`
- `tau_relu_start`
- `rho_sigmoid_inf`
- `rho_sigmoid_compute`
- `sigmoid_total_scale`
- `concat_total_scale`
- `meta_base_scale`
- `meta_thread_ratio_gain`
- `m_stride`
- `M50 / N50 / K50`
- `rho_tiny_inf`

每个参数都带：

- `center`
  - 取自 generic bootstrap prior
- `lower / upper`
  - 有界搜索范围
- `transform`
  - `linear` 或 `log`
- `rationale`
  - 为什么这个量应落在这个范围

这不是完整的 learned meta-model，但已经不是“手填一个固定点然后不解释”。

### 3.1 Current Parameter Range Table

下表对应当前 `onboarding_search_space()` 的可搜索参数。`center` 默认取 generic bootstrap prior；如果 bootstrap 值落在可行区间外，则先投影到最近边界。`range` 是 bounded search 的允许区间；`transform` 说明搜索是在 `linear` 还是 `log` 空间里做。

| Parameter | Meaning | Center | Range | Transform | Main Families |
| --- | --- | ---: | --- | --- | --- |
| `rho_copy_inf` | copy-like 持续带宽分数 | `0.18` | `0.08 ~ 0.22` | `linear` | `Concat`, `Transpose`, `ReduceSum` |
| `tau_dispatch` | 小 copy/control launch 开销，单位 `us` | `20.0` | `2.0 ~ 24.0` | `linear` | `Concat` |
| `reduce_threads_sat` | reduction memory 扩展的线程饱和点 | `4.0` | `1.5 ~ min(num_cores, 8)` | `linear` | `ReduceSum` |
| `reduce_mem_gain` | reduction memory proxy 的温和乘法修正 | `1.0` | `0.9 ~ 1.3` | `linear` | `ReduceSum` |
| `relu_threads_sat` | `Relu` memory 扩展的线程饱和点 | `8.0` | `2.0 ~ min(num_cores, 12)` | `linear` | `Relu` |
| `relu_bw_gain` | `Relu` memory inflation 系数 | `1.0` | `0.8 ~ 1.8` | `linear` | `Relu` |
| `rho_relu_inf` | `Relu` 有效带宽分数 | `0.02` | `0.02 ~ 0.30` | `linear` | `Relu` |
| `tau_relu_start` | `Relu` 小张量 startup 开销，单位 `us` | `0.0` | `0.0 ~ 4.0` | `linear` | `Relu` |
| `rho_sigmoid_inf` | `Sigmoid` memory-side 带宽分数 | `0.04` | `0.005 ~ 0.08` | `log` | `Sigmoid` |
| `rho_sigmoid_compute` | `Sigmoid` compute proxy 效率 | `1e-4` | `5e-5 ~ 8e-3` | `log` | `Sigmoid` |
| `sigmoid_total_scale` | `Sigmoid` 总时长温和修正 | `1.0` | `0.5 ~ 1.2` | `linear` | `Sigmoid` |
| `concat_total_scale` | `Concat` 总时长温和修正 | `1.0` | `0.8 ~ 1.4` | `linear` | `Concat` |
| `meta_base_scale` | `Meta` 基础 floor 缩放 | `1.0` | `0.6 ~ 1.2` | `linear` | `Meta` |
| `meta_thread_ratio_gain` | `Meta` 随 active-thread-ratio 膨胀的 gain | `0.0` | `0.0 ~ 3.0` | `linear` | `Meta` |
| `m_stride` | `Transpose` stride proxy 缩放项 | `0.5` | `0.02 ~ 0.5` | `linear` | `Transpose` |
| `M50` | `Gemm` 在 `M` 维上的饱和拐点 | `32.0` | `32.0 ~ 192.0` | `linear` | `Gemm` |
| `N50` | `Gemm` 在 `N` 维上的饱和拐点 | `0.0` | `0.0 ~ 32.0` | `linear` | `Gemm` |
| `K50` | `Gemm` 在 `K` 维上的饱和拐点 | `64.0` | `16.0 ~ 96.0` | `linear` | `Gemm` |
| `rho_tiny_inf` | `MatMul`/tiny GEMM 的持续利用率 proxy | `0.30` | `0.12 ~ 0.35` | `linear` | `MatMul` |

这些区间的设计原则是：

- `rho_*` / `*_scale` / `*_gain`
  - 只允许做有物理意义的温和比例修正，不允许把公式推到完全不同的 regime
- `threads_sat`
  - 上界受核数约束，但仍刻意限制在“中等线程数即可饱和”的合理区间
- `tau_*`
  - 保持在低微秒到低双位数微秒量级，避免把 predictor 退化成纯常数模型
- `M50/N50/K50`
  - 只允许在 tile-like knee 的尺度上调整，不允许扩大到任意矩阵维度
- `log` 搜索
  - 只用于本身跨度大、且数值始终为正的小量，例如 `rho_sigmoid_inf`、`rho_sigmoid_compute`

## 4. Validation Protocol

验证脚本：

- [run_family_onboarding_eval.py](/data/qc/dlrm/ORT/CPU_Perf_Model/cross_hw_v2/scripts/run_family_onboarding_eval.py)

本次实际验证命令：

```bash
python /data/qc/dlrm/ORT/CPU_Perf_Model/cross_hw_v2/scripts/run_family_onboarding_eval.py \
  --dataset-csv /data/qc/dlrm/ORT/CPU_Perf_Model/artifacts/latest/cross_hw_v2_backfill/dataset_all_78910_nodrop_expected.csv \
  --hardware-profile /data/qc/dlrm/ORT/CPU_Perf_Model/cpu_perf_model/hardware_profile/kunpeng920_single_numa.yaml \
  --output-dir /data/qc/dlrm/ORT/CPU_Perf_Model/artifacts/latest/cross_hw_v2_family_onboarding_validation_kunpeng920
```

协议固定为：

1. 用 profile 构建原始 signature
2. 丢弃已有 family-specific prior，退回 `generic_bootstrap`
3. 在 `train` split 中按 `op_type` 均匀抽 `8` 条，共 `112` 条 onboarding rows
4. 用 bounded search 搜 family prior
   - `180` 次随机采样
   - `4` 轮坐标收缩
   - 目标函数：
     - `overall MAPE + 0.25 * worst-family MAPE`
5. 冻结搜索后的 prior
6. 在 `test` split 上评估冻结 prior

## 5. Result

结果总览在：

- [summary.json](/data/qc/dlrm/ORT/CPU_Perf_Model/artifacts/latest/cross_hw_v2_family_onboarding_validation_kunpeng920/summary.json)
- [parameter_table.csv](/data/qc/dlrm/ORT/CPU_Perf_Model/artifacts/latest/cross_hw_v2_family_onboarding_validation_kunpeng920/parameter_table.csv)
- [search_trace.json](/data/qc/dlrm/ORT/CPU_Perf_Model/artifacts/latest/cross_hw_v2_family_onboarding_validation_kunpeng920/search_trace.json)

关键结果：

- generic bootstrap, cold-start test:
  - `MAPE = 1.9224`
  - `DWRE = 0.2148`
- bounded onboarding 后冻结 prior, held-out test:
  - `MAPE = 0.1942`
  - `DWRE = 0.1147`

对照当前已经存在的 hard-coded family prior zero-shot 结果：

- [metrics.json](/data/qc/dlrm/ORT/CPU_Perf_Model/artifacts/latest/cross_hw_v2_backfill_eval_tuned6/zero_shot_test/metrics.json)
  - `MAPE = 0.1874`
  - `DWRE = 0.1138`

也就是说：

- 从 generic bootstrap 到 onboarding prior，test MAPE 从 `1.9224` 降到 `0.1942`
- 与当前 hard-coded prior 的差距只剩：
  - `0.1942 - 0.1874 = 0.0068`

这说明：

`只要 family onboarding 做得合理，“范围 + 搜索”可以把精度基本拉回当前 hand-tuned prior 的水平。`

## 6. What This Means Operationally

更合理的工程口径应该是：

### New family / major microarchitecture change

需要一次 offline family onboarding：

- 用少量结构化真机样本
- 在有界搜索空间内确定 family prior
- 冻结成新的 family entry

### Same family, small configuration change

不重做 family prior 搜索：

- 只更新 `spec_derived`
  - 频率
  - 核数
  - cache 容量/延迟
  - memory bandwidth
- 如果还需要进一步贴合，可以只做 very-light `beta_*` 微调

这比“每到一台新机器就重拟合整套模型”稳定得多，也比“永远维护一张手写常数表”可解释得多。

## 7. Important Boundary

这次验证说明的是：

- 当前 `family prior` 可以改造成 `range + bounded search` 方案
- 这样做后，当前 family 上的 held-out test 精度仍能接近当前最好水平

这次验证没有说明的是：

- 所有未来 family 都已经被同等强度验证
- 只靠 generic bootstrap 而完全不做 onboarding 就一定够用

真正的跨 family 结论仍然需要：

- 多硬件数据
- leave-one-hardware-out / leave-one-family-out 协议

所以当前最严谨的结论是：

`strict zero-shot deployment` 和 `new-family onboarding` 应该被明确分层。  
当前实现已经证明：先做一次 bounded family onboarding，再冻结 prior，后续部署可以继续保持 zero-shot 预测流程。
