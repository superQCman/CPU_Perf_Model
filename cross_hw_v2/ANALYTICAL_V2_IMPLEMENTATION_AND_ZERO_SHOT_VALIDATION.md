# Analytical Model V2 Implementation And Zero-Shot Validation

## 1. Purpose

`cross_hw_v2` 是 `CPU_Perf_Model` 现有 analytical 主链之外的一条并行实验路径。它的设计目标不是“把每台新机器重新拟合一遍”，而是把跨硬件适配拆成两档：

- `zero-shot`
  - 不读取目标机器上的性能样本
  - 不运行目标机器上的真机微基准作为前置条件
  - 只依赖硬件规格/profile 和家族级 prior
- `few-shot`
  - 如果用户愿意提供极少量目标机样本，只允许校准少数全局比例项

本文档只整理 `Analytical model v2` 的实现流程、zero-shot 逻辑、验证结果和边界。

如果需要看“family prior 不再直接手填固定点，而是由 `range + bounded search onboarding` 构造”的验证，请看：

- `FAMILY_PRIOR_ONBOARDING_VALIDATION.md`

## 2. Zero-Shot 的严格定义

在本仓库里，`zero-shot` 不是一句泛泛的口号，而是一个明确的执行合同：

- 输入允许：
  - 目标机器的 `hardware_profile`
  - 数据集里的算子静态/半静态特征
- 输入不允许：
  - 目标机器的 operator latency label
  - 目标机器的 calibration sample
  - 目标机器的 measured service-curve override
- 参数要求：
  - `beta_mem = beta_compute = beta_ctrl = beta_tile = 1`
- 运行路径要求：
  - 只能走 `spec_only`
  - 不能走 `spec_plus_measurement`

这意味着 zero-shot 的含义是：

`部署到目标机器时，不需要再对目标机器做进一步拟合。`

它不意味着：

`历史上从未有人为某个微架构家族设置过 prior。`

这两个概念必须分开。

## 3. Implementation Flow

### 3.1 Hardware profile -> hardware signature

代码入口：

- `cross_hw_v2/models/signature_generator.py`
- `cross_hw_v2/models/family_priors.py`
- `cross_hw_v2/models/spec_contracts.py`

执行流程：

1. 从 `hardware_profile` 读取 CPU 频率、核数、cache、内存带宽、SIMD 宽度、pipeline 宽度等规格信息。
2. 从 profile 中抽取 `z_family`：
   - `isa_family`
   - `vendor`
   - `model_family`
   - `simd_name`
   - `backend_family`
   - `blas_family`
3. 生成三层硬件签名：
   - `spec_derived`
     - 完全由规格直接推导
   - `family_prior`
     - 家族共享隐变量
   - `calibration`
     - zero-shot 下固定为全 `1.0`

最终形式是：

`H_sig = G(z_spec, z_family) ⊙ beta_calib`

在 zero-shot 下：

`beta_calib = 1`

### 3.2 Hardware signature -> service curves

代码入口：

- `cross_hw_v2/models/service_curves.py`

service curve 的优先级是：

`measured_override > family_prior > spec_exact`

但 zero-shot 下明确要求：

- `measured_override` 为空
- 所以实际只使用 `spec_exact + family_prior`

### 3.3 Dataset row -> operator sample

代码入口：

- `cross_hw_v2/models/feature_extractors_v2.py`

这一层从 `dataset_full.csv` 的单行记录中抽取 operator predictor 所需的结构量，例如：

- `Gather`
  - `n_req`
  - `n_unique_idx`
  - `row_bytes`
  - `working_set_eff`
- `ReduceSum`
  - `reduce_extent`
  - `add_count`
- `Transpose`
  - `contiguous span`
  - `moved_axes`
- `Concat`
  - `segments`
  - `input_count`
- `Gemm/MatMul`
  - `M/N/K`
- `Elementwise`
  - `bytes_in_total`
  - `bytes_out`
  - `n_elem`

如果数据集里有显式 attr/stats，就直接读取；没有时才回退到 shape-based inference。

### 3.4 Operator sample + signature -> prediction

代码入口：

- `cross_hw_v2/models/operators_v2.py`

当前实现并不是 per-op/per-hardware 拟合器，而是固定公式族：

- `Gather`
  - 随机源访问 + 顺序写回
- `ReduceSum`
  - memory/computation 两个主项取 dominant
- `Transpose`
  - copy cost + stride proxy
- `Concat`
  - stream copy + issue/control proxy
- `Gemm/MatMul`
  - sustained FMA proxy
- `Relu/Add/Mul/Sigmoid`
  - 以 memory/compute/control 为主的轻算子近似
- `Meta`
  - runtime/control floor

zero-shot 的关键点是：

- predictor 只吃 `row features + hardware signature`
- 不读取目标机 label
- 不调用任何拟合器
- 不存在 per-op/per-hardware learned parameter

### 3.5 Evaluation

代码入口：

- `cross_hw_v2/scripts/run_zero_shot_eval.py`
- `cross_hw_v2/models/evaluator.py`

`run_zero_shot_eval.py` 现在已经被收紧为严格 zero-shot：

- 不再接受 `spec_plus_measurement`
- 内部固定 `measured_override_path=None`
- 输出的 `signature_source` 固定为 `spec_only`

这是本轮修复的一个逻辑漏洞。此前脚本名叫 `run_zero_shot_eval.py`，却允许 measured override，这会模糊 zero-shot 定义。现在这个漏洞已经修正。

## 4. Why Zero-Shot Does Not Need Further Fitting On The Target Machine

这里的“不要再拟合”说的是部署时和评估时，不是说历史上没有 offline prior construction。

### 4.1 Deployment-time path is deterministic

给定：

- 目标机器 `hardware_profile`
- 输入 row 的 operator features

zero-shot 预测完全由以下确定性链路给出：

`hardware_profile -> signature -> service curves -> operator formula -> pred_us`

这条链路里没有：

- gradient update
- grid search
- coordinate descent
- 目标机 label 回看
- 目标机 measured override

### 4.2 The calibration branch is physically separate

few-shot 的校准逻辑在：

- `cross_hw_v2/models/calibrate_global.py`
- `cross_hw_v2/scripts/run_few_shot_eval.py`

它只会在 few-shot 路线被显式调用。`run_zero_shot_eval.py` 并不导入也不调用 `calibrate_global_betas()`。

### 4.3 Zero-shot uses fixed calibration = 1

`cross_hw_v2/models/spec_contracts.py` 中：

- `DEFAULT_CALIBRATION = GlobalCalibration()`

也就是：

- `beta_mem = 1.0`
- `beta_compute = 1.0`
- `beta_ctrl = 1.0`
- `beta_tile = 1.0`

zero-shot 下不会改动这些值。

### 4.4 What zero-shot still needs

不需要拟合，不等于不需要硬件信息。

zero-shot 仍然需要：

- 正确的硬件 profile
- 能识别出合理的 family key

如果连这些都没有，就谈不上 `spec-driven prediction`。

## 5. Rigorous Validation Performed

### 5.1 Contract validation

本轮新增了脚本：

- `cross_hw_v2/scripts/validate_zero_shot_contract.py`

它验证两类事情：

1. `signature` 层面
   - `source_mode == spec_only`
   - `measured_override` 为空
   - 所有 `beta_* == 1.0`
2. `prediction` 层面
   - 把 `label_operator_actual_dur_us` 和 `label_operator_residual_log` 故意清零
   - 再跑一次 `predict_frame`
   - 验证 `pred_us / pred_mem_us / pred_compute_us / pred_ctrl_us / pred_family / pred_regime` 全部不变

验证结果产物：

- `artifacts/latest/cross_hw_v2_zero_shot_contract_validation/validation.json`

当前结果为：

- `signature_checks.all_passed = true`
- `prediction_invariance_checks.all_passed = true`

这说明：

- zero-shot 路线不会偷偷读取目标机标签
- zero-shot 路线不会偷偷启用 calibration
- zero-shot 路线不会偷偷启用 measured override

### 5.2 Real-data zero-shot evaluation

验证数据：

- `artifacts/latest/cross_hw_v2_backfill/dataset_all_78910_nodrop_expected.csv`

硬件 profile：

- `cpu_perf_model/hardware_profile/kunpeng920_single_numa.yaml`

验证入口：

- `cross_hw_v2/scripts/run_zero_shot_eval.py`

结果产物：

- `artifacts/latest/cross_hw_v2_backfill_eval_tuned6/zero_shot_test/metrics.json`

关键结果：

- overall `MAPE = 0.1874`
- overall `DWRE = 0.1138`
- worst family mean APE:
  - `Relu = 0.2968`
  - `Concat = 0.2860`
  - `Transpose = 0.2385`

因此，在当前这份真实测试集上，zero-shot 路线达到了：

- `MAPE < 20%`
- worst family mean APE `< 30%`

## 6. Likely Critiques And The Correct Response

### Critique 1: “family_prior 里已经有 Kunpeng-920 特定值，这不就是拟合吗？”

严谨回答：

- 这不是部署时对目标机器做进一步拟合
- 这是 offline family prior construction

zero-shot 的正确含义是：

- 到了目标机器上，不再需要拿目标机器样本重新拟合

而不是：

- 整个系统历史上完全没有任何 prior engineering

如果把这两件事混在一起，论证会失真。

### Critique 2: “那你不能把当前结果宣传成通用跨家族结论”

这个挑刺是成立的，必须承认。

当前仓库的主验证数据仍然基本是单硬件，因此现在能严谨声称的是：

- 当前 zero-shot 部署路径不需要目标机进一步拟合
- 在当前 Kunpeng-920 对应的真实测试集上，它确实可以只靠 `spec_only` 跑到当前误差水平

现在还不能严谨声称的是：

- 任意新家族都能在没有任何 prior refresh 的情况下稳定达到相同精度

要声称后者，必须补多硬件 LOHO 验证。

### Critique 3: “你是不是偷偷通过 measured override 走了伪 zero-shot？”

此前这个质疑是有空间的，因为 `run_zero_shot_eval.py` 曾允许 `spec_plus_measurement`。这轮已经修复：

- `run_zero_shot_eval.py` 现在只允许 `spec_only`
- 如果要用 measured override，只能走其他非 zero-shot 路线

### Critique 4: “预测是不是其实读了 label？”

这个现在有明确验证，不再只是口头保证：

- `validate_zero_shot_contract.py` 会把 label 列清零后再次预测
- 结果严格不变

### Critique 5: “不拟合是不是意味着完全不依赖目标机器信息？”

不是。

zero-shot 仍然依赖：

- 硬件 profile
- family identification

它不依赖的是：

- 目标机器性能样本
- 目标机器 measured microbenchmark override
- 目标机器部署时的再拟合

## 7. The Current Claim Boundary

当前可以成立的表述：

- `Analytical model v2` 的 zero-shot 路线在实现上是严格的 `spec_only` 路线
- 它不需要在目标机器上做进一步拟合
- 它在当前 backfilled real dataset 的 test split 上已经达到：
  - `MAPE = 18.74%`
  - worst family mean APE `= 29.68%`

当前不能过度声称的表述：

- “这个 family prior table 已经证明对所有未来 CPU 家族都不需要再做任何先验修正”
- “当前单硬件验证已经足以证明跨家族 LOHO 泛化”

更准确的说法应该是：

- 这是一个已经严格实现并验证过的 zero-shot deployment path
- 不是一个已经被多硬件实证完全闭环的普适跨家族结论

## 8. If We Need To Defend This Design In Review

建议坚持下面这组表述：

1. `zero-shot` 说的是 deployment-time contract，不是说不存在 offline prior。
2. v2 的 zero-shot 路线已经通过代码级和行为级检查证明：
   - 不读目标机 label
   - 不做目标机 calibration
   - 不用 measured override
3. 当前数值结果来自严格 `spec_only` 运行，而不是伪 zero-shot。
4. 当前泛化性结论必须按证据边界陈述：
   - 对当前 family / current real dataset，这条路是成立的
   - 更强的跨家族结论需要后续多硬件 LOHO 数据支持

## 9. Files To Read Together

- `cross_hw_v2/models/signature_generator.py`
- `cross_hw_v2/models/family_priors.py`
- `cross_hw_v2/models/service_curves.py`
- `cross_hw_v2/models/feature_extractors_v2.py`
- `cross_hw_v2/models/operators_v2.py`
- `cross_hw_v2/scripts/run_zero_shot_eval.py`
- `cross_hw_v2/scripts/validate_zero_shot_contract.py`
