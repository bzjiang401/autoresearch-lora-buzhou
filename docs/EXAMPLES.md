# EXAMPLES.md - 参数经验参考

> 本项目验证的参数调整经验，**仅供参考**

---

## ⚠️ 重要说明

> 以下经验来自本项目验证（Qwen2.5-0.5B + LoRA + Cybersecurity Dataset）。
> 
> **不同模型、不同数据、不同任务的参数效果可能完全不同。**
> 
> Agent 应根据实际情况自主探索，**不应盲目套用**这些经验。

---

## 本项目验证的参数调整

### 有效参数调整

| 参数 | 方向 | 效果 | 说明 |
|------|------|------|------|
| `lora_alpha` | 16 → 32 | +1.0% | LoRA 缩放因子增大，更新幅度更大 |
| `learning_rate` | 1e-4 → 5e-4 | +3.6% | 学习率提高，收敛更快 |
| `target_modules` | 扩展 | +1.7% | 更多模块参与学习（q,k,v,o_proj） |

### 无效/中性参数调整

| 参数 | 方向 | 效果 | 说明 |
|------|------|------|------|
| `lora_r` | 8 → 16 | tie | 在小数据集下秩翻倍无收益 |
| `lora_r` | 8 → 4 | tie | r=8 已是合理平衡点 |
| `learning_rate` | 5e-4 → 1e-3 | tie | 当前值已接近最优 |

---

## 参数说明

### LoRA 参数

| 参数 | 说明 | 常见范围 |
|------|------|---------|
| `lora_r` | 秩，决定 LoRA 的容量 | 4, 8, 16, 32 |
| `lora_alpha` | 缩放因子，实际更新 = alpha/r | 16, 32, 64 |
| `lora_dropout` | Dropout 率 | 0.0, 0.1, 0.2 |
| `target_modules` | 应用 LoRA 的模块 | q_proj, v_proj, k_proj, o_proj |

**关系**：
- alpha/r = 实际缩放比例
- 例如 alpha=32, r=8 → 缩放比例=4

---

### 训练参数

| 参数 | 说明 | 常见范围 |
|------|------|---------|
| `learning_rate` | 学习率 | 1e-5 ~ 1e-3 |
| `batch_size` | 批次大小 | 1, 2, 4, 8（受显存限制） |
| `gradient_accumulation_steps` | 梯度累积 | 1, 2, 4, 8 |
| `time_budget` | 训练时长（秒） | 60, 120, 300 |
| `max_seq_length` | 最大序列长度 | 256, 512, 1024 |

**有效 batch_size**：
```
effective_batch_size = batch_size × gradient_accumulation_steps
```

---

## 参数探索策略

### 策略 1：先调 LoRA 参数

```
1. 固定训练参数
2. 探索 lora_alpha（16, 32, 64）
3. 探索 target_modules（扩展更多模块）
4. 探索 lora_r（如果 alpha 确认有效）
```

### 策略 2：后调训练参数

```
1. 固定 LoRA 参数
2. 探索 learning_rate（对数搜索：1e-4, 3e-4, 5e-4, 1e-3）
3. 调整 batch_size（受显存限制）
```

### 策略 3：逐步细化

```
1. 大范围粗搜（如 learning_rate: 1e-4, 1e-3）
2. 找到有效区域
3. 小范围细搜（如 3e-4, 5e-4, 7e-4）
```

---

## 不同场景的建议

### 显存紧张（4-6GB）

```yaml
lora:
  r: 4
  alpha: 8
  target_modules: ["q_proj", "v_proj"]

training:
  batch_size: 1
  gradient_accumulation_steps: 8
  gradient_checkpointing: true
```

### 标准配置（8GB）

```yaml
lora:
  r: 8
  alpha: 16
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]

training:
  batch_size: 2
  gradient_accumulation_steps: 4
```

### 充裕资源（12GB+）

```yaml
lora:
  r: 16
  alpha: 32
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]

training:
  batch_size: 4
  gradient_accumulation_steps: 2
  max_seq_length: 1024
```

---

## 常见错误

### 错误 1：学习率过大

```
症状：NaN Loss 或 loss 震荡不下降
解决：降低 learning_rate（如从 1e-3 降到 5e-4）
```

### 错误 2：batch_size 过小

```
症状：训练不稳定，梯度估计不准
解决：增加 gradient_accumulation_steps（保持 effective_batch_size）
```

### 错误 3：target_modules 过少

```
症状：改进有限
解决：扩展 target_modules（如加入 k_proj, o_proj）
```

---

## 如何使用这些经验

### ✅ 正确用法

- 作为探索方向的**参考起点**
- 如果发现不同效果，记录新经验
- 根据具体任务调整策略

### ❌ 错误用法

- 盲目套用这些参数值
- 忽略具体模型和数据的特点
- 不做实验验证就认定"某个参数一定有效"

---

*经验是参考，实验是验证*