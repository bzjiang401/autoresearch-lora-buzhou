# VRAM_GUIDE.md - 显存适配指南

> 根据显存大小推荐模型和参数配置

---

## 显存安全原则

**安全阈值：VRAM 的 80%**

```
总 VRAM = 8GB
安全阈值 = 8 × 0.8 = 6.4GB

训练时显存峰值应 < 6.4GB
```

---

## 模型推荐（按 VRAM）

### 4GB VRAM

| 推荐模型 | 参数量 | 显存占用（fp16） |
|----------|--------|-----------------|
| Qwen/Qwen2.5-0.5B | 0.5B | ~1GB |
| microsoft/Phi-2 | 2.7B | ~3GB |

**推荐配置**：
```yaml
lora:
  r: 4
  alpha: 8
  dropout: 0.1
  target_modules: ["q_proj", "v_proj"]

training:
  batch_size: 1
  gradient_accumulation_steps: 8
  max_seq_length: 256
  gradient_checkpointing: true
```

---

### 6GB VRAM

| 推荐模型 | 参数量 | 显存占用（fp16） |
|----------|--------|-----------------|
| Qwen/Qwen2.5-1.5B | 1.5B | ~2GB |
| Qwen/Qwen2.5-0.5B | 0.5B | ~1GB（更安全） |

**推荐配置**：
```yaml
lora:
  r: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["q_proj", "v_proj"]

training:
  batch_size: 2
  gradient_accumulation_steps: 4
  max_seq_length: 512
  gradient_checkpointing: true
```

---

### 8GB VRAM（推荐配置）

| 推荐模型 | 参数量 | 显存占用（fp16） |
|----------|--------|-----------------|
| Qwen/Qwen2.5-3B | 3B | ~4GB |
| microsoft/Phi-3-mini-4k-instruct | 3.8B | ~5GB |

**推荐配置**（已验证）：
```yaml
lora:
  r: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]

training:
  batch_size: 2
  gradient_accumulation_steps: 4
  max_seq_length: 512
  time_budget: 60
  gradient_checkpointing: false  # 可选
```

---

### 12GB VRAM

| 推荐模型 | 参数量 | 显存占用（fp16） |
|----------|--------|-----------------|
| Qwen/Qwen2.5-7B | 7B | ~8GB |
| meta-llama/Llama-3.1-8B | 8B | ~9GB |
| Qwen/Qwen2.5-3B | 3B | ~4GB（更安全） |

**推荐配置**：
```yaml
lora:
  r: 8
  alpha: 32
  dropout: 0.1
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]

training:
  batch_size: 4
  gradient_accumulation_steps: 4
  max_seq_length: 512
  time_budget: 120
```

---

### 24GB+ VRAM

| 推荐模型 | 参数量 | 显存占用（fp16） |
|----------|--------|-----------------|
| Qwen/Qwen2.5-14B | 14B | ~16GB |
| Qwen/Qwen2.5-7B | 7B | ~8GB |

**推荐配置**：
```yaml
lora:
  r: 16
  alpha: 32
  dropout: 0.1
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

training:
  batch_size: 8
  gradient_accumulation_steps: 2
  max_seq_length: 1024
  time_budget: 300
```

---

## 显存优化技巧

### 1. 降低 batch_size

```yaml
batch_size: 4 → 2 → 1
```

每次降低可节省 20-40% 显存。

### 2. 启用 gradient checkpointing

```yaml
gradient_checkpointing: true
```

节省 30-50% 显存，但训练速度降低 20%。

### 3. 降低 max_seq_length

```yaml
max_seq_length: 512 → 256
```

节省显存，但可能影响长文本处理能力。

### 4. 降低 lora_r

```yaml
lora_r: 16 → 8 → 4
```

节省少量显存（<5%）。

### 5. 使用 bf16/fp16

```yaml
bf16: true  # 推荐（RTX 30系列+）
fp16: true  # 备选
```

减少 50% 显存占用。

---

## Smoke Test 检测标准

| 显存峰值占比 | 结论 | 建议 |
|-------------|------|------|
| < 60% | ✅ 安全 | 可以开始训练 |
| 60-80% | ⚠️ 有风险 | 降低 batch_size |
| > 80% | ❌ 危险 | 换更小模型或调整参数 |

---

## 显存估算公式

```
显存占用 ≈ 模型参数 × 2 (fp16) 
         + 激活值 × batch_size × seq_length
         + LoRA 参数 × 2
         + 优化器状态 × 2

粗略估算：
- 0.5B 模型 (fp16): ~1GB
- 3B 模型 (fp16): ~4GB
- 7B 模型 (fp16): ~8GB
- 14B 模型 (fp16): ~16GB

加上训练开销：
- 预留 50-100% 额外显存
```

---

*显存安全是底线，宁可保守不可侥幸*