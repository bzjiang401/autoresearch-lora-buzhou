# VRAM_GUIDE.md - 显存适配指南

> 这份指南的目标不是“理论上能加载多大模型”，而是“新用户下载项目后更有机会直接跑通完整训练流程”。

---

## 核心原则

1. 模型推荐要按“可训练”而不是“可加载”来给。
2. 本仓库当前默认工作流以标准 LoRA 为主，不能把需要 Q-LoRA 的组合当成一键安全推荐。
3. 8GB、12GB、16GB 这几个档位最容易被高估，必须保守。
4. 显存推荐只是启动建议，正式进入训练前仍要通过 Smoke Test。

---

## 先分清：标准 LoRA vs Q-LoRA

| 方式 | 权重占用 | 训练显存压力 | 适合作为本仓库默认推荐？ |
|------|----------|--------------|--------------------------|
| 标准 LoRA（fp16/bf16 权重） | 高 | 高 | 是，当前仓库默认路径 |
| Q-LoRA（4-bit 权重 + LoRA） | 低很多 | 明显更低 | 不是当前仓库的默认一键路径 |

关键结论：

- `7B + 12GB/16GB` 往往要靠 Q-LoRA，不能在本仓库里默认推荐成标准 LoRA 起步模型。
- 如果用户下载项目后希望“先直接跑通一次”，应该优先推荐当前仓库默认路径能稳定承受的模型。

---

## 显存安全阈值

**训练阶段以总显存的 80% 作为安全上限。**

示例：

```text
总 VRAM = 12GB
安全阈值 = 12 × 0.8 = 9.6GB
```

说明：

- 训练峰值长期超过 80%，就很容易因为 batch、长度、评估或保存阶段波动而 OOM。
- 模型刚好能加载，不代表能训练。

---

## 推荐模型（按“本仓库可直接使用”优先）

### 4GB VRAM

安全起步：

- `Qwen/Qwen2.5-0.5B`

说明：

- 这是本仓库默认路径下的最小可行起点。
- 其他更大的模型即使偶尔能加载，也不适合作为新用户的默认推荐。

建议配置：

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

安全起步：

- `Qwen/Qwen2.5-1.5B`

说明：

- 这是本仓库里更现实的标准 LoRA 起步模型。
- 先保守跑通，比一开始硬上更大模型更重要。

建议配置：

```yaml
lora:
  r: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["q_proj", "v_proj"]

training:
  batch_size: 1
  gradient_accumulation_steps: 8
  max_seq_length: 512
  gradient_checkpointing: true
```

---

### 8GB VRAM

安全起步：

- `Qwen/Qwen2.5-1.5B`

可尝试但不能默认推荐：

- `Qwen/Qwen2.5-3B`

说明：

- 8GB 看起来容易让人想直接推 3B，但真实训练里经常会因为 batch、长度、评估或设备差异翻车。
- 对“下载后直接使用”的目标来说，`1.5B` 才是更稳的默认推荐。
- 只有在 Smoke Test 明确安全、并且用户接受更激进尝试时，再考虑 3B。

建议配置：

```yaml
lora:
  r: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["q_proj", "v_proj"]

training:
  batch_size: 1
  gradient_accumulation_steps: 8
  max_seq_length: 512
  gradient_checkpointing: true
```

---

### 12GB VRAM

安全起步：

- `Qwen/Qwen2.5-3B`

不要默认推荐：

- `Qwen/Qwen2.5-7B` 标准 LoRA

说明：

- 之前最容易出错的就是把 12GB 说成可以直接上 7B 标准 LoRA。
- 对当前仓库而言，12GB 的安全默认起点应该是 `3B`。
- 7B 往往需要 Q-LoRA 或更强的训练路径，不应作为本仓库默认建议。

建议配置：

```yaml
lora:
  r: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]

training:
  batch_size: 1
  gradient_accumulation_steps: 8
  max_seq_length: 512
  gradient_checkpointing: true
```

---

### 16GB VRAM

安全起步：

- `Qwen/Qwen2.5-3B`

高级尝试，但不作为本仓库默认推荐：

- `Qwen/Qwen2.5-7B`（通常需要 Q-LoRA）

说明：

- 16GB 比 12GB 宽松，但仍不该把 7B 标准 LoRA 当成“下载即用”的推荐。
- 如果仓库后续正式补齐 Q-LoRA 支持，再把 7B 放进更高优先级建议里会更稳。

建议配置：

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
  gradient_checkpointing: true
```

---

### 24GB+ VRAM

安全起步：

- `Qwen/Qwen2.5-7B`

说明：

- 到这个档位，标准 LoRA 跑 7B 才更接近“正常起步建议”。
- 14B 级别仍然不该轻率当成默认起点。

建议配置：

```yaml
lora:
  r: 16
  alpha: 32
  dropout: 0.1
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]

training:
  batch_size: 2
  gradient_accumulation_steps: 4
  max_seq_length: 1024
  gradient_checkpointing: true
```

---

## 资源敏感改动

以下改动必须先做 mini smoke test，再决定是否正式训练：

- `lora_r` 增大
- `target_modules` 扩展
- `batch_size` 增大
- `max_seq_length` 增大
- 关闭 `gradient_checkpointing`

原因：

- 这些改动会把“原本刚好能跑”的配置直接推到 OOM 边缘。

---

## Smoke Test 解释标准

| 显存峰值占比 | 结论 | 建议 |
|-------------|------|------|
| `< 60%` | 安全 | 可进入正式训练 |
| `60%-80%` | 有风险 | 优先减小 batch 或启用/保留 gradient checkpointing |
| `> 80%` | 危险 | 降模型、降长度，或放弃当前组合 |

额外提醒：

- Smoke Test 成功不等于长训练一定成功，但失败基本说明当前组合不该继续。

---

## 保守估算表

下面是更接近现实的粗估，不再把“加载显存”和“训练显存”混为一谈：

| 模型规模 | 仅权重加载（fp16/bf16） | 标准 LoRA 训练常见区间 |
|----------|--------------------------|------------------------|
| 0.5B | ~1GB | ~2-3GB |
| 1.5B | ~3GB | ~5-6GB |
| 3B | ~6GB | ~9-10GB |
| 7B | ~14GB | ~20GB+ |

关键修正：

- `7B fp16 ≠ 8GB`
- `7B fp16` 权重本身就接近 `14GB`
- 所以 `12GB / 16GB` 不能默认推荐 `7B` 标准 LoRA

---

## 最终原则

显存推荐宁可保守，也不要让用户先下载一个大模型再在第一轮训练里直接失败。
