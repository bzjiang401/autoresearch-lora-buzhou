# 最佳配置

**实验日期**: 2025-04-10 (Test2)  
**最佳实验**: exp_005  
**val_loss**: 1.910 (baseline: 2.143, 改进 10.7%)

---

## 配置详情

```yaml
# 模型
base_model: Qwen/Qwen2.5-3B

# LoRA 配置
lora:
  r: 8
  alpha: 32          # 优化：从 16 增加到 32
  dropout: 0.1
  target_modules:
    - q_proj
    - v_proj

# 训练配置
training:
  learning_rate: 5e-4    # 优化：从 1e-4 增加到 5e-4
  batch_size: 1
  gradient_accumulation_steps: 8
  num_epochs: 1
  max_seq_length: 512
  time_budget: 60
  strategy: balanced         # 新参数
  min_experiments: 6         # 新参数
  warmup_ratio: 0.05
  weight_decay: 0.01
  max_grad_norm: 1.0
  bf16: true
  gradient_checkpointing: true

# 数据
data:
  train_file: data/processed/train.json
  val_file: data/processed/val.json
  train_samples: 2700
  val_samples: 300

# 硬件
hardware:
  GPU: NVIDIA GeForce RTX 4070 Laptop GPU
  VRAM: 8.0 GB
  peak_vram_used: 6.9 GB
```

---

## 训练曲线

| Round | 配置 | val_loss | perplexity | 改进 |
|-------|------|----------|------------|------|
| 001-002 | baseline | 2.140 | 8.50 | - |
| 003-004 | lora_alpha=32 | 2.100 | 8.16 | 1.8% |
| 005-006 | + lr=5e-4 | 1.917 | 6.80 | 8.8% |

---

## 新版本特性验证

| 新特性 | 状态 |
|--------|------|
| `strategy` 参数 | ✅ 正常工作 |
| `min_experiments` 参数 | ✅ 正常工作 |
| `result.json` 自动生成 | ✅ 每个 checkpoint 都有 |
| `TimeBudgetCallback` | ✅ 正确中断训练 |

---

## Checkpoint 位置

```
checkpoints/
├── baseline/
│   ├── exp_001/          # Round 1
│   └── exp_002/          # Round 2 (confirm)
├── experiments/
│   ├── exp_003_alpha32/
│   ├── exp_004_alpha32_confirm/
│   ├── exp_005_lr5e-4/       # 最佳
│   └── exp_006_lr5e-4_confirm/
└── best/
    └── exp_005/          # 最佳模型副本
```

---

## 使用方法

```bash
# 使用最佳 checkpoint 进行推理
python generate.py \
  --base-model Qwen/Qwen2.5-3B \
  --lora-path checkpoints/best/exp_005 \
  --prompt "你的问题"
```

---

*最后更新: 2025-04-10 Test2*