# DECISION_RULES.md - 决策规则详解

> 自动微调闭环中的决策规则

---

## 核心原则

**单变量控制**：每轮实验只修改一个参数

这是科学实验的基本原则，确保能判断哪个参数变化导致了结果变化。

---

## 比较方式

**当前实验 vs 当前 best**

- 首次运行：无 best 时，自身作为 baseline
- 后续运行：与当前 best 对比

---

## 决策流程

### 改进 > 1%（相对）

```
当前实验 val_loss = 2.00
当前 best val_loss = 2.05
改进 = (2.05 - 2.00) / 2.05 = 2.4%

→ status = "pending_confirm"
→ 执行复验（confirm run）
```

**复验流程**：
1. 使用相同配置重新运行
2. 比较 two 次结果
3. 如果误差 < 5% → status = "confirmed" → 更新 best
4. 如果误差 >= 5% → status = "unstable" → 回滚

---

### 改进/退化 0-1%

```
当前实验 val_loss = 2.04
当前 best val_loss = 2.05
改进 = 0.5%

→ status = "tie"
→ 记录原因
→ 可选择保留或回滚
```

**处理建议**：
- 如果有其他指标（如显存占用降低、训练速度提升）→ 可保留
- 否则 → 回滚，尝试其他方向

---

### 退化 > 1%

```
当前实验 val_loss = 2.15
当前 best val_loss = 2.05
退化 = 4.9%

→ status = "discard"
→ 回滚配置
→ 记录原因
→ 继续下一轮
```

---

### 崩溃（OOM、NaN、卡死）

```
→ status = "crash"
→ 执行意外处理流程
→ 记录错误信息
```

详见 `ERROR_HANDLING.md`

---

## 复验机制详解

### 触发条件

- 改进 > 1%（相对）

### 复验流程

```
Round N: 发现改进 → status = "pending_confirm"

Round N+1 (confirm run):
  - 使用相同配置
  - 相同数据
  - 相同时间预算

比较 Round N 和 Round N+1 的结果：
  - val_loss 误差 < 5% → 一致 → confirmed
  - val_loss 误差 >= 5% → 不一致 → unstable
```

### 一致性判断

| 指标 | 一致标准 |
|------|---------|
| val_loss | 误差 < 5% |
| perplexity | 误差 < 5% |
| peak_vram | 误差 < 10% |

---

## 状态定义

| 状态 | 含义 | 后续动作 |
|------|------|---------|
| pending | 实验进行中 | - |
| pending_confirm | 发现改进，等待复验 | 执行 confirm run |
| confirmed | 改进已确认 | 更新 best |
| unstable | 复验不一致 | 回滚，不更新 best |
| tie | 改进/退化微小 | 记录，继续下一轮 |
| discard | 明显退化 | 回滚，继续下一轮 |
| crash | 崩溃 | 意外处理，继续下一轮 |

---

## 更新 Best 流程

当实验状态变为 `confirmed`：

1. 更新 `config/best.yaml`
2. 保存 checkpoint 到 `checkpoints/best/`
3. 更新 `results.tsv` 中的 best 标记

---

## 记录格式

`results.tsv` 字段：

```
exp_id	timestamp	base_model	config_changes	train_loss	val_loss	perplexity	peak_vram_mb	duration_sec	checkpoint_path	prompt_eval_summary	status	decision_reason	notes
```

---

*决策规则是自动闭环的核心，必须严格遵循*