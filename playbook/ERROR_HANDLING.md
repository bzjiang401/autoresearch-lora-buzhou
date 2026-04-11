# ERROR_HANDLING.md - 错误处理详解

> 自动微调过程中可能遇到的错误及处理方式

---

## 错误分类

| 错误类型 | 严重程度 | 处理方式 |
|----------|---------|---------|
| OOM（显存爆） | 高 | 自动处理 |
| NaN Loss | 高 | 自动处理 |
| 训练不收敛 | 中 | 暂停，等待用户决策 |
| 卡死 | 高 | 检测后暂停，等待用户决策 |
| 模型加载失败 | 高 | 暂停，等待用户处理 |
| 数据格式错误 | 高 | 暂停，等待用户处理 |

---

## OOM（Out of Memory）

### 检测方式

```
RuntimeError: CUDA out of memory
```

### 处理流程

```
1. 立即停止当前 round
2. 清理显存（torch.cuda.empty_cache()）
3. 回退到上一个 safe checkpoint
4. 降低 batch_size（当前值 - 1，最小为 1）
5. 记录失败参数到 results.tsv
   status=crash, reason=OOM
6. 自动继续下一轮（使用调整后参数）
```

### 如果连续 3 次 OOM

```
→ 暂停自动闭环
→ 输出报告：
   "连续 3 次 OOM，当前最小 batch_size=1 已无法继续降低"
   "建议：换更小模型（如从 3B 换到 0.5B）"
→ 等待用户决策
```

### 预防措施

- Smoke Test 验证显存安全
- 设置 VRAM 安全阈值（80%）
- 启用 gradient checkpointing

---

## NaN Loss

### 检测方式

```
训练过程中 loss 变为 NaN 或 inf
```

### 处理流程

```
1. 立即停止
2. 回退到 safe checkpoint
3. 降低 learning_rate（当前值 / 2）
4. 增加 gradient_clipping = 1.0
5. 记录失败原因
6. 自动继续
```

### 常见原因

| 原因 | 解决方式 |
|------|---------|
| 学习率过大 | 降低 learning_rate |
| 数据异常 | 检查数据中的 NaN/inf 值 |
| 梯度爆炸 | 增加 gradient clipping |

### 预防措施

- 使用合理的学习率范围（1e-5 ~ 1e-3）
- 设置 gradient clipping（默认 1.0）
- 检查数据质量

---

## 训练不收敛

### 检测方式

```
连续 3 轮实验 val_loss 无改进（都为 tie 或 discard）
```

### 处理流程

```
1. 暂停自动闭环
2. 输出当前状态报告：
   - 当前 best val_loss
   - 最近 3 轮实验结果
   - 已尝试的参数调整
3. 等待用户决策：
   a. "继续尝试" → Agent 换其他参数方向
   b. "停止查看结果" → 进入结果报告
   c. "我修改 AGENTS.md" → Agent 读取新方向后继续
```

### 可能原因

| 原因 | 建议 |
|------|------|
| 数据质量问题 | 检查数据是否足够、格式是否正确 |
| 参数空间探索完毕 | 尝试其他参数组合或停止 |
| 模型能力已到上限 | 考虑换更大模型 |

---

## 卡死（超时无响应）

### 检测机制

```
每 30s 检查训练进度：
- loss 是否更新
- step 数是否变化

如果 训练时长 × 4 秒 无任何更新 → 判断为卡死
```

### 示例

| 训练时长 | 卡死检测超时 |
|---------|-------------|
| 60s | 240s (4分钟) |
| 120s | 480s (8分钟) |
| 300s | 1200s (20分钟) |

### 处理流程

```
1. 强制终止进程
2. 保存当前 checkpoint 状态
3. 输出卡死报告：
   - 卡死时的 round
   - 卡死时的参数
   - 最后记录的进度
4. 等待用户决策：
   a. "重试" → 使用相同参数重试
   b. "调整参数" → 降低 batch_size 后重试
   c. "放弃当前 round" → 跳过，继续下一轮
```

### 可能原因

| 原因 | 建议 |
|------|------|
| 数据加载瓶颈 | 减少数据量或优化数据加载 |
| GPU 驱动问题 | 更新驱动 |
| 系统资源不足 | 关闭其他程序 |

---

## 模型加载失败

### 常见错误

```
OSError: Can't load model for [模型ID]
HTTPError: 404 Not Found
```

### 处理流程

```
1. 暂停流程
2. 输出错误信息
3. 等待用户处理：
   a. 检查网络连接
   b. 确认模型 ID 正确
   c. 确认 HuggingFace 登录状态
   d. 尝试其他模型
```

### 解决方式

```bash
# 检查网络
ping huggingface.co

# 登录 HuggingFace
huggingface-cli login

# 使用镜像
export HF_ENDPOINT=https://hf-mirror.com
```

---

## 数据格式错误

### 常见错误

```
KeyError: 'instruction'
TypeError: string indices must be integers
```

### 处理流程

```
1. 暂停流程
2. 输出错误信息和数据样例
3. 等待用户修正数据格式
```

### 正确格式

```json
{
  "instruction": "问题或指令",
  "input": "额外输入（可为空字符串）",
  "output": "期望输出"
}
```

---

## 用户手动中断

### 检测方式

```
Ctrl+C 或关闭终端
```

### 处理流程

```
1. 检测中断信号
2. 保存当前 checkpoint
3. 记录中断位置到 resume_state.json：
   {
     "last_round": 5,
     "last_config": "config/exp_005.yaml",
     "best_checkpoint": "checkpoints/best/",
     "best_val_loss": 2.05,
     "results_file": "results.tsv"
   }
4. 输出中断报告：
   "已保存状态到 resume_state.json"
   "下次可运行 resume.py 恢复继续"
```

---

## 错误记录格式

`results.tsv` 中记录错误：

```
exp_id	...	status	decision_reason	notes
exp_005	...	crash	OOM, batch_size=2	尝试降低到1
exp_008	...	crash	NaN_loss, lr=1e-3	降低到5e-4
```

---

*错误处理是自动闭环的安全网，必须完善*