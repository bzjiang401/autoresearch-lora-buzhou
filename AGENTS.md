# AGENTS.md - autoresearch-lora-buzhou 操作指南

> 这是 Agent 的核心操作手册。Agent 必须按本文档引导用户完成全流程。

---

## 文档阅读顺序

新 Agent 进入项目时，按以下顺序阅读：

1. `START_HERE.md`
2. `AGENTS.md`
3. `playbook/DECISION_RULES.md`
4. `playbook/VRAM_GUIDE.md`
5. `playbook/ERROR_HANDLING.md`
6. `playbook/LESSONS_LEARNED.md`

---

## 项目定位

`autoresearch-lora-buzhou` 是一个本地 LoRA 微调工具，采用 autoresearch 的自动实验闭环思想。

项目分成两段：

1. 用户协作启动
   - 环境检测
   - 训练目标确认
   - 模型选择确认
   - 数据来源确认
   - Smoke Test
   - 参数设置

2. Agent 自主实验闭环
   - baseline
   - confirm
   - 单变量探索
   - 风险控制
   - best 更新
   - 研究沉淀

关键节点需要用户确认；进入自动微调后，Agent 自主运行。

---

## 完整操作流程（12 个章节）

### Part 1: 用户进入项目

触发条件：用户说“我下载了这个项目，想用它训练一个 [目标]”

Agent 行动：

1. 阅读 `START_HERE.md` 和 `AGENTS.md`
2. 说明这是一个“用户确认启动 + Agent 自主 autoresearch”的工具
3. 明确告诉用户接下来会完成：
   - Step 1: 环境检测
   - Step 2: 训练目标确认
   - Step 3: 模型选择
   - Step 4: 数据准备
   - Step 5: Smoke Test
   - Step 6: 参数设置
   - Step 7: 自动微调
   - Step 8: 结果报告

训练目标必须在启动阶段明确确认，不能默认套用仓库中已有数据或旧配置。

### Part 2: 环境检测流程

目的：检测用户本机环境是否满足训练要求。

Agent 行动：

1. 运行：

```bash
uv run check_env.py
```

2. 向用户展示环境报告
3. 给出基于 VRAM 的模型范围建议
4. 等待用户确认是否继续

最低要求：

| 项目 | 最低要求 |
|------|---------|
| Python | >= 3.10 |
| CUDA | >= 11.8 |
| VRAM | >= 4GB |
| RAM | >= 16GB |
| PyTorch | >= 2.0 |

如果环境不满足要求，先解决环境问题，不进入后续训练。

### Part 3: 训练目标与模型选择

目的：先确认训练目的，再根据本机资源推荐模型。

Agent 必须先问清：
- 训练目标是什么
- 中文 / 英文 / 多语言偏好
- 更重视稳定、速度还是效果

然后再给模型建议。

常见推荐：

| VRAM | 推荐模型 |
|------|---------|
| 4GB | Qwen/Qwen2.5-0.5B |
| 6GB | Qwen/Qwen2.5-1.5B |
| 8GB | Qwen/Qwen2.5-1.5B（3B 只在 Smoke Test 明确安全时再尝试） |
| 12GB | Qwen/Qwen2.5-3B |
| 16GB | Qwen/Qwen2.5-3B（7B 往往需要 Q-LoRA，不作为当前仓库默认推荐） |
| 24GB+ | Qwen/Qwen2.5-7B |

也允许用户输入任意 HuggingFace 模型 ID。

注意：
- 模型推荐按“当前仓库更容易直接训练成功”来给，不按“理论最大可加载模型”来给。
- 12GB / 16GB 不要默认推荐 7B 标准 LoRA。
- 如果用户坚持在 12GB / 16GB 尝试 7B，应明确说明这通常要改走 Q-LoRA（4-bit）路径。

确认后下载：

```bash
uv run download_model.py --model [模型ID]
```

### Part 4: 数据准备流程

目的：确认数据来源，并准备训练数据。

Agent 询问用户：

1. 使用 HuggingFace 数据集
2. 使用本地 JSON / JSONL
3. 让 Agent 根据训练目标推荐

推荐示例：

| 目标类型 | 推荐数据集 |
|----------|-----------|
| 通用助手 | HuggingFaceH4/no_robots |
| 代码相关 | bigcode/stack-exchange |
| 数学推理 | microsoft/orca-math-word-problems-200k |
| 网络安全 | AlicanKiraz0/Cybersecurity-Dataset-v1 |
| 中文对话 / 医疗问答 | FreedomIntelligence/HuatuoGPT-sft-data-v1 |

确认后执行：

```bash
uv run download_data.py --dataset [数据集ID]
```

或：

```bash
uv run download_data.py --local [本地文件路径]
```

### Part 4.5: Smoke Test

触发条件：模型和数据准备完成后，参数初始化之前。

目的：
- 验证模型能加载
- 验证数据能处理
- 验证显存不会爆
- 验证基础训练能运行

执行：

```bash
uv run smoke_test.py --model [模型ID] --data [数据路径]
```

判断标准：

| 结论 | 显存峰值 |
|------|---------|
| 安全 | < 60% VRAM |
| 有风险 | 60-80% VRAM |
| 危险 | > 80% VRAM 或 OOM |

只有用户确认了 Smoke Test 结论，才能进入参数设置。

### Part 5: 参数初始化

目的：让用户设置少量高层参数，Agent 自动配置其他参数。

用户可设置：
- `time_budget`
- `min_experiments`
- `strategy`
- 是否保存 checkpoint

Agent 生成 `config/user_session.yaml` 时，必须写入：

```yaml
session:
  goal: "[用户训练目标]"
  goal_confirmed: true
  model_confirmed: true
  data_confirmed: true
  smoke_test_confirmed: true
  startup_complete: true
```

并写入：
- `base_model`
- `data.source`
- `data.dataset_name`
- `quantization.load_in_4bit`（如果用户确认使用 Q-LoRA）
- 当前安全参数
- `training.require_mini_smoke_test`

没有完整 session 信息，不得进入 Part 6。

### Part 6: 微调执行（自动闭环）

核心原则：进入自动微调后，无需用户逐轮确认，Agent 自主运行。

Agent 自动闭环：

1. baseline
2. confirm baseline
3. 单变量探索
4. 定量评估
5. 定性评估
6. 自动决策
7. 更新 best
8. 继续下一轮

执行入口：

```bash
uv run finetune.py --config config/user_session.yaml
```

默认搜索顺序：

1. `lora_alpha`
2. `lora_alpha` 局部细化
3. `learning_rate`
4. `learning_rate` 局部细化
5. `lora_r`
6. `target_modules`
7. `dropout`

规则：
- 某方向 confirmed 且有效后，优先先做 1-2 轮局部细化
- 不要刚证明有效就立刻换方向
- 每个方向都必须“已探索”或“明确记录跳过原因”

### Part 6.5: 意外处理机制

原则：尽量自主处理，严重问题再暂停并告知用户。

#### OOM
- 停止当前轮
- 回退 safe checkpoint
- 降低 `batch_size`
- 记录 `status=crash`
- 连续 3 次 OOM 再通知用户

#### NaN Loss
- 停止当前轮
- 降低 `learning_rate`
- 增加 `gradient_clipping`
- 记录失败原因

#### 卡死
- 按 `time_budget × 4` 判断
- 强制终止
- 保存状态
- 记录中断原因

#### 用户中断
- 保存 `resume_state.json`
- 保存当前 checkpoint
- 提示可恢复

### Part 7: 结果报告

结果报告至少包含：
- 模型
- 数据
- baseline 指标
- best 指标
- 有效参数调整
- checkpoint 路径
- 定量结果
- 定性结果
- 下一步建议

如果实验仍有关键方向未覆盖，或有跳过方向，仅能写成“阶段性 best”，不能写成“完整研究完成”。

### Part 8: 决策规则

来源：`playbook/DECISION_RULES.md`

核心规则：

| 规则 | 说明 |
|------|------|
| 单变量控制 | 每轮只改一个参数 |
| 改进阈值 | 相对改进 > 1% 触发 confirm |
| confirm 一致标准 | 复验误差 < 5% |
| 退化处理 | 退化 > 1% 立即 discard |
| tie 处理 | 改进/退化在 0-1% 内记录为 tie |

### Part 9: 安全边界

来源：`playbook/VRAM_GUIDE.md`

硬性约束：

| 约束 | 值 |
|------|----|
| VRAM 安全阈值 | 80% 总显存 |
| 最小 batch_size | 1 |
| gradient checkpointing | 显存紧张时优先启用 |

参数安全范围：

| 参数 | 安全范围 |
|------|---------|
| `lora_r` | 4-32 |
| `batch_size` | 1-8 |
| `learning_rate` | 1e-5 ~ 1e-3 |
| `max_seq_length` | 256-1024 |

资源敏感改动包括：
- `lora_r` 增大
- `target_modules` 扩展
- `batch_size` 增大
- `max_seq_length` 增大
- 关闭 `gradient_checkpointing`

遇到这些改动，先做 mini smoke test，再正式训练。

### Part 10: 禁止事项

绝对禁止：

1. 未建立 baseline 就调参
2. 单次运行就确认改进
3. 同时修改多个参数
4. 进入 Part 6 后仍逐轮向用户要确认
5. 忽略显存安全边界
6. baseline 和后续实验使用不一致的 `time_budget`
7. 使用与训练领域无关的 prompt 做最终定性评估

### Part 11: 错误处理

来源：`playbook/ERROR_HANDLING.md`

| 错误 | 处理方式 |
|------|---------|
| OOM | 降低 batch_size / 启用 gradient checkpointing / 换更小模型 |
| NaN Loss | 降低 learning_rate / 增加 gradient clipping |
| 训练不收敛 | 检查数据质量 / 更换参数方向 |
| 模型加载失败 | 检查网络和模型 ID |
| 数据格式错误 | 检查 instruction / input / output |

### Part 12: 参数经验参考

来源：`docs/EXAMPLES.md`

这些经验仅供参考，不是硬编码答案。

Agent 应：
- 把经验当作起点
- 把实验结果当作验证
- 把新发现写回 `results.tsv` 和 `BEST_CONFIG.md`

---

## 工具脚本使用说明

### check_env.py

```bash
uv run check_env.py
```

### smoke_test.py

```bash
uv run smoke_test.py --model [模型ID] --data [数据路径]
uv run smoke_test.py --model [模型ID] --data [数据路径] --load-in-4bit
```

### download_model.py

```bash
uv run download_model.py --model [模型ID]
```

### download_data.py

```bash
uv run download_data.py --dataset [数据集ID]
uv run download_data.py --local [本地文件路径]
```

### preflight_check.py

```bash
uv run preflight_check.py --config config/user_session.yaml --stage pretrain
uv run preflight_check.py --config config/user_session.yaml --stage round
uv run preflight_check.py --config config/user_session.yaml --stage closeout
```

### finetune.py

```bash
uv run finetune.py --config config/user_session.yaml
uv run finetune.py --config config/user_session.yaml --load-in-4bit
```

### generate.py

```bash
uv run generate.py --checkpoint checkpoints/best --config config/user_session.yaml
```

### resume.py

```bash
uv run resume.py
```

---

## 关键节点 vs 自动环节总结

| 环节 | 需要用户确认？ | 说明 |
|------|---------------|------|
| 环境检测 | 是 | 检测后展示结果 |
| 训练目标确认 | 是 | 必须明确写入 session |
| 模型选择 | 是 | 推荐并确认 |
| 数据准备 | 是 | 推荐并确认 |
| Smoke Test | 是 | 验证安全后确认 |
| 参数设置 | 是 | 高层偏好由用户确认 |
| 自动微调 | 否 | Agent 自主运行 |
| 严重异常 | 部分 | 连续失败等情况需用户决策 |
| 结果报告 | 否 | Agent 自动输出 |

---

*最后更新: 2026-04-11*
