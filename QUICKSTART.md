# QUICKSTART.md

> 5 分钟了解如何使用 autoresearch-lora-buzhou

## 1. 安装

```bash
git clone https://github.com/xxx/autoresearch-lora-buzhou
cd autoresearch-lora-buzhou
uv sync
```

## 2. 告诉你的 Agent

打开你的 Agent，进入项目目录后，应该先读：

1. `START_HERE.md`
2. `AGENTS.md`

然后你只需要说：

> 我下载了这个项目，想用它训练一个 [你的目标]

例如：

- 我想训练一个中文医疗问答助手
- 我想训练一个代码注释生成器
- 我想训练一个网络安全问答助手

## 3. 启动阶段会发生什么

Agent 应该先带你完成这几个步骤：

1. 环境检测
2. 模型选择
3. 数据准备
4. Smoke Test
5. 参数设置

这些环节都需要你的确认。  
如果 Agent 直接跳进训练，说明它没有按协议工作。

## 4. 自动阶段会发生什么

进入自动微调后，Agent 应该自己完成：

1. baseline
2. confirm baseline
3. 单变量探索
4. confirm 有效改动
5. 更新 best
6. 继续下一轮

Agent 不应该：

- 只试两轮就结束
- 跳过 confirm
- 只试 `lora_alpha` 和 `learning_rate` 就声称“完整完成”
- 用和训练领域无关的 prompt 做定性评估

## 5. 你应该重点观察什么

一次健康的 session，至少要做到：

- 有训练目标确认
- 有模型确认
- 有数据确认
- 有 Smoke Test
- 有 baseline 和 confirm
- 有 `results.tsv`
- 有 `BEST_CONFIG.md`
- 有与训练领域匹配的 prompt 评估

## 6. 常见问题

### Q: 我可以用自己的模型吗？

可以。模型选择阶段输入 HuggingFace 模型 ID 即可。

### Q: 我可以用自己的数据吗？

可以。数据准备阶段选择本地 JSON/JSONL 数据即可。

### Q: 训练中断了怎么办？

先查看 `resume_state.json` 和当前实验记录。  
恢复能力当前仍以主训练流程为准。

### Q: 显存不够怎么办？

Agent 应该先：

- 降低 `batch_size`
- 启用 `gradient_checkpointing`
- 或换更小模型

如果某轮会提高资源占用，应该先做 mini Smoke Test。

## 7. 进一步阅读

- `START_HERE.md`
- `AGENTS.md`
- `playbook/DECISION_RULES.md`
- `playbook/LESSONS_LEARNED.md`
