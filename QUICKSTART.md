# QUICKSTART.md

> 5 分钟了解如何正确启动一次 session。

## 1. 安装

```bash
git clone https://github.com/your-org/autoresearch-lora-buzhou
cd autoresearch-lora-buzhou
uv sync
```

## 2. 告诉你的 Agent

让 Agent 进入项目目录后，先阅读：
1. `START_HERE.md`
2. `AGENTS.md`

然后你只需要说：

`我下载了这个项目，想用它训练一个 [你的目标]`

例如：
- `我想训练一个中文医疗问答助手`
- `我想训练一个代码注释生成器`
- `我想训练一个网络安全问答助手`

## 3. 正确的启动阶段

Agent 应先带你完成：
1. 环境检测
2. 训练目标确认
3. 模型选择确认
4. 数据来源确认
5. Smoke Test
6. 参数设置

这些环节都需要用户确认。  
如果 Agent 直接跳进训练，它就没有按协议工作。

## 4. 正确的自动阶段

进入自动微调后，Agent 应自己完成：
1. baseline
2. confirm baseline
3. 单变量探索
4. confirm 有效改动
5. 必要时先做 mini smoke test
6. 更新 best
7. 继续下一轮

它不应该：
- 只跑两轮就汇报完成
- 跳过 confirm
- 只试 `lora_alpha` 和 `learning_rate` 就结束
- 用和训练领域无关的 prompt 做定性评估

## 5. 你应该观察什么

一次健康的 session，至少要有：
- 用户训练目标确认
- 模型确认
- 数据确认
- Smoke Test
- baseline 和 confirm
- `results.tsv`
- `BEST_CONFIG.md`
- 与训练领域匹配的 prompt 评估

## 6. 常见问题

### 我可以用自己的模型吗？
可以。模型选择阶段输入任意 HuggingFace 模型 ID 即可。

### 我可以用自己的数据吗？
可以。数据准备阶段选择本地 JSON / JSONL 数据即可。

### 显存不够怎么办？
Agent 应优先：
- 降低 `batch_size`
- 启用 `gradient_checkpointing`
- 换更小模型

如果某轮参数会显著提高资源占用，应先做 mini smoke test。
