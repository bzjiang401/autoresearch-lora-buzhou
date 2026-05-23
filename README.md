# autoresearch-lora-buzhou

> 一个面向个人开发者和 Agent 的本地 LoRA 自动微调研究工具。

帮助个人开发者（无模型训练经验）完成本地 LoRA 微调的开源工作台。你给出训练目标和数据，它帮助你的Agent完成环境检测、模型与数据准备、Smoke Test、baseline、confirm、单变量参数探索、best checkpoint 沉淀和最终报告生成。

一句话：让一个人、一张消费级显卡、一个 Agent，也能把自己的垂直领域数据跑成一轮可复验的微调实验。

本项目为独立实现，设计思路受 [karpathy/autoresearch](https://github.com/karpathy/autoresearch) 启发。

## Why

个人开发者，特别是没有模型经验的新手，有自己的一些垂直领域数据，但不知道如何做微调，让Agent做微调时，不仅是启动训练脚本，还有如何判断微调模型的可信度：

- 我的显存适合跑多大的 LoRA 实验？
- 7B 模型在本机能不能安全训练？
- baseline 是否稳定？
- 参数改进是真的有效，还是一次运行的噪声？
- 每轮实验如何记录？
- 最终 best config 和 checkpoint 如何沉淀？
- 定性评估是否真的匹配训练领域？

AutoResearch LoRA 把这些问题加入Harness的设计，写成 Agent 操作协议和本地脚本，让微调过程从“凭感觉调参”变成“可检查、可复验、可沉淀”的实验闭环。

## Who It Helps

这个项目最适合这几类人：

| 你是谁 | 它能帮你做什么 |
|--------|----------------|
| 想训练垂直领域助手的个人开发者 | 把医疗、法律、客服、教育、代码等领域数据整理成一次可执行的 LoRA 微调流程 |
| 不熟 PyTorch 的新手 | 先通过 Agent 引导理解环境、显存、数据、baseline、confirm，而不是一上来读训练框架源码 |
| 有本地 GPU 的独立开发者 | 判断自己的显存能跑多大模型，先从标准 LoRA 建立可复验实验 |
| 想验证一个 AI 产品方向的人 | 用小规模数据快速做出阶段性 best checkpoint 和定性输出样例 |
| 经常让 Agent 跑工程任务的人 | 获得一套更稳的 harness：Smoke Test、preflight、results.tsv、BEST_CONFIG、resume 规则 |

## What You Can Build With It

你可以用它做这些事情：

- 训练一个中文医疗问答助手的 LoRA 版本。
- 训练一个法律咨询问答助手的 LoRA 版本。
- 用自己的客服对话数据做领域适配实验。
- 用代码问答或安全问答数据训练一个垂直技术助手。
- 比较不同 LoRA 参数对效果和显存的影响。
- 生成一份带指标、配置和 checkpoint 的微调实验报告。
- 把一次“能跑”的训练，变成一套可以交接、恢复和复盘的项目资产。

## What It Does

| 能力 | 说明 |
|------|------|
| 环境检测 | 检查 Python、CUDA、PyTorch、GPU、VRAM、RAM 和依赖 |
| 显存与模型建议 | 根据模型规模和显存估算训练风险，帮助选择合适模型和 LoRA 参数 |
| 模型与数据准备 | 支持 HuggingFace 模型、本地模型、HF 数据集和本地 JSON / JSONL |
| Smoke Test | 在正式训练前验证模型加载、数据处理、基础训练和显存峰值 |
| Baseline + Confirm | 先建立基线，再复验稳定性，避免用单次运行下结论 |
| 单变量探索 | 每轮只改一个参数，记录 improved / tie / discard / timeout |
| 风险控制 | 对 OOM、NaN、卡死、资源敏感改动做处理和记录 |
| 结果沉淀 | 自动维护 `results.tsv`、`BEST_CONFIG.md`、checkpoint 和报告 |
| 领域评估 | 使用与训练目标匹配的 prompt 做定性评估 |

## LoRA First

本项目的默认路线是标准 LoRA。

- 对 0.5B、1.5B、3B 等较小模型，优先使用标准 LoRA。
- 对新手和本机快速验证，标准 LoRA 更直观，也更适合作为第一轮实验入口。
- Agent 在模型推荐前需要做显存判断，避免“模型能加载，但训练会爆”的误判。

对小参数模型和新手第一轮实验，建议先使用标准 LoRA。较大模型训练前，需要先评估显存、时间预算和 Smoke Test 结果。

## Workflow

```text
用户确认目标
  -> 环境检测
  -> 模型选择
  -> 显存与训练风险判断
  -> 数据准备
  -> Smoke Test
  -> 写入 session config
  -> baseline
  -> confirm baseline
  -> 单变量探索
  -> confirm 有效改动
  -> 更新 best
  -> 生成报告
```

## Validated Cases

这个项目来自一组连续的本机微调实验沉淀。

| 阶段 | 领域 | 方法 | 目标 | 结果 |
|------|------|------|------|------|
| 机制验证 | 网络安全问答 | LoRA | 在 8GB 本机上验证 autoresearch 风格闭环 | val_loss 约 -6.2% |
| 迁移验证 | 医疗问答 | LoRA | 验证同一流程可迁移到医疗问答 | val_loss 约 -2.1%，perplexity 约 -3.5% |
| 大模型补充 | 法律咨询问答 | 显存受限训练记录 | 补齐较大模型训练前的显存判断和 Smoke Test 经验 | 详见 `PROGRESS.md` |

最佳配置：

```yaml
lora:
  r: 16
  alpha: 16
  dropout: 0.1
  target_modules: [q_proj, k_proj, v_proj, o_proj]

training:
  learning_rate: 1e-4
  batch_size: 2
  gradient_accumulation_steps: 4
  max_seq_length: 512
  gradient_checkpointing: true
```

关键发现：

- LoRA 微调中，baseline 和 confirm 比单次指标更重要。
- 在小数据和小模型条件下，增大 rank 不一定带来有效收益。
- 学习率和 target modules 往往是更值得优先探索的方向。
- 时间预算和显存边界需要写进实验规则，否则 Agent 容易跑偏。


## Quick Start

```bash
git clone https://github.com/bzjiang401/autoresearch-lora-buzhou
cd autoresearch-lora-buzhou
uv sync
```

让 Agent 进入项目目录后，先阅读：

1. `PROGRESS.md`，如果存在
2. `START_HERE.md`
3. `AGENTS.md`
4. `playbook/DECISION_RULES.md`

如果你要在显存受限环境下训练 7B 级模型，再阅读 `docs/autoresearch-Q-LoRA.md`。

然后告诉 Agent：

```text
我下载了这个项目，想用它训练一个 [你的目标]
```

例如：

```text
我想训练一个中文医疗问答助手
我想训练一个代码审查助手
我想训练一个法律咨询问答助手
```

## Main Commands

```bash
# 环境检测
uv run check_env.py

# 下载模型
uv run download_model.py --model Qwen/Qwen2.5-7B-Instruct

# 准备数据
uv run download_data.py --dataset [dataset_id]
uv run download_data.py --local [local_json_or_jsonl]

# Smoke Test
uv run smoke_test.py --model [model_id_or_path] --data [data_path]

# 训练前检查
uv run preflight_check.py --config config/user_session.yaml --stage pretrain

# 正式微调
uv run finetune.py --config config/user_session.yaml

# 领域 prompt 评估
uv run generate.py --checkpoint checkpoints/best --config config/user_session.yaml
```

## Repository Map

| 文件 / 目录 | 作用 |
|-------------|------|
| `START_HERE.md` | Agent 启动说明 |
| `AGENTS.md` | 完整操作协议 |
| `docs/autoresearch-Q-LoRA.md` | 大模型显存受限场景的 Q-LoRA 补充指南 |
| `playbook/` | 决策、显存、错误处理经验 |
| `config/template.yaml` | 配置模板 |
| `check_env.py` | 环境检测 |
| `download_model.py` | 模型下载 |
| `download_data.py` | 数据准备 |
| `smoke_test.py` | 冒烟测试 |
| `preflight_check.py` | 阶段检查 |
| `finetune.py` | LoRA 训练执行器 |
| `generate.py` | 定性评估 |
| `resume.py` | 中断恢复 |

## Design Principles

- 训练目标先于模型推荐。
- 显存判断先于训练启动。
- 没有 confirmed baseline，不开始参数探索。
- 每轮只改一个变量。
- 改进超过阈值后必须 confirm。
- 资源敏感改动先做 mini smoke test。
- 结果必须写入结构化记录，而不是只看终端输出。
- 报告必须区分“阶段性 best”和“完整覆盖后的 best”。

## License

MIT
