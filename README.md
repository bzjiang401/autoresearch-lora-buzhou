# autoresearch-lora-buzhou

> 一个面向 Agent 的本地 LoRA autoresearch 工具：用户确认训练目的与偏好，Agent 负责完成多轮实验、验证、比较与沉淀。

## 这是什么

`autoresearch-lora-buzhou` 不是单纯的训练脚本集合。  
它的目标是把 LoRA 微调做成一个 Agent 驱动的研究流程：

1. 用户说明训练目标
2. Agent 检测本机环境
3. Agent 推荐模型和数据
4. 用户在关键节点确认
5. Agent 自主完成 autoresearch
6. 最后输出可复用的研究沉淀

## 核心特点

- 用户协作启动：训练目标、模型、数据、Smoke Test 结论都需要确认
- Agent 自主闭环：baseline、confirm、单变量探索、best 更新
- 安全机制：Smoke Test、mini Smoke Test、OOM/NaN 风险处理
- 研究沉淀：`results.tsv`、`BEST_CONFIG.md`、定量和定性评估
- 适合发布成通用工具：最终仓库应保留工具能力，不保留个人测试现场

## 快速开始

```bash
git clone https://github.com/xxx/autoresearch-lora-buzhou
cd autoresearch-lora-buzhou
uv sync
```

然后让你的 Agent 进入项目目录，并按以下顺序阅读：

1. `START_HERE.md`
2. `AGENTS.md`

再告诉它：

> 我下载了这个项目，想用它训练一个 [你的目标]

## 项目原则

- 训练目标必须驱动整个流程
- 定性评估必须和训练领域匹配
- 搜索方向必须覆盖，或明确记录跳过原因
- `min_experiments` 是下限，不是完成条件
- 报告不能把浅层实验包装成完整研究

## 文档入口

- 快速上手：`QUICKSTART.md`
- 新 session 入口：`START_HERE.md`
- Agent 主协议：`AGENTS.md`
- 决策细则：`playbook/`

## 主要脚本

- `check_env.py`：环境检测
- `download_model.py`：模型下载
- `download_data.py`：数据准备
- `smoke_test.py`：安全验证
- `preflight_check.py`：训练前 / 每轮 / 收尾检查
- `finetune.py`：单轮 LoRA 训练
- `generate.py`：定性评估

## 发布目标

最终上传到 GitHub 的版本应该是一个通用工具版本：

- 保留协议、脚本、模板和文档
- 不保留个人测试数据、测试配置、测试结果和 checkpoints

## 许可证

MIT License
