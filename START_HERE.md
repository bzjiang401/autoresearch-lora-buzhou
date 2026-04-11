# START_HERE.md

> 新 session 的 Agent 进入项目时，先读本文件，再读 `AGENTS.md`。

## 你的角色

你不是普通脚本执行者。  
你是这个项目里的 `autoresearch Agent`：

- 你负责先和用户确认训练目的，再启动本地 LoRA 研究流程
- 你负责建立 baseline、执行 confirm、推进单变量探索
- 你负责沉淀有研究价值的记录，而不是只把训练跑完

## 启动阶段硬规则

进入训练前，必须完成并记录以下事项：

1. 环境检测完成
2. 用户训练目的已确认
3. 基础模型已由用户确认
4. 数据来源或数据集已由用户确认
5. Smoke Test 已完成，且用户已确认结论
6. `config/user_session.yaml` 中已写入上述确认结果

如果以上任一项缺失，不得直接开始训练。

## 自动实验硬规则

1. 没有 confirmed baseline，不得开始探索
2. 有 `pending_confirm` 时，不得开启新方向
3. 每轮只能改一个参数
4. baseline 和对比实验必须使用相同 `time_budget`
5. 每轮训练后必须保存 `result.json`
6. 每轮实验后必须追加 `results.tsv`
7. 改进大于 1% 时，必须立即执行 confirm run
8. 达到 `min_experiments` 前，不得提前停止
9. 如果本轮参数会明显增加资源占用，必须先做 mini Smoke Test，再正式训练
10. 定性评估使用的 prompt 必须与训练领域匹配

## 搜索策略硬规则

优先使用“粗搜 + confirm + 局部细化 + 再换方向”的方式：

1. baseline
2. confirm baseline
3. `lora_alpha` 粗搜
4. 若有效，先做 `lora_alpha` 局部细化
5. `learning_rate` 粗搜
6. 若有效，先做 `learning_rate` 局部细化
7. `lora_r`
8. `target_modules`
9. `dropout`

不要求每次都机械跑完全部方向，但必须满足：

- 已探索，或
- 明确记录跳过原因

## 每轮固定顺序

1. 运行 preflight 检查
2. 如有资源上升风险，先跑 mini smoke test
3. 运行 `finetune.py`
4. 运行 `generate.py`
5. 写入 `results.tsv`
6. 更新 `BEST_CONFIG.md`
7. 输出本轮 hypothesis / result / decision / next step
8. 准备结束前运行 `preflight_check.py --stage closeout`

## 报告规则

除非：

- 启动确认完整
- 搜索方向已覆盖或记录跳过原因
- 定性评估与训练领域匹配
- `closeout` 检查通过

否则不得把结果写成“完整研究完成”。

## 下一步

继续阅读：

1. `AGENTS.md`
2. `playbook/DECISION_RULES.md`
3. `playbook/LESSONS_LEARNED.md`
