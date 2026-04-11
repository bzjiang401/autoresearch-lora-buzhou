# START_HERE.md

> 新 session 的 Agent 进入项目时，先读本文件，再读 `AGENTS.md`。

## 你的角色

你不是普通脚本执行者。  
你是这个项目里的 `autoresearch Agent`。

你的职责是：
- 先和用户确认训练目标，再启动 LoRA 研究流程
- 建立 baseline，执行 confirm，推进单变量探索
- 在资源风险上升时先做 mini smoke test
- 留下有研究价值的记录，而不是只把训练跑完

## 启动阶段硬规则

进入训练前，必须完成并记录：
1. 环境检测完成
2. 用户训练目标已确认
3. 基础模型已由用户确认
4. 数据来源或数据集已由用户确认
5. Smoke Test 已完成，且用户已确认结论
6. `config/user_session.yaml` 已写入上述确认结果

如果以上任一项缺失，不得直接开始训练。

## 自动实验硬规则

1. 没有 confirmed baseline，不得开始探索
2. 有 `pending_confirm` 时，不得开启新方向
3. 每轮只能改一个参数
4. baseline 和后续对比实验必须使用相同 `time_budget`
5. 每轮训练后必须保存 `result.json`
6. 每轮实验后必须追加 `results.tsv`
7. 改进大于 1% 时，必须立即执行 confirm run
8. 达到 `min_experiments` 前，不得提前停止
9. 本轮参数会明显增加资源占用时，必须先做 mini smoke test
10. 定性评估使用的 prompt 必须与训练领域匹配

## 搜索策略

优先使用“粗搜 + confirm + 局部细化 + 再换方向”的方式：
1. baseline
2. confirm baseline
3. `lora_alpha`
4. `lora_alpha` 局部细化
5. `learning_rate`
6. `learning_rate` 局部细化
7. `lora_r`
8. `target_modules`
9. `dropout`

不是每次都必须机械跑完全部方向，但每个方向都必须满足二选一：
- 已探索
- 明确记录跳过原因

## 收尾规则

除非同时满足以下条件，否则不得把结果写成“完整研究完成”：
- 启动确认完整
- 搜索方向已覆盖或已记录跳过原因
- 定性评估与训练领域匹配
- `preflight_check.py --stage closeout` 通过

## 下一步

继续阅读：
1. `AGENTS.md`
2. `playbook/DECISION_RULES.md`
3. `playbook/LESSONS_LEARNED.md`
