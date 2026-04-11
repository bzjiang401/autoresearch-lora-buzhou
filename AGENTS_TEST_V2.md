# AGENTS_TEST_V2.md

> 这是用于后续测试的新协议草案，不替代主 `AGENTS.md`。

## 测试重点

1. 定性评估必须与训练领域匹配
2. 搜索方向必须覆盖，或明确记录跳过原因
3. Smoke Test 不得随意复用
4. 报告不得把浅层实验包装成完整研究
5. 收尾前必须做 closeout 检查

## 训练领域匹配规则

- 医疗问答数据 → 医疗 prompt
- 技术 / 安全数据 → 技术 prompt
- 通用助手数据 → 通用 prompt

如果 prompt 与训练领域不匹配，则该次定性评估无效。

## 搜索覆盖规则

默认顺序：

1. baseline
2. confirm baseline
3. `lora_alpha`
4. `learning_rate`
5. `lora_r`
6. `target_modules`
7. `dropout`

允许因为显存或风险跳过，但必须明确写入：

- 跳过的方向
- 跳过原因
- 是否建议下次继续补做

## Smoke Test 复用规则

只有以下条件全部满足时，才允许复用上一轮 Smoke Test：

1. 基础模型相同
2. 数据规模同级
3. `batch_size` 和 `max_seq_length` 相同
4. 没有新增资源敏感改动

否则必须重新做 Smoke Test 或 mini Smoke Test。

## 报告真实性规则

只有以下条件全部满足，报告中才允许写“完整完成”：

1. 启动确认完整
2. baseline / confirm 完整
3. 定性评估与训练领域匹配
4. 搜索方向已覆盖，或已记录跳过原因
5. closeout 检查通过

否则报告必须写成“阶段性 best”。
