# DATA_PREPARATION.md - 数据准备指南

> 如何准备和选择训练数据

---

## 数据格式

### 标准格式

```json
{
  "instruction": "问题或指令",
  "input": "额外输入（可为空字符串）",
  "output": "期望输出"
}
```

### 示例

```json
{
  "instruction": "解释什么是 SQL 注入",
  "input": "",
  "output": "SQL 注入是一种代码注入技术，攻击者通过在应用程序的输入字段中插入恶意 SQL 代码，来操纵后端数据库..."
}
```

```json
{
  "instruction": "将以下代码翻译成 Python",
  "input": "function add(a, b) { return a + b; }",
  "output": "def add(a, b):\n    return a + b"
}
```

---

## 数据来源

### 选项 1：HuggingFace 数据集

**推荐数据集**：

| 数据集 | 说明 | 适用场景 |
|--------|------|---------|
| HuggingFaceH4/no_robots | 高质量指令数据 | 通用助手 |
| microsoft/orca-math-word-problems-200k | 数学问题 | 数学推理 |
| bigcode/stack-exchange | 代码问答 | 代码相关 |
| FreedomIntelligence/HuatuoGPT-sft-data-v1 | 中文医疗 | 医疗问答 |
| AlicanKiraz0/Cybersecurity-Dataset-v1 | 网络安全 | 安全助手 |

**使用方式**：

```bash
uv run download_data.py --dataset HuggingFaceH4/no_robots
```

---

### 选项 2：本地数据

**要求**：
- JSON 格式
- 每个 sample 包含 instruction、input、output 字段
- 建议至少 100 样本

**文件结构**：

```
data/
├── train.json    # 训练集
└── val.json      # 验证集（可选，没有会自动划分）
```

**使用方式**：

```bash
uv run download_data.py --local /path/to/train.json
```

---

### 选项 3：自己构建数据

**构建方法**：

1. **收集问题**：从论坛、文档、FAQ 中收集
2. **编写答案**：人工编写或用 GPT 辅助
3. **格式化**：转为 instruction-input-output 格式
4. **清洗**：去除低质量数据

**质量检查**：

| 检查项 | 标准 |
|--------|------|
| 指令清晰 | 指令能够明确表达任务 |
| 答案正确 | 输出是正确的答案 |
| 格式一致 | 所有样本格式统一 |
| 无重复 | 去除重复样本 |

---

## 数据规模建议

| 模型大小 | 建议数据量 |
|---------|-----------|
| 0.5B - 1.5B | 500 - 5000 样本 |
| 3B - 7B | 1000 - 10000 样本 |
| 7B+ | 5000+ 样本 |

**注意**：
- 数据太少 → 模型学不好
- 数据太多 → 训练时间长，可能过拟合

---

## 数据划分

### 自动划分

如果不提供 val.json，系统会自动划分：

```
训练集：90%
验证集：10%
```

### 手动划分

如果数据量充足，建议手动划分：

```
训练集：80%
验证集：10%
测试集：10%（最终评估用，训练时不使用）
```

---

## 数据清洗

### 常见问题及处理

| 问题 | 处理方式 |
|------|---------|
| 空指令/输出 | 删除该样本 |
| 指令或输出过长 | 截断或删除 |
| 重复样本 | 去重 |
| 格式错误 | 修正或删除 |
| 包含敏感信息 | 删除或脱敏 |

### 质量过滤

```python
# 示例：过滤短输出
data = [d for d in data if len(d['output']) > 20]

# 示例：过滤重复
seen = set()
unique_data = []
for d in data:
    key = d['instruction'] + d['output']
    if key not in seen:
        seen.add(key)
        unique_data.append(d)
```

---

## 数据增强（可选）

如果数据量不足，可以考虑：

| 方法 | 说明 |
|------|------|
| 同义改写 | 用 GPT 改写指令 |
| 反向生成 | 用模型生成 instruction |
| 翻译 | 中英文互译扩充 |

**注意**：增强数据可能降低质量，谨慎使用

---

## 常见错误

### 错误 1：格式不统一

```json
// ❌ 错误：字段名不一致
{"question": "...", "answer": "..."}

// ✅ 正确
{"instruction": "...", "input": "", "output": "..."}
```

### 错误 2：input 缺失

```json
// ❌ 错误：没有 input 字段
{"instruction": "...", "output": "..."}

// ✅ 正确：即使为空也要有
{"instruction": "...", "input": "", "output": "..."}
```

### 错误 3：数据不平衡

```
❌ 某类任务样本过多，其他任务过少
✅ 各类任务样本均衡分布
```

---

*数据质量决定模型上限*