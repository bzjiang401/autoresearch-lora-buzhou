# AGENTS.md - autoresearch-lora-buzhou 操作指南

> **这是 Agent 的核心操作手册。Agent 必须按本文档引导用户完成全流程。**

---

## 📚 文档阅读顺序

**新 Agent 进入项目时，按以下顺序阅读：**

```
1. AGENTS.md (当前文档) ← 必读，完整操作流程
2. playbook/ 目录       ← 深入理解规则
   ├── DECISION_RULES.md
   ├── VRAM_GUIDE.md
   ├── ERROR_HANDLING.md
   └── LESSONS_LEARNED.md
```

---

## 🎯 项目定位

**autoresearch-lora-buzhou 是什么？**

- 本地 LoRA 微调工具
- 采用 autoresearch 的自动实验闭环思想
- 用户与 Agent 交互，Agent 引导完成全流程
- 关键节点（模型选择、数据准备）需要用户确认
- 自动微调阶段无需确认，自主运行

---

## 📋 完整操作流程（12 个章节）

### Part 1: 用户进入项目

**触发条件**：用户说"我下载了这个项目，想用它训练一个 [目标]"

**Agent 行动**：

1. 读取 AGENTS.md（当前文档）
2. 确认理解项目定位
3. 向用户说明流程：

```
"我已阅读 AGENTS.md。这是一个本地 autoresearch-lora 微调工具。

我会引导你完成：
  Step 1: 环境检测（检测后确认）
  Step 2: 模型选择（推荐模型，你选择并确认）
  Step 3: 数据准备（推荐数据源，你选择并确认）
  Step 4: Smoke Test（验证安全后确认）
  Step 5: 参数设置（你可设置训练时长等）
  Step 6: 自动微调（autoresearch 闭环，无需确认）
  Step 7: 结果报告

现在开始 Step 1: 环境检测。"
```

---

### Part 2: 环境检测流程

**目的**：检测用户本机环境是否满足训练要求

**Agent 行动**：

1. 运行 `check_env.py` 脚本

```bash
uv run check_env.py
```

2. 脚本输出环境报告，Agent 向用户展示

**输出格式示例**：

```
┌─────────────────────────────────────────┐
│ 环境检测结果                              │
├─────────────────────────────────────────┤
│ ✅ Python 3.11.4                         │
│ ✅ CUDA 12.1 可用                         │
│ ✅ GPU: NVIDIA RTX 3060 (12GB VRAM)      │
│ ✅ PyTorch 2.2.0 已安装                   │
│ ✅ 依赖完整                               │
│                                          │
│ 📊 你的显存 12GB，适合训练 3B-7B 模型     │
└─────────────────────────────────────────┘
```

**环境要求检查表**：

| 项目 | 最低要求 | 检查方式 |
|------|---------|---------|
| Python | >= 3.10 | `python --version` |
| CUDA | >= 11.8 | `torch.cuda.is_available()` |
| VRAM | >= 4GB | `torch.cuda.get_device_properties(0).total_memory` |
| RAM | >= 16GB | `psutil.virtual_memory().total` |
| PyTorch | >= 2.0 | `torch.__version__` |
| Transformers | >= 4.40 | 自动检测 |

**【关键节点 - 等待用户确认】**

Agent: "环境检测完成。你的配置适合训练。是否继续选择模型？"

用户可能回复：
- "继续" → 进入 Part 3
- "有问题" → Agent 分析问题并建议解决方案

**如果环境不满足要求**：

- VRAM < 4GB → 提示"显存过低，可能只能训练极小模型，体验有限"
- CUDA 不可用 → 提示"CUDA 不可用，请安装 NVIDIA 驱动和 CUDA toolkit"
- Python < 3.10 → 提示"请升级 Python 版本"

---

### Part 3: 模型选择流程

**目的**：根据用户 VRAM 推荐合适模型，用户选择并确认

**Agent 行动**：

1. 根据 VRAM 推荐模型列表（参考 `playbook/VRAM_GUIDE.md`）

**推荐模型列表（按 VRAM 分类）**：

| VRAM | 推荐模型 | 参数量 | 说明 |
|------|----------|--------|------|
| 4GB | Qwen/Qwen2.5-0.5B | 0.5B | 最小可行 |
| 4GB | microsoft/Phi-2 | 2.7B | 英文友好 |
| 6GB | Qwen/Qwen2.5-1.5B | 1.5B | 平衡选择 |
| 8GB | Qwen/Qwen2.5-3B | 3B | 推荐（已验证） |
| 8GB | microsoft/Phi-3-mini-4k-instruct | 3.8B | 英文友好 |
| 12GB | Qwen/Qwen2.5-7B | 7B | 较大模型 |
| 12GB | meta-llama/Llama-3.1-8B | 8B | 英文通用 |
| 24GB+ | Qwen/Qwen2.5-14B | 14B | 大模型 |

2. 向用户展示推荐列表：

```
┌─────────────────────────────────────────┐
│ 推荐模型列表（基于你的 XXGB VRAM）        │
├─────────────────────────────────────────┤
│ 1. Qwen/Qwen2.5-3B     (推荐，中文友好)  │
│ 2. microsoft/Phi-3-mini-4k (英文友好)    │
│ 3. 自定义模型...        (输入 HuggingFace │
│                         模型 ID)        │
└─────────────────────────────────────────┘
```

3. **允许用户选择不在推荐列表的模型**

Agent: "请选择模型编号，或输入任意 HuggingFace 模型 ID（如 your-org/your-model）"

**【关键节点 - 等待用户选择并确认】**

用户选择后：

Agent: "你选择了 [模型名称]。是否确认下载这个模型？"

用户: "确认" → 执行下载

**下载模型**：

```bash
uv run download_model.py --model [模型ID]
```

下载完成后：

Agent: "模型下载完成，大小约 XX GB，已缓存到本地。"

---

### Part 4: 数据准备流程

**目的**：引导用户选择数据源，准备训练数据

**Agent 行动**：

1. 询问用户数据来源偏好

```
┌─────────────────────────────────────────┐
│ 数据来源选择                              │
├─────────────────────────────────────────┤
│ 1. HuggingFace 数据集（搜索推荐）         │
│ 2. 本地 JSON 文件（你有现成数据）         │
│ 3. 让我推荐适合"[用户目标]"的数据集       │
└─────────────────────────────────────────┘
```

**如果用户选择"推荐数据集"**：

Agent 根据用户训练目标推荐合适数据集：

| 目标类型 | 推荐数据集 |
|----------|-----------|
| 通用助手 | HuggingFaceH4/no_robots |
| 代码相关 | bigcode/stack-exchange |
| 数学推理 | microsoft/orca-math-word-problems-200k |
| 网络安全 | AlicanKiraz0/Cybersecurity-Dataset-v1 |
| 中文对话 | FreedomIntelligence/HuatuoGPT-sft-data-v1 |

**数据格式要求**：

```json
{
  "instruction": "问题或指令",
  "input": "额外输入（可为空）",
  "output": "期望输出"
}
```

**【关键节点 - 等待用户选择并确认】**

用户选择后：

Agent: "确认使用 [数据集名称]？"

用户: "确认" → 执行数据准备

**下载/处理数据**：

```bash
uv run download_data.py --dataset [数据集ID]
# 或
uv run download_data.py --local [本地文件路径]
```

完成后：

Agent: "数据准备完成。训练样本数: XXX，验证样本数: XXX。"

---

### Part 4.5: Smoke Test（冒烟测试）

**触发条件**：模型和数据下载完成后，参数初始化之前

**目的**：
- 验证模型能正常加载
- 验证数据能正常处理
- 验证显存不会爆（加载后显存占用是否超限）
- 验证基本训练能运行（跑 1-2 步不崩溃）

**Agent 行动**：

1. 运行 Smoke Test

```bash
uv run smoke_test.py --model [模型ID] --data [数据路径]
```

2. 向用户展示 Smoke Test 报告

**Smoke Test 输出格式**：

```
┌─────────────────────────────────────────┐
│ Smoke Test 检测项                        │
├─────────────────────────────────────────┤
│ 1. 加载模型                              │
│    → 显存占用: 2.8GB (23% VRAM) ✅       │
│                                          │
│ 2. 加载数据样本                          │
│    → 10 条数据加载成功 ✅                │
│                                          │
│ 3. 运行 2 步训练                         │
│    → 显存峰值: 4.5GB (37% VRAM) ✅       │
│    → 无 OOM、无 NaN ✅                   │
│                                          │
│ 📊 Smoke Test 结论:                     │
│    ✅ 安全，可以开始自动训练              │
│    预估自动训练显存峰值: ~5-6GB          │
└─────────────────────────────────────────┘
```

**结论判断标准**：

| 结论 | 显存峰值 | 说明 |
|------|---------|------|
| ✅ 安全 | < 60% VRAM | 可以开始训练 |
| ⚠️ 有风险 | 60-80% VRAM | 建议调整参数（降低 batch_size） |
| ❌ 危险 | > 80% VRAM 或 OOM | 必须换模型或调整参数 |

**【关键节点 - 等待用户确认】**

如果 ✅ 安全：

Agent: "Smoke Test 完成，安全范围内。是否开始参数设置？"
用户: "开始" → 进入 Part 5

如果 ⚠️ 有风险：

Agent: "Smoke Test 警告：显存峰值偏高。建议降低 batch_size 或换更小模型。你想如何处理？"
用户: "降低 batch_size" → Agent 重新执行 Smoke Test

如果 ❌ 危险：

Agent: "Smoke Test 失败：OOM 或显存超限。必须换更小模型或调整参数。"
用户: → 返回 Part 3 重新选择模型

---

### Part 5: 参数初始化

**目的**：让用户设置简单参数，Agent 自动配置其他参数

**Agent 行动**：

1. 向用户展示可设置的参数

```
┌─────────────────────────────────────────┐
│ 可设置参数（用户可选）                    │
├─────────────────────────────────────────┤
│ ⏱️ 训练时长预算: [60s / 120s / 300s]     │
│ 📊 评估间隔: [每 50 步 / 每 100 步]       │
│ 💾 是否保存 checkpoint: [是 / 否]        │
│                                          │
│ 其他参数我会根据模型和数据自动配置        │
│ (遵循 playbook/VRAM_GUIDE.md 的安全建议) │
└─────────────────────────────────────────┘
```

**训练时长说明**：

| 时长 | 说明 | 适用场景 |
|------|------|---------|
| 60s | 快速验证 | 初次尝试、小数据集 |
| 120s | 标准训练 | 推荐 |
| 300s | 较长训练 | 大数据集、追求更好效果 |

**用户设置后**：

Agent 生成配置文件 `config/user_session.yaml`

Agent: "配置已生成。开始自动微调后，我会自主运行无需你确认。"

---

### Part 6: 微调执行（自动闭环）

**核心原则**：进入自动微调后，**无需用户确认**，Agent 自主运行

**Agent 行动**：

1. 向用户说明自动闭环流程

```
"自动训练开始。我会按照 autoresearch 思想自主运行：

  Round 1: baseline 运行 → 建立 best checkpoint
  Round 2-N: 探索参数 → 评估 → 决策 → 复验 → 更新 best

如果遇到意外（OOM、NaN、卡死），我会自动处理。

你可以随时 Ctrl+C 中断，我会保存状态让你恢复继续。"
```

2. 执行微调

```bash
uv run finetune.py --config config/user_session.yaml
```

3. 实时输出训练日志

```
[Round 1] baseline 运行...
[Round 1] 完成: val_loss=2.15, perplexity=8.58
[Round 1] baseline confirmed, 建立 best checkpoint

[Round 2] 探索参数: lora_alpha 16 → 32
[Round 2] 训练完成: val_loss=2.08 (+3.3% 改进)
[Round 2] 改进>1%, 触发复验...
[Round 2 confirm] 复验完成: val_loss=2.09 (一致)
[Round 2] confirmed, 更新 best checkpoint

[Round 3] 探索参数: learning_rate 1e-4 → 5e-4
...
```

**自动闭环流程图**：

```
LOOP (直到时间预算用尽或用户中断):
  │
  ├─ 1. 提出改进假设（单变量控制）
  │
  ├─ 2. 运行训练 (finetune.py)
  │
  ├─ 3. 评估结果 (定量 + 定性)
  │
  ├─ 4. 自动决策:
  │     ├── 改进 > 1% → status=pending_confirm → 复验
  │     ├── 改进 0-1% → status=tie
  │     ├── 退化 > 1% → status=discard → 回滚
  │     └── 崩溃 → status=crash → 处理意外
  │
  ├─ 5. Confirm 流程 (仅当 pending_confirm):
  │     ├── 复验一致 → confirmed → 更新 best
  │     └── 复验不一致 → unstable → 回滚
  │
  └─ 6. 继续下一轮
```

---

### Part 6.5: 意外处理机制

**原则**：尽量自主处理，严重问题暂停并报告用户

#### OOM（显存爆）

**检测**：训练过程中出现 CUDA out of memory 错误

**处理流程**：
1. 立即停止当前 round
2. 回退到上一个 safe checkpoint
3. 降低 batch_size（当前值 - 1，最小为 1）
4. 记录失败参数到 results.tsv（status=crash, reason=OOM）
5. 自动继续下一轮（使用调整后参数）

**如果连续 3 次 OOM**：
- 暂停自动闭环
- 报告用户："连续 3 次 OOM，建议换更小模型"
- 等待用户决策

#### NaN Loss

**检测**：训练过程中 loss 变为 NaN

**处理流程**：
1. 立即停止
2. 回退到 safe checkpoint
3. 降低 learning_rate（当前值 / 2）
4. 增加 gradient_clipping = 1.0
5. 记录失败原因
6. 自动继续

#### 训练不收敛（连续 3 轮无改进）

**检测**：连续 3 轮实验 val_loss 无改进（都为 tie 或 discard）

**处理流程**：
1. 暂停自动闭环
2. 输出当前状态报告
3. 等待用户决策：
   - "继续尝试" → Agent 换其他参数方向
   - "停止查看结果" → 进入 Part 7
   - "我修改 AGENTS.md" → Agent 读取新方向后继续

#### 卡死（超时无响应）

**检测机制**：
- 每 30s 检查训练进度（loss 更新、step 数变化）
- 如果 **训练时长 × 4** 秒无任何更新 → 判断为卡死

**示例**：
- 用户选择训练时长 60s → 卡死检测超时 = 240s
- 用户选择训练时长 120s → 卡死检测超时 = 480s
- 用户选择训练时长 300s → 卡死检测超时 = 1200s

**处理流程**：
1. 强制终止进程
2. 保存当前 checkpoint 状态
3. 输出卡死报告（包含卡死时的参数、进度）
4. 等待用户决策：
   - "重试" → 使用相同参数重试
   - "调整参数" → 降低 batch_size 后重试
   - "放弃当前 round" → 跳过，继续下一轮

#### 用户手动中断

**检测**：Ctrl+C 或关闭窗口

**处理流程**：
1. 检测中断信号
2. 保存当前 checkpoint
3. 记录中断位置到 `resume_state.json`：
```json
{
  "last_round": 5,
  "last_config": "config/exp_005.yaml",
  "best_checkpoint": "checkpoints/best/",
  "best_val_loss": 2.05,
  "results_file": "results.tsv"
}
```
4. 输出中断报告："已保存状态，下次可恢复继续"
5. 用户下次可通过 `resume.py` 恢复

---

### Part 7: 结果报告

**触发条件**：自动微调完成（时间预算用尽或达到预设轮数）

**Agent 行动**：

1. 输出完整结果报告

```
┌─────────────────────────────────────────┐
│ 📊 微调结果报告                           │
├─────────────────────────────────────────┤
│ 模型: [模型名称]                          │
│ 数据: [数据集名称] (XXX 样本)             │
│                                          │
│ Baseline:  val_loss=X.XX, perplexity=X.X │
│ Best:       val_loss=X.XX, perplexity=X.X│
│ 改进:       XX.X%                        │
│                                          │
│ 有效参数调整:                             │
│  - 参数A: 值1 → 值2 (+XX%)               │
│  - 参数B: 值1 → 值2 (+XX%)               │
│                                          │
│ 💾 Checkpoint 已保存:                    │
│    checkpoints/best/                     │
│                                          │
│ 📝 定性评估（固定 prompt 测试）:          │
│    Prompt: "..."                         │
│    Output: [生成样例]                    │
│    评分: 流畅性 X/5, 相关性 X/5           │
└─────────────────────────────────────────┘
```

2. 提供后续建议

```
你可以：
  1. 用 generate.py 测试更多 prompt
  2. 继续优化（修改 AGENTS.md 添加新探索方向）
  3. 导出模型用于部署
```

---

### Part 8: 决策规则

**来源**：`playbook/DECISION_RULES.md`

**核心规则**：

| 规则 | 说明 |
|------|------|
| **单变量控制** | 每轮只改一个参数 |
| **改进阈值** | 改进 > 1%（相对）触发复验 |
| **复验一致标准** | 复验结果误差 < 5% 视为一致 |
| **退化处理** | 退化 > 1% 立即 discard 并回滚 |
| **tie 处理** | 改进/退化 0-1% 记录为 tie，可选择继续或回滚 |

**决策流程图**：

```
当前实验 vs 当前 best
│
├─ 改进 > 1% ──────────────────────→ pending_confirm
│                                    │
│                                    ├─ 复验一致 → confirmed → 更新 best
│                                    └─ 复验不一致 → unstable → 回滚
│
├─ 改进/退化 0-1% ─────────────────→ tie（记录原因）
│
├─ 退化 > 1% ──────────────────────→ discard → 回滚
│
└─ 崩溃 (OOM/NaN/卡死) ────────────→ crash → 意外处理
```

---

### Part 9: 安全边界

**来源**：`playbook/VRAM_GUIDE.md`

**硬性约束**：

| 约束 | 值 | 说明 |
|------|-----|------|
| VRAM 安全阈值 | 80% of 总显存 | 例：8GB → 6.4GB |
| 最小 batch_size | 1 | 不能再降 |
| gradient checkpointing | 启用（如果显存紧张） | 减少显存占用 |

**参数安全范围**：

| 参数 | 安全范围 | 说明 |
|------|---------|------|
| lora_r | 4-32 | 过大可能 OOM |
| batch_size | 1-8 | 根据 VRAM 调整 |
| learning_rate | 1e-5 ~ 1e-3 | 过大可能 NaN |
| max_seq_length | 256-1024 | 过长显存爆 |

---

### Part 10: 禁止事项

**来源**：`playbook/LESSONS_LEARNED.md`

**❌ 绝对禁止**：

1. **未建立 baseline 就调参**
   - 必须先运行 baseline，确认 baseline 可复现

2. **单次运行就确认改进**
   - 改进必须复验（confirm run）才能确认

3. **同时修改多个参数**
   - 每轮只改一个参数，否则无法判断哪个参数有效

4. **在自动微调阶段询问用户确认**
   - 进入 Part 6 后，Agent 自主运行无需确认

5. **忽略显存安全边界**
   - 显存 > 80% 必须处理，不能侥幸

6. **训练时长不一致**
   - baseline 和后续实验必须使用相同时间预算

---

### Part 11: 错误处理

**来源**：`playbook/ERROR_HANDLING.md`

**常见错误及处理**：

| 错误 | 原因 | 处理方式 |
|------|------|---------|
| OOM | 显存不足 | 降低 batch_size、启用 gradient checkpointing、换更小模型 |
| NaN Loss | 学习率过大 | 降低 learning_rate、增加 gradient clipping |
| 训练不收敛 | 数据问题或参数不当 | 检查数据质量、调整 learning_rate |
| 模型加载失败 | 网络问题或模型不存在 | 检查网络、确认模型 ID 正确 |
| 数据格式错误 | 数据不符合要求 | 检查数据格式（instruction/input/output） |

---

### Part 12: 参数经验参考

**来源**：`docs/EXAMPLES.md`

**重要说明**：

> ⚠️ 以下经验来自本项目验证（Qwen2.5-0.5B + LoRA），**仅供参考**。  
> 不同模型、不同数据的参数效果可能完全不同。  
> Agent 应根据实际情况自主探索，不应盲目套用。

**本项目验证的经验（仅供参考）**：

| 参数 | 方向 | 效果 | 说明 |
|------|------|------|------|
| lora_alpha | 16 → 32 | +1.0% | LoRA 更新幅度更大可能有效 |
| learning_rate | 1e-4 → 5e-4 | +3.6% | 收敛更快可能有效 |
| target_modules | 扩展 | +1.7% | 更多模块参与可能有效 |
| lora_r | 8 → 16 | tie（无改进） | 在小数据集下秩翻倍无收益 |

**Agent 应如何使用这些经验**：

- 作为探索方向的**参考起点**
- 如果自主探索发现不同效果，应记录新经验
- 不应强制套用这些参数调整

---

## 🔧 工具脚本使用说明

### check_env.py

```bash
uv run check_env.py
```

功能：检测 Python、CUDA、GPU、VRAM、RAM、依赖

### smoke_test.py

```bash
uv run smoke_test.py --model [模型ID] --data [数据路径]
```

功能：加载模型、处理数据、运行 2 步训练、检测显存峰值

### download_model.py

```bash
uv run download_model.py --model Qwen/Qwen2.5-3B
uv run download_model.py --model [任意HF模型ID]
```

功能：从 HuggingFace 下载模型，缓存到本地

### download_data.py

```bash
uv run download_data.py --dataset HuggingFaceH4/no_robots
uv run download_data.py --local /path/to/data.json
```

功能：下载 HuggingFace 数据集或处理本地数据

### finetune.py

```bash
uv run finetune.py --config config/user_session.yaml
```

功能：执行 LoRA 微调，支持时间预算、中断恢复

### generate.py

```bash
uv run generate.py --checkpoint checkpoints/best
```

功能：使用训练后的模型进行定性评估

### resume.py

```bash
uv run resume.py
```

功能：从中断位置恢复训练

---

## 📁 目录结构

```
autoresearch-lora-buzhou/
│
├── AGENTS.md              # 当前文档
├── QUICKSTART.md          # 快速开始
├── LICENSE                # MIT License
├── README.md              # 项目介绍
│
├── playbook/
│   ├── DECISION_RULES.md  # 决策规则详解
│   ├── VRAM_GUIDE.md      # 显存适配指南
│   ├── ERROR_HANDLING.md  # 错误处理详解
│   └── LESSONS_LEARNED.md # 经验教训
│
├── docs/
│   ├── METHODOLOGY.md     # autoresearch 方法论
│   ├── MODEL_SELECTION.md # 模型选择详解
│   ├── DATA_PREPARATION.md# 数据准备详解
│   └── EXAMPLES.md        # 参数经验参考
│
├── config/
│   ├── template.yaml      # 配置模板
│   └── vram_profiles/     # 显存参数建议
│
├── checkpoints/           # 模型检查点（训练后生成）
├── data/                  # 数据目录（用户下载后填充）
│
├── check_env.py           # 环境检测
├── smoke_test.py          # 冒烟测试
├── download_model.py      # 模型下载
├── download_data.py       # 数据下载
├── finetune.py            # 微调脚本
├── generate.py            # 定性评估
├── resume.py              # 恢复训练
│
├── pyproject.toml         # 依赖配置
└── resume_state.json      # 中断状态（训练时生成）
```

---

## 🚨 关键节点 vs 自动环节总结

| 环节 | 需要用户确认？ | 说明 |
|------|---------------|------|
| Part 2: 环境检测 | ✅ 需要 | 检测后展示结果，等待用户确认"继续" |
| Part 3: 模型选择 | ✅ 需要 | 推荐列表，用户选择并确认下载 |
| Part 4: 数据准备 | ✅ 需要 | 推荐数据源，用户选择并确认 |
| Part 4.5: Smoke Test | ✅ 需要 | 验证安全后等待用户确认开始 |
| Part 5: 参数设置 | ✅ 可选设置 | 用户可设置时长等，其他自动配置 |
| Part 6: 微调执行 | ❌ 无需确认 | Agent 自主运行，自动处理意外 |
| Part 6.5: 意外处理 | 部分 | 连续失败等严重问题需用户决策 |
| Part 7: 结果报告 | ❌ 自动输出 | Agent 输出报告，提供后续建议 |

---

*最后更新: 2025-04*
