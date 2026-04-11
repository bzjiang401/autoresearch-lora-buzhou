# LESSONS_LEARNED.md - 经验教训

> 从 autoresearch 原版和本项目实践中总结的经验教训

---

## ❌ 绝对禁止事项

### 1. 未建立 baseline 就调参

**错误做法**：
```
Round 1: 改 lora_alpha=32
Round 2: 改 learning_rate=5e-4
...
没有 baseline，无法判断哪个参数有效
```

**正确做法**：
```
Round 1: baseline（默认参数）
Round 2: confirm baseline
Round 3: 改 lora_alpha=32（对比 baseline）
```

---

### 2. 单次运行就确认改进

**错误做法**：
```
Round 3: val_loss=2.00（比 baseline 2.05 好）
→ 立即认定改进有效
```

**问题**：单次运行可能是偶然波动

**正确做法**：
```
Round 3: val_loss=2.00 → pending_confirm
Round 4 (confirm): val_loss=2.01
→ 误差 0.5%，一致 → confirmed
```

---

### 3. 同时修改多个参数

**错误做法**：
```
Round 3: 改 lora_alpha=32 AND learning_rate=5e-4
Round 3: val_loss=1.95
→ 不知道是哪个参数导致的改进
```

**正确做法**：
```
Round 3: 改 lora_alpha=32（其他不变）
Round 4: 改 learning_rate=5e-4（其他不变）
```

---

### 4. 在自动微调阶段询问用户确认

**错误做法**：
```
Agent: "Round 5 完成，val_loss=2.00，是否继续？"
用户: "继续"
Agent: "Round 6 完成，val_loss=1.95，是否继续？"
用户: "继续"
...
```

**问题**：违反 autoresearch 的自动闭环原则

**正确做法**：
```
进入 Part 6 后，Agent 自主运行，无需确认
只在严重问题（连续失败、卡死）时暂停
```

---

### 5. 忽略显存安全边界

**错误做法**：
```
显存峰值 7.5GB / 8GB
→ "看起来没问题，继续"
```

**问题**：小波动可能导致 OOM

**正确做法**：
```
安全阈值 = 8GB × 0.8 = 6.4GB
显存峰值 > 6.4GB → 必须调整参数
```

---

### 6. 训练时长不一致

**错误做法**：
```
Round 1: time_budget=60s
Round 2: time_budget=120s
→ 结果不可比
```

**正确做法**：
```
所有 round 使用相同的 time_budget
```

---

## ✅ 正确做法总结

### 建立闭环

```
1. 运行 baseline → 记录指标
2. 提出假设 → 修改单个参数
3. 运行实验 → 对比 baseline
4. 决策 → keep/discard/pending_confirm
5. 复验 → confirm 或 reject
6. 更新 best → 继续
```

### 单变量控制

```
每轮只改一个参数：
- lora_alpha
- learning_rate
- target_modules
- lora_r
...
```

### 复验机制

```
改进 > 1% → 必须复验
复验一致 → 才确认
复验不一致 → discard
```

### 安全边界

```
显存 < 80% VRAM
时间预算固定
参数范围合理
```

---

## 📊 常见失败模式

### 失败模式 1：随机调参

```
错误：没有明确假设，随机尝试各种参数
结果：浪费时间，无法学到经验

正确：基于假设驱动
例："lora_alpha=32 可能让更新幅度更大，试试看"
```

### 失败模式 2：过度乐观

```
错误：看到一个"好"结果就认定成功
结果：可能是噪音，后续无法复现

正确：必须复验确认
```

### 失败模式 3：忽视细节

```
错误：不记录实验详情
结果：无法复盘，无法学习

正确：完整记录 results.tsv
包括：参数、指标、决策原因、notes
```

---

## 🎓 学习建议

### 对于新手用户

1. **先跑一个完整流程**：不要修改 AGENTS.md，让 Agent 默认引导
2. **观察日志**：理解每一步在做什么
3. **阅读 results.tsv**：理解决策逻辑
4. **尝试修改**：修改 AGENTS.md 添加新的探索方向

### 对于有经验用户

1. **自定义模型**：选择不在推荐列表的模型
2. **自定义数据**：上传自己的数据集
3. **调整规则**：修改决策规则（如改进阈值从 1% 改到 0.5%）
4. **扩展参数**：探索更多参数组合

---

## 📝 记录模板

每轮实验后，Agent 应记录：

```
Round N:
- 假设: [为什么改这个参数]
- 改动: [参数名: 旧值 → 新值]
- 结果: val_loss=X.XX, perplexity=X.XX
- 决策: [pending_confirm/tie/discard/crash]
- 原因: [为什么这么决策]
- 后续: [下一步计划]
```

---

## 🚨 代码实现陷阱（2025-04-09 血泪教训）

### 陷阱 1：类定义了 ≠ 功能生效了

**错误现象**：
```python
# 定义了一个 TimeoutTrainer 类
class TimeoutTrainer:
    def __init__(self, time_budget: int, stuck_multiplier: int = 4):
        self.time_budget = time_budget
        # ...

    def check_time(self) -> bool:
        return time.time() - self.start_time >= self.time_budget

# 在训练函数中创建了实例
timeout = TimeoutTrainer(time_budget=60)
timeout.start_time = time.time()

# 然后用普通的 Trainer 训练
trainer = Trainer(model=model, args=training_args, ...)
trainer.train()  # TimeoutTrainer 从未被调用！
```

**问题**：
- `TimeoutTrainer` 是独立类，不继承 `Trainer`
- 创建后从未在训练循环中使用
- 训练实际用的是普通的 `Trainer`，time_budget 完全没生效

**正确做法**：
```python
# 必须继承 Trainer，重写 training_step
class TimeBudgetTrainer(Trainer):
    def __init__(self, time_budget: int = 60, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.time_budget = time_budget
        self.start_time = None

    def training_step(self, model, inputs, num_items_in_batch=None):
        # 每步检查时间
        if self.start_time is None:
            self.start_time = time.time()

        elapsed = time.time() - self.start_time
        if elapsed >= self.time_budget:
            self.should_stop = True
            return torch.tensor(0.0, device=model.device)

        return super().training_step(model, inputs, num_items_in_batch)

# 使用自定义 Trainer
trainer = TimeBudgetTrainer(
    time_budget=60,
    model=model,
    args=training_args,
    ...
)
trainer.train()  # 现在时间预算会生效
```

**教训**：
- ❌ 定义类 ≠ 功能实现
- ✅ 必须验证类是否真正被使用
- ✅ 继承框架类时，确保正确重写方法

---

### 陷阱 2：AGENTS.md 设计 ≠ 代码实现

**错误现象**：
```
AGENTS.md 写了：
- "Round 1: baseline"
- "Round 2: 探索参数 lora_alpha 16→32"
- "Round 3: 探索参数 learning_rate 1e-4→5e-4"
- ...

实际执行：
- 只跑了一次 finetune.py
- 没有 results.tsv
- 没有多轮探索
```

**问题**：
- AGENTS.md 是"Agent 操作手册"，期望 Agent 自己编排多轮实验
- 但如果基础功能（如 time_budget）不生效，Agent 无法获得完整结果
- 无法决策 → 无法继续下一轮

**正确做法**：
1. 确保每个原子功能都正确实现（如 time_budget 真正生效）
2. 验证单次训练能正常完成
3. Agent 才能基于完整结果进行决策和下一轮

**教训**：
- ❌ 文档设计完美 ≠ 执行正确
- ✅ 必须逐个验证原子功能
- ✅ 测试时要有验证检查点

---

### 陷阱 3：外部 timeout ≠ 内部 time_budget

**错误现象**：
```bash
# bash 命令设置 600s 超时
timeout 600 uv run finetune.py --config config/user_session.yaml

# 配置文件设置 time_budget=60
training:
  time_budget: 60  # 期望 60 秒内完成
```

**问题**：
- `time_budget=60` 没生效（见陷阱 1）
- 训练跑了 600 秒，被外部 bash timeout 强杀
- 训练只完成 44%，无完整结果

**正确做法**：
- 内部 `time_budget` 必须真正生效
- 外部 timeout 只是兜底保护，不应是主要控制手段
- 训练应在 time_budget 内优雅结束，保存 checkpoint

**教训**：
- ❌ 外部超时是"暴力终止"，不是"时间控制"
- ✅ 内部时间控制才能让训练优雅结束
- ✅ 验证 time_budget 时用较短值（如 10s）快速测试

---

### 陷阱 4：只看结果报告，不验证过程

**错误现象**：
```
测试报告显示：
- 训练完成，Loss 降低 15.3%
- Checkpoint 已保存

实际问题：
- 训练只完成 44%
- 没有多轮探索
- 没有 results.tsv
```

**问题**：
- 结果报告看起来"成功"
- 但实际上不符合 autoresearch 闭环设计
- 没有验证是否真正执行了多轮实验

**正确做法**：
- 检查 checkpoint 目录数量（应该有多个 exp_XXX）
- 检查 results.tsv 是否存在且有记录
- 检查训练时长是否符合 time_budget
- 检查是否有参数变更记录

**教训**：
- ❌ 不要只看最终报告，要验证过程
- ✅ 检查中间产物（results.tsv, 多个 checkpoint）
- ✅ 对比设计意图和实际执行

---

## ✅ 验证检查清单

每次修改代码后，必须验证：

### 功能验证

| 检查项 | 验证方法 | 预期结果 |
|--------|----------|----------|
| time_budget 生效 | 设置 10s 预算运行 | 训练在 10s 左右结束 |
| checkpoint 保存 | 运行后检查目录 | checkpoints/exp_XXX/ 存在 |
| results.tsv | 运行后检查文件 | 有记录（如果是多轮） |
| Trainer 被使用 | print 或日志 | 显示自定义 Trainer 类名 |

### 代码验证

| 检查项 | 验证方法 | 预期结果 |
|--------|----------|----------|
| 类继承正确 | isinstance(obj, Trainer) | True |
| 方法被重写 | inspect.getsource() | 显示重写的方法 |
| 方法被调用 | print 调试信息 | 在日志中出现 |

### 流程验证

| 检查项 | 验证方法 | 预期结果 |
|--------|----------|----------|
| 多轮实验 | 检查 exp_XXX 数量 | >= 2 |
| 参数变更 | 检查 config 文件 | 不同 round 有不同参数 |
| 决策记录 | 检查 results.tsv status | 有 pending_confirm/confirmed 等 |

---

## 📋 Bug 修复记录

### 2025-04-09: TimeBudgetTrainer 未生效

**Bug 描述**：
- `TimeoutTrainer` 是独立类，不继承 `Trainer`
- 创建后从未被调用
- 训练实际用普通 `Trainer`，time_budget 完全没生效

**影响**：
- 训练无法在 time_budget 内停止
- 外部 bash timeout 600s 强杀训练
- 训练只完成 44%，无完整结果
- Agent 无法进行多轮实验

**修复方案**：
- `TimeBudgetTrainer` 继承 `Trainer`
- 重写 `training_step` 方法，每步检查时间
- 使用 `TimeBudgetTrainer` 替代普通 `Trainer`

**修复文件**：`finetune.py`

**验证方法**：
```bash
uv run finetune.py --config config/user_session.yaml --time-budget 30
# 训练应在 30 秒左右完成
```

---

## 📁 输出文件组织规范 (2025-04-10)

### 问题：Checkpoint 目录混乱

**错误现象**：
```
checkpoints/
├── exp_001/
├── exp_002/
├── exp_003/
├── exp_004/
├── exp_005/
├── exp_006/
├── exp_verify_tb/      # 测试用的混在里面
└── exp_verify_tb2/     # 测试用的混在里面
```

**问题**：
- 所有实验混在一起，分不清 baseline 和探索实验
- 测试用的 checkpoint 和正式实验混在一起
- 最佳模型不突出，需要翻 results.tsv 找

### 正确做法：按类型组织

```
checkpoints/
├── baseline/                    # baseline 实验
│   ├── exp_001/                # Round 1
│   └── exp_002/                # Round 2 (confirm)
├── experiments/                 # 参数探索实验
│   ├── exp_003_alpha32/        # 带参数说明的命名
│   ├── exp_004_alpha32_confirm/
│   ├── exp_005_lr5e-4/
│   └── exp_006_lr5e-4_confirm/
├── best/                        # 最佳模型
│   └── exp_006/                # 软链接或复制
└── archive/                     # 废弃/测试用
    ├── exp_verify_tb/
    └── exp_verify_tb2/
```

### 命名规范

| 目录 | 命名格式 | 示例 |
|------|----------|------|
| baseline | `exp_XXX` | `exp_001`, `exp_002` |
| experiments | `exp_XXX_参数说明` | `exp_003_alpha32`, `exp_005_lr5e-4` |
| best | `exp_XXX` | `exp_006` (最佳实验编号) |

### 必须文件

| 文件 | 位置 | 说明 |
|------|------|------|
| `results.tsv` | 项目根目录 | 所有实验结果汇总 |
| `BEST_CONFIG.md` | 项目根目录 | 最佳配置说明 |

### 教训

- ❌ 文件夹混乱 = 找不到最佳模型
- ✅ 按类型组织 = 清晰明了
- ✅ 最佳模型单独放 best/ = 一目了然

---

*经验教训是最宝贵的财富，必须传承*