# VERIFICATION_CHECKLIST.md - 功能验证检查清单

> 每次修改代码后，必须通过以下验证才能认为功能正确实现。

---

## 🔧 原子功能验证

### 1. time_budget 时间预算控制

**目的**：验证训练能在指定时间内停止

**验证步骤**：
```bash
# 设置较短的时间预算
uv run finetune.py --config config/user_session.yaml --time-budget 30

# 观察输出
# 预期：训练在 30 秒左右完成，不是无限跑下去
```

**检查点**：
- [ ] 训练日志显示 `[INFO] 训练完成，耗时: XX.Xs`
- [ ] 耗时接近 time_budget 设置值（允许 ±10s 误差）
- [ ] 没有"外部 timeout"相关的错误或警告
- [ ] checkpoint 正确保存

**失败表现**：
- 训练跑了很久（>60s）还在继续
- 被 bash timeout 强制终止
- 报错 `TimeoutExpired` 或类似

---

### 2. TimeBudgetTrainer 是否生效

**目的**：验证自定义 Trainer 真正被使用

**验证方法 A：检查日志**
```bash
# 在 finetune.py 的 TimeBudgetTrainer.__init__ 中添加
print(f"[DEBUG] TimeBudgetTrainer 初始化，time_budget={self.time_budget}")

# 运行后检查日志是否有这行输出
```

**验证方法 B：检查代码路径**
```bash
# 确认 finetune.py 中 trainer = TimeBudgetTrainer(...) 而不是 Trainer(...)
grep -n "trainer = " finetune.py
# 预期输出：trainer = TimeBudgetTrainer(...)
```

**检查点**：
- [ ] `TimeBudgetTrainer` 类继承 `Trainer`
- [ ] `training_step` 方法被重写
- [ ] 创建 trainer 时用的是 `TimeBudgetTrainer` 不是 `Trainer`

---

### 3. Checkpoint 保存

**目的**：验证训练结果正确保存

**验证步骤**：
```bash
# 运行一次训练
uv run finetune.py --config config/user_session.yaml --exp-id 001 --time-budget 30

# 检查 checkpoint 目录
ls -la checkpoints/exp_001/
```

**检查点**：
- [ ] `checkpoints/exp_001/` 目录存在
- [ ] 包含 `adapter_config.json`
- [ ] 包含 `adapter_model.safetensors` 或类似文件
- [ ] 包含 `tokenizer.json` 和 `tokenizer_config.json`

---

### 4. 多轮实验闭环（Agent 执行）

**目的**：验证 Agent 能执行多轮实验

**验证方法**：
- 检查 `checkpoints/` 目录下是否有多个 `exp_XXX`
- 检查是否有 `results.tsv` 文件

**检查点**：
- [ ] `checkpoints/` 有 exp_001, exp_002, exp_003... 多个目录
- [ ] `results.tsv` 存在且有多条记录
- [ ] 不同实验有不同的 `config_changes` 描述
- [ ] 有 `status` 字段（pending_confirm/confirmed/tie/discard）

**注意**：这需要 Agent 按照 AGENTS.md 执行多轮，单次运行无法验证。

---

## 🧪 快速验证脚本

创建一个快速验证脚本 `scripts/verify_time_budget.py`：

```python
#!/usr/bin/env python
"""快速验证 time_budget 功能是否生效"""
import subprocess
import time
import sys

def verify_time_budget():
    print("=" * 60)
    print("验证 time_budget 功能")
    print("=" * 60)
    
    # 测试 10 秒预算
    time_budget = 10
    print(f"\n[TEST] 设置 time_budget = {time_budget}s")
    
    start = time.time()
    result = subprocess.run(
        ["uv", "run", "finetune.py", "--config", "config/user_session.yaml", 
         "--time-budget", str(time_budget), "--exp-id", "verify"],
        capture_output=True,
        text=True,
        timeout=120  # 外部超时作为安全网
    )
    elapsed = time.time() - start
    
    print(f"\n[RESULT] 实际耗时: {elapsed:.1f}s")
    
    if elapsed < time_budget + 30:
        print("[PASS] time_budget 功能正常")
        return True
    else:
        print("[FAIL] time_budget 功能异常，训练时间过长")
        print("\n--- STDOUT ---")
        print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
        print("\n--- STDERR ---")
        print(result.stderr[-1000:] if len(result.stderr) > 1000 else result.stderr)
        return False

if __name__ == "__main__":
    success = verify_time_budget()
    sys.exit(0 if success else 1)
```

---

## ✅ 验证通过标准

| 功能 | 验证通过标准 |
|------|-------------|
| time_budget | 训练耗时 ≈ 设置值（±30s） |
| TimeBudgetTrainer | 日志显示初始化信息 |
| Checkpoint | 目录存在且文件完整 |
| 多轮实验 | 有多个 exp_XXX 目录 |

---

## 🚨 常见问题排查

### 问题：训练时间远超 time_budget

**排查步骤**：
1. 检查 `finetune.py` 中是否使用 `TimeBudgetTrainer`
2. 检查 `TimeBudgetTrainer` 是否继承 `Trainer`
3. 检查 `training_step` 是否被正确重写
4. 添加 print 调试信息，确认方法被调用

### 问题：checkpoint 目录为空

**排查步骤**：
1. 检查训练是否正常完成（是否有错误）
2. 检查磁盘空间是否充足
3. 检查 `output_dir` 路径是否正确

### 问题：没有 results.tsv

**排查步骤**：
1. 确认这是多轮实验（单次运行不会生成）
2. 检查 Agent 是否按 AGENTS.md 执行
3. 手动创建 results.tsv 作为模板

---

*验证是质量的保障，不可跳过*