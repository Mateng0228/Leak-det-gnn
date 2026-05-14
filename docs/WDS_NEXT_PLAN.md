# WDS_NEXT_PLAN.md

本文档记录当前阶段的开发计划、实验路线和 TODO。稳定项目背景请看 `docs/WDS_CONTEXT.md`。

## 1. 当前主线

旧版 residual-based 框架是：

```text
normal predictor
→ 预测无泄漏正常压力
→ observed - predicted_normal = residual
→ pipe-centric detector 定位泄漏
```

后续计划会将 predictor 从 normal baseline predictor 升级为 leak-aware current-state predictor：

```text
leak-aware residual-based two-stage framework
= leak-aware predictor + pipe-centric detector
```

核心目标：

```text
predictor 预测“当前已知泄漏背景下、无新增泄漏时”的压力；
detector 使用 observed - predicted_known_state 得到的 innovation residual；
detector 定位新增泄漏事件，而不是定位所有 active leaks。
```

## 2. 阶段划分

当前计划分为三个阶段推进。前两个阶段主要用于验证方法上限和模块可行性，第三阶段再逐步转向更接近真实在线运行的设置。

### Phase 1：Abrupt-only + oracle lifecycle

第一阶段只处理 abrupt 型泄漏。

在该阶段中，暂时给定 abrupt 泄漏的存在区间，例如：

```text
start_time
disappearance_time / repair_time
```

也就是说，系统可以根据 oracle lifecycle 判断某条 abrupt 泄漏在当前时刻是否仍然属于已知 active leak。

该阶段目标是验证：

```text
如果已知 abrupt 泄漏的生命周期，
predictor 是否能预测当前已知泄漏背景下的压力；
detector 是否能基于 innovation residual 定位新增 abrupt 泄漏。
```

### Phase 2：Abrupt + Incipient + oracle lifecycle

第二阶段在 Phase 1 基础上加入 incipient 型泄漏。

在该阶段中，暂时给定 incipient 泄漏的关键生命周期信息，例如：

```text
start_time
peak_time / plateau_time
disappearance_time / repair_time
```

这里的核心是区分 incipient 泄漏的阶段变化：

```text
growing → plateau → repaired / disappeared
```

该阶段目标是验证：

```text
如果 abrupt 与 incipient 的生命周期都已知，
predictor 是否能处理混合泄漏背景；
detector 是否仍能定位新增泄漏事件。
```

### Phase 3：Non-oracle lifecycle / online mechanism

第三阶段不再直接使用真实生命周期标签，而是引入额外处理机制，使系统更接近在线运行。

需要逐步处理的问题包括：

```text
检测到泄漏后，何时将其视为已知背景；
abrupt 泄漏何时被认为已修复或消失；
incipient 泄漏何时从 growing 转为 plateau；
memory 中事件状态的 confidence 如何更新；
detector 的窗口级输出如何聚合为事件级结果；
事件级结果如何反过来影响后续 predictor。
```

该阶段才涉及完整闭环和更真实的 BattLeDIM 风格在线处理。

## 3. 当前阶段边界

当前先做第一阶段：

```text
Phase 1: Abrupt-only + oracle lifecycle
```

含义：

- 只处理 abrupt 型泄漏；
- 暂时给定 abrupt 泄漏的存在区间；
- 使用 oracle active interval / disappearance information 构造已知泄漏 memory；
- 先验证 leak-aware predictor + pipe-centric detector 的上限与可行性。

当前暂不处理：

- incipient 型泄漏；
- 自动判断泄漏是否修复或消失；
- detector 自动写入 memory 后的闭环误差传播；
- 完整 BattLeDIM 在线评测流程。

## 4. Pipe-Indexed Leak Memory

当前采用 pipe-indexed memory，而不是 Slot Attention 式 event-slot memory。

形式：

```text
M_t ∈ R^{num_pipes × d_m}
```

每条 pipe 一个固定 memory 位置。

预设 memory 字段：

```text
{
  pipe_id,
  event_type,
  phase,
  start_time,
  age,
  confidence,
  severity,
  active_flag
}
```

第一阶段主要使用：

```text
active_flag + pipe_id + severity + age
```

字段说明：

- `pipe_id`：泄漏管段位置，可由 pipe index 隐式表示，同时可使用 pipe embedding；
- `event_type`：第一阶段主要为 `abrupt`；
- `phase`：第一阶段主要为 `none / active / repaired`；
- `start_time`：泄漏开始时间，主要用于计算 age；
- `age`：当前时刻距离泄漏开始的时间；
- `confidence`：oracle memory 中可设为 1，后续自动写 memory 时再使用；
- `severity`：泄漏强度，第一阶段优先使用 oracle leak flow 或归一化强度；
- `active_flag`：该 pipe 当前是否作为已知 active leak 输入 predictor。

## 5. Predictor 目标语义

新版 predictor 的输入：

```text
历史压力窗口
时间特征
pipe-indexed leak memory
```

新版 predictor 的输出：

```text
当前已知泄漏背景下、无新增泄漏时的压力预测
```

公式：

```text
P_hat(t) = f(P(t-L:t-1), time_t, M_t)
```

理想效果：

```text
如果 memory 中已有 old leak A：
  predictor 应预测包含 A 影响的当前压力。

如果新 leak B 出现，但 memory 中没有 B：
  observed = A + B
  predicted = A
  innovation residual = observed - predicted ≈ B 的新增事件信号
```

## 6. Detector 目标语义

第一阶段尽量保持已有 pipe-centric detector 骨干不变。

Detector 输入：

```text
innovation residual = observed pressure - leak-aware predicted pressure
```

Detector 输出：

```text
event_logit
pipe_logits
```

Detector 目标：

```text
检测并定位新增 abrupt 泄漏事件。
```

不是定位当前所有 active leaks。
