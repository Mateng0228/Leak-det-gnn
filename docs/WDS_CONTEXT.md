# WDS_CONTEXT.md

本文档记录 WDS 项目中相对稳定的背景信息、术语约定和阶段性结论。它用于帮助 Codex / 代码代理理解项目上下文，不用于替代当前开发计划。当前阶段的具体 TODO 请看 `docs/WDS_NEXT_PLAN.md`。

## 1. 项目目标

本项目研究城市供水管网（WDS / WDN）中的泄漏检测与管段级定位，主要关注：

- L-Town / BattLeDIM 风格水网数据；
- 稀疏压力传感器条件下的 pipe-level leak localization；
- 连续运行场景中，在已有泄漏背景下检测并定位新增泄漏事件；
- predictor + detector 两阶段框架；
- pipe-centric detector 骨干结构。

当前更准确的任务定义是：

```text
在已有 active leaks 背景下，检测并定位新发生的泄漏事件。
```

也就是说，模型不一定直接定位当前所有已存在泄漏，而是优先定位新增事件。

## 2. 稳定的总体框架：Predictor + Detector 两阶段方案

项目中比较稳定的主线是两阶段框架：

```text
Stage 1: predictor
  根据历史观测和必要上下文预测某种 baseline / expected pressure。

Stage 2: detector
  根据 residual / innovation residual 进行事件检测和 pipe-level 定位。
```

## 3. 稳定的定位骨干：Pipe-Centric Detector

当前较稳定的 detector 设计是 pipe-centric，而不是 node-centric。

核心思想：

```text
每条 pipe 主动形成 query，
从传感器证据中汇聚与该 pipe 相关的信息，
输出 pipe-level score / ranking。
```

相比传统 residual graph local maxima 或 node-to-pipe heuristic，pipe-centric detector 更贴合 pipe-level localization 目标。

在当前阶段，除非用户明确要求，优先保持 detector 骨干不变，先改 predictor 和 residual / innovation residual 构造。

## 4. 常用术语

### normal residual

```text
observed pressure - predicted normal pressure
```

其中 predicted normal pressure 通常来自无泄漏 baseline predictor。

### oracle residual

由已知仿真基准构造的理想残差信号，通常近似表示泄漏造成的真实压力响应。它用于分析上限或验证 detector 能力。

### predictor residual

由实际 predictor 输出与观测压力相减得到的残差。此前实验表明，predictor 误差可能与真实泄漏残差同量级，从而限制定位性能。

## 5. 数据与场景背景

项目主要使用 L-Town / BattLeDIM 风格数据。常见设置包括：

- 5 分钟采样间隔；
- 稀疏压力传感器；
- pipe-level 泄漏标签；
- abrupt leak 与 incipient leak；
- 单泄漏、多泄漏、已有泄漏背景与新增泄漏事件。

## 6. 多泄漏场景背景

在连续运行的供水管网中，多个泄漏事件可能在时间上重叠存在。一个典型场景是：某些泄漏已经发生并持续存在，而新的泄漏事件又在后续时间出现。因此，多泄漏问题不应简单理解为“同一时刻同时发生多个泄漏”，还包括“已有泄漏背景下出现新增泄漏”的情况。

从压力响应角度看，多个 active leaks 的影响会在传感器压力场中发生叠加。若直接使用当前观测压力与无泄漏基线之间的差异，则该 residual 往往包含所有已存在泄漏的综合影响，而不一定只对应最新发生的泄漏事件。这会增加 pipe-level localization 的难度，因为叠加后的空间形态可能不再唯一对应某一条管段。

因此，在 BattLeDIM 风格连续运行场景中，需要区分两个概念：

```text
active leaks:
  当前时刻仍然存在并影响压力场的泄漏集合。

new leak event:
  当前时间段内新发生或新开始显著影响压力场的泄漏事件。
```

当前项目更关注后者，即在已有 active leaks 背景下检测并定位新增泄漏事件。

## 7. Abrupt 与 Incipient 泄漏

项目中主要考虑两类泄漏事件：abrupt leak 和 incipient leak。

### Abrupt leak

Abrupt leak 指泄漏在瞬间突然发生，泄漏流量或泄漏影响在 onset 突然出现。其压力响应通常表现为突发性的压力下降，因此在 residual 或 temporal-change 信号中更容易形成明显的变化点。

在仿真数据中，abrupt leak 可以表现为：

```text
泄漏开始前：无该泄漏影响；
泄漏开始后：泄漏流量瞬间达到某个水平；
后续阶段：泄漏可能持续存在，也可能在一段时间后消失或被修复。
```

### Incipient leak

Incipient leak 指泄漏不是瞬时达到稳定强度，而是从较小流量开始逐渐增长。其压力响应通常表现为缓慢增强的趋势，而不是明显的突变。因此，incipient leak 的检测和定位通常比 abrupt leak 更依赖长期趋势、斜率变化或累积效应。

在 BattLeDIM 风格场景中，incipient leak 通常可以理解为：

```text
增长阶段：泄漏流量逐渐增大；
平台阶段：泄漏达到最大流量后，转化为相对稳定的 active leak。
```

因此，incipient leak 既包含“事件发生”的时间过程，也可能在达到最大流量后成为后续场景中的稳定泄漏背景。

## 8. Temporal-Change 方案的阶段性结论

项目曾尝试将输入从 normal residual 切换为 temporal change，包括：

```text
endpoint contrast:
  P_t - P_{t-lag}

adjacent change sequence:
  [P_prev, P_cur, d1, d2, cum]
```

其中：

```text
d1  = P_cur - P_prev
d2  = d1_t - d1_{t-1}
cum = P_cur - P_window_start
```

主要结论：

- temporal-change 方案可以做到粗定位；
- 在 single abrupt setting 下，success@300 大致可到 0.75 到 0.78；
- 但难以接近 residual-based 单泄漏模型的高精度；
- change window 变长时，stable no-event 样本可能明显伤害共享表示；
- 旧泄漏影响无法通过简单时间作差自然抵消，因为泄漏压力响应会随需求和水力状态变化。

因此，pure change-based 暂时不作为主线，但相关实验结论可作为后续设计参考。

## 9. 对已有 Water Research 工作的影响

已有工作 “AI for detecting and localizing concurrent abrupt and incipient leaks in water distribution networks” 提出了 hybrid residual pipeline，包括：

```text
predictor / reconstructor 生成 residual
residual compensation 处理 concurrent abrupt leaks
slope / trend 方法处理 incipient leaks
residual 或 slope graph local maxima 做定位
```

对本项目的启发：

- residual compensation 或类似状态更新机制可能是多泄漏场景下有效的工程组件；
- 但不宜将“补偿旧泄漏残差”本身作为唯一主创新点。

## 10. 当前稳定判断

当前较稳定的判断包括：

1. 两阶段 predictor + detector 框架目前比较合理。
2. Pipe-centric detector 是值得保留的定位骨干。
3. Pure temporal-change 很难独立解决复杂多泄漏高精度定位。
4. 多泄漏场景下，需要明确区分已有 active leaks 与新增 leak event。
5. 后续方法设计应重点关注如何为 detector 提供更干净、更接近新增事件影响的 residual / innovation signal。
