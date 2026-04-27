import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

csv_path = "data/raw/L-TOWN/2019_Leakages.csv"

# =========================
# 可调参数
# =========================

smooth_window = "24h"          # 用于削弱日周期波动
initial_window = "24h"         # 初期流量估计窗口
plateau_window = "24h"         # 后期平台流量估计窗口

relative_growth_threshold = 0.20   # 平台值相对初期值至少增长 20%
absolute_growth_threshold = 0.0    # 也可设为 0.001 或更大，视流量单位而定
reach_ratio = 0.90                 # 达到 initial -> plateau 增幅的 90% 时认为上升结束

min_rising_duration = pd.Timedelta("6h")   # 太短的“上升”不认为是真正渐进式


# =========================
# 读取数据
# =========================

df = pd.read_csv(
    csv_path,
    sep=";",
    decimal=",",
    parse_dates=[0]
)

time_col = df.columns[0]
pipe_cols = df.columns[1:]

df = df.sort_values(time_col).reset_index(drop=True)
df = df.set_index(time_col)

intervals = []
always_nonzero_pipes = []


# =========================
# 工具函数
# =========================

def find_nonzero_intervals(mask: np.ndarray):
    """
    给定 bool mask，返回连续 True 区间的起止位置。
    """
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    ends = np.flatnonzero(padded[:-1] & (~padded[1:])) - 1
    return starts, ends


def estimate_rising_stage(segment: pd.Series):
    """
    输入某个管段的一个连续非零泄漏区间，判断是否存在上升阶段。

    返回：
    has_rising_stage: bool
    rising_end_time: Timestamp 或 None
    initial: float
    plateau: float
    trend: pd.Series
    """
    segment = segment.astype(float)

    # 为了避免极小负值或异常值，泄漏区间内部只保留正值
    segment = segment[segment > 0]

    if len(segment) < 3:
        return False, None, np.nan, np.nan, segment

    # 1. 用时间窗口滚动中位数提取慢变化趋势
    trend = (
        segment
        .rolling(smooth_window, min_periods=1, center=True)
        .median()
    )

    # 2. 初期值：泄漏开始后一段时间内的趋势中位数
    start_time = trend.index[0]
    end_time = trend.index[-1]

    initial_part = trend.loc[
        start_time : min(start_time + pd.Timedelta(initial_window), end_time)
    ]

    plateau_part = trend.loc[
        max(start_time, end_time - pd.Timedelta(plateau_window)) : end_time
    ]

    initial = initial_part.median()
    plateau = plateau_part.median()

    if not np.isfinite(initial) or not np.isfinite(plateau):
        return False, None, initial, plateau, trend

    growth_abs = plateau - initial
    growth_rel = growth_abs / max(abs(initial), 1e-12)

    # 3. 判断是否真的存在明显增长
    if growth_abs <= absolute_growth_threshold:
        return False, None, initial, plateau, trend

    if growth_rel < relative_growth_threshold:
        return False, None, initial, plateau, trend

    # 4. 找到上升阶段终点：趋势首次达到最终平台的某个比例
    target = initial + reach_ratio * (plateau - initial)

    reached = trend[trend >= target]

    if len(reached) == 0:
        return False, None, initial, plateau, trend

    rising_end_time = reached.index[0]

    # 5. 上升阶段太短，则认为不是渐进式泄漏
    if rising_end_time - start_time < min_rising_duration:
        return False, None, initial, plateau, trend

    return True, rising_end_time, initial, plateau, trend


# =========================
# 提取泄漏区间与上升阶段
# =========================

for pipe in pipe_cols:
    flow = df[pipe].fillna(0).astype(float)
    leak_mask = flow.to_numpy() > 0

    # 忽略一直非零的管段
    if leak_mask.all():
        always_nonzero_pipes.append(pipe)
        continue

    # 忽略从未泄漏的管段
    if not leak_mask.any():
        continue

    starts, ends = find_nonzero_intervals(leak_mask)

    for s, e in zip(starts, ends):
        segment = flow.iloc[s:e + 1]

        has_rising, rising_end_time, initial, plateau, trend = estimate_rising_stage(segment)

        intervals.append({
            "pipe": pipe,
            "start": segment.index[0],
            "end": segment.index[-1],
            "has_rising_stage": has_rising,
            "rising_end": rising_end_time,
            "initial": initial,
            "plateau": plateau,
        })


# =========================
# 排序
# =========================

intervals = sorted(intervals, key=lambda x: (x["start"], x["end"]))

print("忽略的一直非零管段：", always_nonzero_pipes)
print("绘制泄漏区间数量：", len(intervals))
print("识别为存在上升阶段的区间数量：", sum(x["has_rising_stage"] for x in intervals))


# =========================
# 绘图
# =========================

fig, ax = plt.subplots(figsize=(15, max(5, 0.36 * len(intervals))))

for y, item in enumerate(intervals):
    # 整段泄漏持续时间
    ax.hlines(
        y=y,
        xmin=item["start"],
        xmax=item["end"],
        linewidth=6,
        color="tab:blue",
        label="Stable leakage period" if y == 0 else None
    )

    # 上升阶段覆盖为橙色
    if item["has_rising_stage"]:
        ax.hlines(
            y=y,
            xmin=item["start"],
            xmax=item["rising_end"],
            linewidth=6,
            color="tab:orange",
            label="Rising stage" if y == 0 else None
        )

    plateau_str = f"{item['plateau']:.3f}" if np.isfinite(item["plateau"]) else "nan"
    ax.text(
        1.01,   # 1.0 是最右边，1.01 是稍微外面一点
        y,
        plateau_str,
        transform=ax.get_yaxis_transform(),
        va="center",
        fontsize=10,
        color="tab:green"
    )

ax.set_yticks(range(len(intervals)))
ax.set_yticklabels([
    (
        f"{item['pipe']}  "
        f"({item['start'].strftime('%m-%d %H:%M')} ~ {item['end'].strftime('%m-%d %H:%M')})"
    )
    for item in intervals
])

ax.invert_yaxis()
ax.set_xlabel("Timestamp")
ax.set_ylabel("Leakage pipe")
ax.set_title("Leakage intervals by pipe with estimated rising stages")

ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.xticks(rotation=45)

ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.legend(loc="upper right")

plt.tight_layout()
plt.savefig("test.png")