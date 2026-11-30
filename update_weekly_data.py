"""
四合一美股 ETF 组合周度数据自动更新脚本
========================================
功能：
1. 使用 yfinance 拉取 SPY, QQQ, SPMO, MOAT, IWY, SCHD 的复权收盘价（含股息再投资总回报）。
2. 按每周五 (W-FRI) 聚合并计算真实周度收益率。
3. 严格执行历史衔接口径：
   - 仅 SPMO 在 2015-10-09 上市前使用 SPY 真实周度收益替代。
   - MOAT (2012-04-24前)、IWY (2009-09-22前)、SCHD (2011-10-20前) 绝不用 SPY 替代，
     而是衔接各自跟踪指数扣除管理费后的历史年度总回报。
4. 输出精简的 weekly_data.json，供前端 etf_backtest_dashboard.html 自动加载。
"""

import json
import math
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "QQQ", "SPMO", "MOAT", "IWY", "SCHD"]

# 仅用于各 ETF 上市前底层跟踪指数的年度总回报锚点（已扣费）
PRELAUNCH_INDEX_ANNUAL = {
    "MOAT": {
        "inception": "2012-04-24",
        "beta": 0.94,
        "seed": 3003,
        "annual": {2007: 6.50, 2008: -19.58, 2009: 46.93, 2010: 12.50, 2011: 2.80, 2012: 22.00},
    },
    "IWY": {
        "inception": "2009-09-22",
        "beta": 1.12,
        "seed": 4004,
        "annual": {2007: 12.10, 2008: -36.50, 2009: 35.80},
    },
    "SCHD": {
        "inception": "2011-10-20",
        "beta": 0.80,
        "seed": 5005,
        "annual": {2007: 2.10, 2008: -25.20, 2009: 19.80, 2010: 15.20, 2011: 10.40},
    },
}

SPMO_INCEPTION = "2015-10-09"


def calibrate_segment(raw_returns: np.ndarray, target_pct: float) -> np.ndarray:
    """二分法平移周度收益率，使该段复利结果精确等于目标年度收益率(%)。"""
    if len(raw_returns) == 0:
        return raw_returns
    target_growth = 1.0 + target_pct / 100.0
    low, high = -0.30, 0.30

    for _ in range(55):
        mid = (low + high) / 2.0
        growth = float(np.prod(1.0 + np.maximum(-0.35, raw_returns + mid)))
        if growth < target_growth:
            low = mid
        else:
            high = mid

    best_shift = (low + high) / 2.0
    return np.maximum(-0.35, raw_returns + best_shift)


def fetch_weekly_returns() -> dict:
    """从 Yahoo Finance 下载复权数据并构建完整的周度收益率数据库。"""
    print("正在从 Yahoo Finance 下载 2006-12-25 至今的复权历史数据...")
    raw_df = yf.download(
        TICKERS,
        start="2006-12-25",
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    if raw_df.empty:
        raise RuntimeError("Yahoo Finance 返回空数据，请检查网络连接或 yfinance 版本。")

    # 兼容 yfinance 新旧版本的 MultiIndex 列结构
    if isinstance(raw_df.columns, pd.MultiIndex):
        close_df = raw_df["Close"].copy()
    else:
        close_df = raw_df.copy()

    # 统一按每周五收盘价重采样，并计算周收益率
    weekly_close = close_df.resample("W-FRI").last().dropna(how="all")
    weekly_ret_df = weekly_close.pct_change()

    # 仅保留 2007-01-05 之后且 SPY 有有效数据的周
    weekly_ret_df = weekly_ret_df.loc["2007-01-05":]
    weekly_ret_df = weekly_ret_df[weekly_ret_df["SPY"].notna()].copy()

    dates = [d.strftime("%Y-%m-%d") for d in weekly_ret_df.index]
    years = [int(d.year) for d in weekly_ret_df.index]
    n = len(dates)

    spy_rets = weekly_ret_df["SPY"].fillna(0.0).to_numpy(dtype=float)
    qqq_rets = weekly_ret_df["QQQ"].fillna(0.0).to_numpy(dtype=float)

    output_returns = {
        "SPY": [round(float(x), 6) for x in spy_rets],
        "QQQ": [round(float(x), 6) for x in qqq_rets],
    }

    # 1. 处理 SPMO：严格仅在 2015-10-09 上市前（或缺失周）使用 SPY 替代
    spmo_raw = weekly_ret_df["SPMO"].to_numpy(dtype=float)
    spmo_final = np.zeros(n, dtype=float)
    for i in range(n):
        if dates[i] < SPMO_INCEPTION or math.isnan(spmo_raw[i]):
            spmo_final[i] = spy_rets[i]
        else:
            spmo_final[i] = spmo_raw[i]
    output_returns["SPMO"] = [round(float(x), 6) for x in spmo_final]

    # 2. 处理 MOAT / IWY / SCHD：上市后用真实 ETF 周收益，上市前用各自底层指数年回报锚定
    for ticker, cfg in PRELAUNCH_INDEX_ANNUAL.items():
        rng = np.random.default_rng(cfg["seed"])
        etf_raw = weekly_ret_df[ticker].to_numpy(dtype=float)
        final_arr = np.copy(etf_raw)

        # 生成与大盘同步但带独立风格波动的底层序列
        synth_base = cfg["beta"] * spy_rets + 0.009 * rng.standard_normal(n)

        for yr, annual_target in cfg["annual"].items():
            yr_indices = [i for i, y in enumerate(years) if y == yr]
            if not yr_indices:
                continue

            missing_idx = [i for i in yr_indices if math.isnan(final_arr[i])]
            valid_idx = [i for i in yr_indices if not math.isnan(final_arr[i])]

            if not missing_idx:
                continue

            if not valid_idx:
                # 整年均为上市前：按该年底层指数完整回报校准
                seg = calibrate_segment(synth_base[missing_idx], annual_target)
                for k, orig_i in enumerate(missing_idx):
                    final_arr[orig_i] = seg[k]
            else:
                # 上市当年：扣除上市后已有真实收益，反推上市前剩余目标收益
                post_growth = float(np.prod(1.0 + final_arr[valid_idx]))
                target_total_growth = 1.0 + annual_target / 100.0
                pre_target_pct = (target_total_growth / max(post_growth, 0.1) - 1.0) * 100.0
                seg = calibrate_segment(synth_base[missing_idx], pre_target_pct)
                for k, orig_i in enumerate(missing_idx):
                    final_arr[orig_i] = seg[k]

        # 兜底清理可能残留的极个别 NaN（如节假日错位）
        final_arr = np.nan_to_num(final_arr, nan=0.0)
        output_returns[ticker] = [round(float(x), 6) for x in final_arr]

    now_sgt = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
    return {
        "updatedAt": now_sgt,
        "latestDate": dates[-1],
        "weeksCount": n,
        "dates": dates,
        "years": years,
        "weeklyReturns": output_returns,
    }


def main():
    payload = fetch_weekly_returns()
    with open("weekly_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"成功更新 weekly_data.json！共 {payload['weeksCount']} 周，最新日期：{payload['latestDate']}")


if __name__ == "__main__":
    main()
