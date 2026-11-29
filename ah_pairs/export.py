"""研究导出：指标表、LaTeX 和 PNG。"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from ah_pairs.i18n import tx


def metrics_table(result: dict, name: str, a_code: str, h_code: str) -> pd.DataFrame:
    eg = result["eg"]
    hl = result.get("half_life_static") or {}
    adf = result.get("residual_adf") or {}
    stats = result["stats"]
    frame = result["frame"]
    rows = [
        ("公司", name),
        ("A股", a_code),
        ("H股", h_code),
        ("最近交易日", str(pd.Timestamp(frame.index.max()).date())),
        ("重叠交易日", eg["nobs"]),
        ("EG t", eg["t_stat"]),
        ("EG p", eg["pvalue"]),
        ("全样本 beta", eg["beta"]),
        ("AR1 phi", hl.get("phi")),
        ("半衰期", hl.get("half_life")),
        ("残差 ADF 统计量", adf.get("adf_stat")),
        ("残差 ADF p", adf.get("adf_pvalue")),
        ("净收益", stats["total_return"]),
        ("夏普", stats["sharpe"]),
        ("最大回撤", stats["max_drawdown"]),
        ("交易次数", stats["n_trades"]),
        ("胜率", stats["win_rate"]),
        ("平均持仓天数", stats["avg_holding_days"]),
        ("年化换手", stats["turnover"]),
        ("Calmar", stats["calmar"]),
    ]
    return pd.DataFrame(rows, columns=["项目", "数值"])


def metrics_latex(table: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{lr}",
        r"\hline",
    ]
    for _, row in table.iterrows():
        value = row["数值"]
        if isinstance(value, float) and np.isfinite(value):
            text = f"{value:.4g}"
        else:
            text = "—" if value is None or (isinstance(value, float) and not np.isfinite(value)) else str(value)
        lines.append(f"{row['项目']} & {text} \\\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines)


def chosen_cjk_font() -> str:
    """优先用能画中文的字体。容器里是 Noto Sans CJK，Windows 上通常是微软雅黑。"""
    try:
        from matplotlib import font_manager
    except Exception:
        return "DejaVu Sans"
    wanted = (
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
    )
    names = {font.name for font in font_manager.fontManager.ttflist}
    for name in wanted:
        if name in names:
            return name
    return "DejaVu Sans"


def _png(draw) -> bytes | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [chosen_cjk_font(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=140)
    fig.patch.set_facecolor("#F4EEE1")
    ax.set_facecolor("#F4EEE1")
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#0C3123")
    ax.tick_params(colors="#0C3123")
    draw(ax)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def spread_png(frame: pd.DataFrame, z_window: int) -> bytes | None:
    def draw(ax):
        spread = frame["spread"]
        mean = spread.rolling(z_window, min_periods=z_window).mean()
        std = spread.rolling(z_window, min_periods=z_window).std()
        ax.fill_between(frame.index, mean - 2 * std, mean + 2 * std, color="#0C3123", alpha=0.08)
        ax.fill_between(frame.index, mean - std, mean + std, color="#0C3123", alpha=0.16)
        ax.plot(frame.index, mean, color="#8a8175", lw=0.8, ls=":")
        ax.plot(frame.index, spread, color="#0C3123", lw=1.1)
        ax.set_title(tx("交易价差", "Traded spread"))

    return _png(draw)


def equity_png(frame: pd.DataFrame) -> bytes | None:
    def draw(ax):
        ax.plot(frame.index, frame["equity"], color="#0C3123", lw=1.3, label="策略")
        ax.set_title(tx("策略净值", "Strategy equity"))

    return _png(draw)
