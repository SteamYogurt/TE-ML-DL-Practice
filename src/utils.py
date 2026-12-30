# -*- coding: utf-8 -*-
"""Common utilities, metadata, and plotting setup for Tennessee Eastman (TE) experiments."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIG_BASIC_DIR = PROJECT_ROOT / "figures" / "basic"
FIG_ADV_DIR = PROJECT_ROOT / "figures" / "advanced"
RES_BASIC_DIR = PROJECT_ROOT / "results" / "basic"
RES_ADV_DIR = PROJECT_ROOT / "results" / "advanced"
REPORT_DIR = PROJECT_ROOT / "report"

for _d in [DATA_PROCESSED_DIR, FIG_BASIC_DIR, FIG_ADV_DIR, RES_BASIC_DIR, RES_ADV_DIR, REPORT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [f"XMEAS({i})" for i in range(1, 42)] + [f"XMV({i})" for i in range(1, 12)]

FEATURE_INFO = {
    "XMEAS(1)": ("A Feed (stream 1)", "A进料流量(流股1)", "kscmh"),
    "XMEAS(2)": ("D Feed (stream 2)", "D进料流量(流股2)", "kg/hr"),
    "XMEAS(3)": ("E Feed (stream 3)", "E进料流量(流股3)", "kg/hr"),
    "XMEAS(4)": ("A and C Feed (stream 4)", "A与C进料流量(流股4)", "kscmh"),
    "XMEAS(5)": ("Recycle Flow (stream 8)", "循环气流量(流股8)", "kscmh"),
    "XMEAS(6)": ("Reactor Feed Rate (stream 6)", "反应器进料速率(流股6)", "kscmh"),
    "XMEAS(7)": ("Reactor Pressure", "反应器压力", "kPa gauge"),
    "XMEAS(8)": ("Reactor Level", "反应器液位", "%"),
    "XMEAS(9)": ("Reactor Temperature", "反应器温度", "°C"),
    "XMEAS(10)": ("Purge Rate (stream 9)", "放空速率(流股9)", "kscmh"),
    "XMEAS(11)": ("Product Sep Temp", "产品分离器温度", "°C"),
    "XMEAS(12)": ("Product Sep Level", "产品分离器液位", "%"),
    "XMEAS(13)": ("Prod Sep Pressure", "产品分离器压力", "kPa gauge"),
    "XMEAS(14)": ("Prod Sep Underflow (stream 10)", "分离器底流(流股10)", "m³/hr"),
    "XMEAS(15)": ("Stripper Level", "汽提塔液位", "%"),
    "XMEAS(16)": ("Stripper Pressure", "汽提塔压力", "kPa gauge"),
    "XMEAS(17)": ("Stripper Underflow (stream 11)", "汽提塔底流(流股11)", "m³/hr"),
    "XMEAS(18)": ("Stripper Temperature", "汽提塔温度", "°C"),
    "XMEAS(19)": ("Stripper Steam Flow", "汽提塔蒸汽流量", "kg/hr"),
    "XMEAS(20)": ("Compressor Work", "压缩机功率", "kW"),
    "XMEAS(21)": ("Reactor Cooling Water Outlet Temp", "反应器冷却水出口温度", "°C"),
    "XMEAS(22)": ("Separator Cooling Water Outlet Temp", "分离器冷却水出口温度", "°C"),
    "XMEAS(23)": ("Feed Comp A", "进料组分A", "mol%"),
    "XMEAS(24)": ("Feed Comp B", "进料组分B", "mol%"),
    "XMEAS(25)": ("Feed Comp C", "进料组分C", "mol%"),
    "XMEAS(26)": ("Feed Comp D", "进料组分D", "mol%"),
    "XMEAS(27)": ("Feed Comp E", "进料组分E", "mol%"),
    "XMEAS(28)": ("Feed Comp F", "进料组分F", "mol%"),
    "XMEAS(29)": ("Purge Comp A", "放空气组分A", "mol%"),
    "XMEAS(30)": ("Purge Comp B", "放空气组分B", "mol%"),
    "XMEAS(31)": ("Purge Comp C", "放空气组分C", "mol%"),
    "XMEAS(32)": ("Purge Comp D", "放空气组分D", "mol%"),
    "XMEAS(33)": ("Purge Comp E", "放空气组分E", "mol%"),
    "XMEAS(34)": ("Purge Comp F", "放空气组分F", "mol%"),
    "XMEAS(35)": ("Purge Comp G", "放空气组分G", "mol%"),
    "XMEAS(36)": ("Purge Comp H", "放空气组分H", "mol%"),
    "XMEAS(37)": ("Product Comp D", "产品组分D", "mol%"),
    "XMEAS(38)": ("Product Comp E", "产品组分E", "mol%"),
    "XMEAS(39)": ("Product Comp F", "产品组分F", "mol%"),
    "XMEAS(40)": ("Product Comp G", "产品组分G", "mol%"),
    "XMEAS(41)": ("Product Comp H", "产品组分H", "mol%"),
    "XMV(1)": ("D Feed Flow Valve", "D进料阀(流股2)", "%"),
    "XMV(2)": ("E Feed Flow Valve", "E进料阀(流股3)", "%"),
    "XMV(3)": ("A Feed Flow Valve", "A进料阀(流股1)", "%"),
    "XMV(4)": ("A and C Feed Flow Valve", "A与C进料阀(流股4)", "%"),
    "XMV(5)": ("Compressor Recycle Valve", "压缩机循环阀", "%"),
    "XMV(6)": ("Purge Valve", "放空阀(流股9)", "%"),
    "XMV(7)": ("Separator Pot Liquid Valve", "分离器液位阀(流股10)", "%"),
    "XMV(8)": ("Stripper Liquid Product Valve", "汽提塔产品阀(流股11)", "%"),
    "XMV(9)": ("Stripper Steam Valve", "汽提塔蒸汽阀", "%"),
    "XMV(10)": ("Reactor Cooling Water Valve", "反应器冷却水阀", "%"),
    "XMV(11)": ("Condenser Cooling Water Valve", "冷凝器冷却水阀", "%"),
}

FAULT_INFO = {
    0: ("Normal", "正常工况", "无"),
    1: ("IDV(1)", "A/C进料比变化，B组分恒定(流股4)", "阶跃"),
    2: ("IDV(2)", "B组分变化，A/C进料比恒定(流股4)", "阶跃"),
    3: ("IDV(3)", "D进料温度变化(流股2)", "阶跃"),
    4: ("IDV(4)", "反应器冷却水入口温度变化", "阶跃"),
    5: ("IDV(5)", "冷凝器冷却水入口温度变化", "阶跃"),
    6: ("IDV(6)", "A进料损失(流股1)", "阶跃"),
    7: ("IDV(7)", "C进料总管压力损失(流股4)", "阶跃"),
    8: ("IDV(8)", "A/B/C进料组分随机波动(流股4)", "随机波动"),
    9: ("IDV(9)", "D进料温度随机波动(流股2)", "随机波动"),
    10: ("IDV(10)", "C进料温度随机波动(流股4)", "随机波动"),
    11: ("IDV(11)", "反应器冷却水入口温度随机波动", "随机波动"),
    12: ("IDV(12)", "冷凝器冷却水入口温度随机波动", "随机波动"),
    13: ("IDV(13)", "反应动力学缓慢漂移", "慢漂移"),
    14: ("IDV(14)", "反应器冷却水阀粘滞", "粘滞"),
    15: ("IDV(15)", "冷凝器冷却水阀粘滞", "粘滞"),
    16: ("IDV(16)", "未知故障16", "未知"),
    17: ("IDV(17)", "未知故障17", "未知"),
    18: ("IDV(18)", "未知故障18", "未知"),
    19: ("IDV(19)", "未知故障19", "未知"),
    20: ("IDV(20)", "未知故障20", "未知"),
    21: ("IDV(21)", "流股4阀门卡在稳态位置", "恒定位置"),
}

# Academic-grade colorblind-friendly palette
PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f",
]


def setup_plot_style() -> None:
    """Configure matplotlib for crisp Chinese + English publication figures."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    cn_candidates = ["Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC", "KaiTi"]
    chosen = next((c for c in cn_candidates if c in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.sans-serif": [chosen, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def load_te_raw_file(fault_id: int, is_test: bool = False) -> np.ndarray:
    """Load a raw Braatz TE .dat file and guarantee shape (n_samples, 52)."""
    suffix = "_te" if is_test else ""
    path = DATA_RAW_DIR / f"d{fault_id:02d}{suffix}.dat"
    arr = np.loadtxt(path)
    # Braatz's d00.dat is famously stored transposed as (52, 500)
    if arr.shape[0] == 52 and arr.shape[1] != 52:
        arr = arr.T
    assert arr.shape[1] == 52, f"Unexpected shape for {path}: {arr.shape}"
    return arr.astype(np.float64)


def load_classification_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_PROCESSED_DIR / "te_classification_train.csv")
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "te_classification_test.csv")
    return train_df, test_df


def load_prediction_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_PROCESSED_DIR / "te_prediction_train.csv")
    val_df = pd.read_csv(DATA_PROCESSED_DIR / "te_prediction_val.csv")
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "te_prediction_test.csv")
    return train_df, val_df, test_df
