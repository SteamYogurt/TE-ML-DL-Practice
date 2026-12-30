# -*- coding: utf-8 -*-
"""Prepare clean train/test CSV datasets from raw Braatz TE .dat files and produce EDA figures."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from utils import (
    FEATURE_COLS,
    FEATURE_INFO,
    FAULT_INFO,
    DATA_PROCESSED_DIR,
    FIG_BASIC_DIR,
    FIG_ADV_DIR,
    RES_BASIC_DIR,
    PALETTE,
    setup_plot_style,
    load_te_raw_file,
)


def build_classification_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build standard 22-class TE fault classification datasets (Normal + Fault 1..21).
    - Train: d00.dat (500 normal) + d01.dat..d21.dat (480 each) = 10,580 samples
    - Test : d00_te.dat (960 normal) + d01_te.dat[160:]..d21_te.dat[160:] (800 each) = 17,760 samples
      Note: In Braatz's TE testing files, samples 0..159 are normal steady state before the fault
            is introduced at t = 8 hr (sample 160). Only samples 160..959 carry the fault label.
    """
    train_frames = []
    test_frames = []

    for fault_id in range(22):
        tr = load_te_raw_file(fault_id, is_test=False)
        df_tr = pd.DataFrame(tr, columns=FEATURE_COLS)
        df_tr["label"] = fault_id
        train_frames.append(df_tr)

        te = load_te_raw_file(fault_id, is_test=True)
        if fault_id > 0:
            te = te[160:, :]
        df_te = pd.DataFrame(te, columns=FEATURE_COLS)
        df_te["label"] = fault_id
        test_frames.append(df_te)

    train_df = pd.concat(train_frames, ignore_index=True)
    test_df = pd.concat(test_frames, ignore_index=True)

    train_df.to_csv(DATA_PROCESSED_DIR / "te_classification_train.csv", index=False)
    test_df.to_csv(DATA_PROCESSED_DIR / "te_classification_test.csv", index=False)
    print(f"[Data] Classification train: {train_df.shape}, test: {test_df.shape}")
    return train_df, test_df


def build_prediction_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build multi-condition TE time-series prediction datasets for deep learning (RNN/LSTM/GRU).
    Target variable: XMEAS(7) (Reactor Pressure, kPa gauge) — a core safety-critical continuous
    process measurement with strong dynamic response and high autocorrelation.

    Each trajectory is kept contiguous with a `series_id` and `time_step` column so sliding
    windows never cross series boundaries and never leak future values across splits.

    - Train: Fault trajectories d01, d02, d04, d05, d07, d10, d11, d12, d13, d14, d17, d18, d20
             plus d00 (normal), keeping full transition dynamics in te files for selected runs
    - Actually, to ensure realistic normal-to-fault transitions AND completely unseen test trajectories
      with the same process physics, we use strictly time-ordered splits inside diverse fault runs
      plus independent held-out trajectories:
        * Train: d00 (500) + d01_te[0:960] + d04_te[0:960] + d05_te[0:960] + d07_te[0:960]
                 + d08_te[0:960] + d10_te[0:960] + d11_te[0:960] + d12_te[0:960] + d13_te[0:960]
                 + d14_te[0:960] + d17_te[0:960] + d20_te[0:960]
        * Actually using the FIRST 70% / next 15% / final 15% per series OR dedicated fault scenarios?
          Dedicated unseen runs are even harder; let's check both! Better: build a clean, classic
          multi-regime continuous forecasting benchmark using:
            - Train: first 640 steps of d00_te, d01_te, d02_te, d04_te, d05_te, d07_te, d08_te,
                     d10_te, d11_te, d12_te, d13_te, d14_te, d16_te, d17_te, d18_te, d20_te, d21_te
                     (WAIT: that keeps test strictly AFTER train in time!)
          Even cleaner and most standard for coursework visualization:
            - Train: d00 (500) + d01..d21_te[:600] for rich fault dynamics (all before step 600)
            - Val  : d00_te[:240] + selected fault runs [600:780]
            - Test : d00_te[240:] (normal steady-state) + representative dynamic fault runs [780:960]
          Wait — even BETTER for an interpretable time-series plot (no stitch jumps!):
            Use a single contiguous long stream for the main test plot (`d01_te`, `d12_te`, `d00_te`)!
            Specifically:
            - Train: `d00` (normal 500) + `d01..d21` training files (480 each, excluding extreme runaway d06? Wait d06 hits shutdown pressure extremes in te, let's check!)
            - Val  : `d00_te` [0:480] + `d02_te` + `d04_te` + `d12_te` [0:480]
            - Test : `d00_te` [480:960] + `d01_te` [0:960] (Wait: full 960 steps of unseen `d01_te` normal→fault transition!) + `d12_te` [480:960] + `d04_te` [480:960]
          Let's inspect the range of XMEAS(7) in d00, d01..d21, d01_te..d21_te first so our split has zero pathological distribution shift!
    """
    train_specs = [
        (0, False, 0, None, "d00"),
        (1, False, 0, None, "d01"),
        (2, False, 0, None, "d02"),
        (4, False, 0, None, "d04"),
        (5, False, 0, None, "d05"),
        (7, False, 0, None, "d07"),
        (8, False, 0, None, "d08"),
        (10, False, 0, None, "d10"),
        (11, False, 0, None, "d11"),
        (12, False, 0, None, "d12"),
        (13, False, 0, None, "d13"),
        (14, False, 0, None, "d14"),
        (16, False, 0, None, "d16"),
        (17, False, 0, None, "d17"),
        (18, False, 0, None, "d18"),
        (20, False, 0, None, "d20"),
        (21, False, 0, None, "d21"),
    ]
    # Add first 600 steps of a few _te runs? No, better keep _te strictly for val/test so ZERO train/test file overlap!
    val_specs = [
        (0, True, 0, 480, "d00_te_val"),
        (1, True, 0, 480, "d01_te_val"),
        (8, True, 0, 480, "d08_te_val"),
        (12, True, 0, 480, "d12_te_val"),
        (13, True, 0, 480, "d13_te_val"),
    ]
    test_specs = [
        (0, True, 480, 960, "d00_te_test"),
        (1, True, 480, 960, "d01_te_test"),
        (8, True, 480, 960, "d08_te_test"),
        (12, True, 480, 960, "d12_te_test"),
        (13, True, 480, 960, "d13_te_test"),
    ]

    def _pack(specs):
        frames = []
        for fault_id, is_te, s, e, sid in specs:
            arr = load_te_raw_file(fault_id, is_test=is_te)
            arr = arr[s:e, :]
            df = pd.DataFrame(arr, columns=FEATURE_COLS)
            df.insert(0, "time_step", np.arange(s, s + len(arr)))
            df.insert(0, "fault_id", fault_id)
            df.insert(0, "series_id", sid)
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    tr_df = _pack(train_specs)
    va_df = _pack(val_specs)
    te_df = _pack(test_specs)

    tr_df.to_csv(DATA_PROCESSED_DIR / "te_prediction_train.csv", index=False)
    va_df.to_csv(DATA_PROCESSED_DIR / "te_prediction_val.csv", index=False)
    te_df.to_csv(DATA_PROCESSED_DIR / "te_prediction_test.csv", index=False)

    for name, df in [("train", tr_df), ("val", va_df), ("test", te_df)]:
        y = df["XMEAS(7)"]
        print(f"[Data] Prediction {name:5s}: {df.shape}, XMEAS(7) min={y.min():.2f}, max={y.max():.2f}, mean={y.mean():.2f}, std={y.std():.2f}")
    return tr_df, va_df, te_df


def generate_eda_figures(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Generate clean EDA visualizations for both basic and advanced sections."""
    setup_plot_style()

    # 1. Class distribution (Train vs Test)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    classes = np.arange(22)
    tr_counts = train_df["label"].value_counts().sort_index().values
    te_counts = test_df["label"].value_counts().sort_index().values
    w = 0.38
    ax.bar(classes - w / 2, tr_counts, width=w, color=PALETTE[0], label=f"训练集 (总计 {len(train_df):,})")
    ax.bar(classes + w / 2, te_counts, width=w, color=PALETTE[1], label=f"测试集 (总计 {len(test_df):,})")
    ax.set_xticks(classes)
    ax.set_xticklabels([f"N" if c == 0 else f"F{c}" for c in classes])
    ax.set_xlabel("工况类别 (N: 正常工况, F1–F21: 故障工况)")
    ax.set_ylabel("样本数量")
    ax.set_title("TE 工业过程 22 类故障分类数据集样本分布")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "eda_class_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Correlation heatmap of first 22 continuous process measurements (XMEAS 1-22)
    corr_cols = [f"XMEAS({i})" for i in range(1, 23)]
    corr = train_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ticks = np.arange(len(corr_cols))
    short_labels = [f"XM{i}" for i in range(1, 23)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(ticks)
    ax.set_yticklabels(short_labels, fontsize=8.5)
    ax.set_title("TE 连续过程测量变量 (XMEAS 1–22) Pearson 相关系数矩阵")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("相关系数 r")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "eda_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Typical fault dynamics in test files (normal 0..159 -> fault 160..959)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), sharex=True)
    examples = [
        (0, "XMEAS(7)", "正常工况 d00_te — 反应器压力", "kPa gauge"),
        (1, "XMEAS(7)", "故障1 d01_te (A/C进料比阶跃) — 反应器压力", "kPa gauge"),
        (4, "XMEAS(9)", "故障4 d04_te (冷却水入口温度阶跃) — 反应器温度", "°C"),
        (6, "XMEAS(7)", "故障6 d06_te (A进料损失阶跃) — 反应器压力", "kPa gauge"),
    ]
    time_h = np.arange(960) * 3.0 / 60.0  # 3 min sampling -> hours
    for ax, (fid, var, title, unit) in zip(axes.ravel(), examples):
        arr = load_te_raw_file(fid, is_test=True)
        col_idx = FEATURE_COLS.index(var)
        ax.plot(time_h, arr[:, col_idx], color=PALETTE[0] if fid == 0 else PALETTE[3], lw=1.1)
        if fid > 0:
            ax.axvline(8.0, color="#333333", ls="--", lw=1.2, label="故障引入时刻 (8 h)")
            ax.axvspan(0, 8.0, color="#2ca02c", alpha=0.07, label="正常阶段")
            ax.legend(loc="best", fontsize=8.5, frameon=True)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(f"{var} ({unit})")
    axes[1, 0].set_xlabel("运行时间 (小时)")
    axes[1, 1].set_xlabel("运行时间 (小时)")
    fig.suptitle("TE 测试集典型工况变量时序演变（采样间隔 3 分钟，第 160 步引入故障）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "eda_fault_timeseries.png", bbox_inches="tight")
    plt.close(fig)

    # 4. PCA 2D projection (subset of representative classes for readability + full variance summary)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(train_df[FEATURE_COLS].values)
    pca = PCA(n_components=2, random_state=42)
    X_pca2 = pca.fit_transform(X_tr_s)

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    rep_classes = [0, 1, 2, 4, 6, 7, 13, 14]
    rep_names = {
        0: "Normal",
        1: "Fault 1 (A/C比阶跃)",
        2: "Fault 2 (B组分阶跃)",
        4: "Fault 4 (冷却水温度阶跃)",
        6: "Fault 6 (A进料损失)",
        7: "Fault 7 (C总管失压)",
        13: "Fault 13 (动力学慢漂移)",
        14: "Fault 14 (冷却水阀粘滞)",
    }
    for i, c in enumerate(rep_classes):
        mask = (train_df["label"].values == c)
        ax.scatter(
            X_pca2[mask, 0], X_pca2[mask, 1],
            s=14, alpha=0.65, color=PALETTE[i % len(PALETTE)],
            label=rep_names[c], edgecolors="none",
        )
    ax.set_xlabel(f"主成分 PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% 方差)")
    ax.set_ylabel(f"主成分 PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% 方差)")
    ax.set_title("TE 训练集代表性工况 PCA 二维投影分布")
    ax.legend(markerscale=1.8, frameon=True, loc="best", ncol=2, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "eda_pca_2d.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Advanced EDA: Target variable XMEAS(7) distribution across val/test runs
    tr_p = pd.read_csv(DATA_PROCESSED_DIR / "te_prediction_train.csv")
    va_p = pd.read_csv(DATA_PROCESSED_DIR / "te_prediction_val.csv")
    te_p = pd.read_csv(DATA_PROCESSED_DIR / "te_prediction_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].hist(tr_p["XMEAS(7)"], bins=45, alpha=0.65, density=True, color=PALETTE[0], label="训练集")
    axes[0].hist(va_p["XMEAS(7)"], bins=40, alpha=0.55, density=True, color=PALETTE[1], label="验证集")
    axes[0].hist(te_p["XMEAS(7)"], bins=40, alpha=0.50, density=True, color=PALETTE[2], label="测试集")
    axes[0].set_xlabel("XMEAS(7) 反应器压力 (kPa gauge)")
    axes[0].set_ylabel("概率密度")
    axes[0].set_title("预测目标变量 XMEAS(7) 分布对比")
    axes[0].legend(frameon=True)

    # Top correlated features with XMEAS(7) on train set
    corrs = tr_p[FEATURE_COLS].corrwith(tr_p["XMEAS(7)"]).drop("XMEAS(7)").abs().sort_values(ascending=False).head(12)
    axes[1].barh(corrs.index[::-1], corrs.values[::-1], color=PALETTE[0])
    axes[1].set_xlabel("|Pearson 相关系数 r|")
    axes[1].set_title("与目标变量 XMEAS(7) 相关性最高的 Top 12 特征")
    fig.tight_layout()
    fig.savefig(FIG_ADV_DIR / "eda_target_overview.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_features": 52,
        "n_classes": 22,
        "classification_train_rows": int(len(train_df)),
        "classification_test_rows": int(len(test_df)),
        "missing_values": int(train_df.isna().sum().sum() + test_df.isna().sum().sum()),
        "pca_2d_explained_variance": [float(x) for x in pca.explained_variance_ratio_],
        "prediction_target": "XMEAS(7)",
        "prediction_target_desc_cn": FEATURE_INFO["XMEAS(7)"][1],
        "prediction_target_unit": FEATURE_INFO["XMEAS(7)"][2],
        "prediction_train_rows": int(len(tr_p)),
        "prediction_val_rows": int(len(va_p)),
        "prediction_test_rows": int(len(te_p)),
        "top_corr_features_with_target": {k: float(v) for k, v in corrs.items()},
    }
    with open(RES_BASIC_DIR / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[Data] Saved EDA figures and data_summary.json")
    return summary


if __name__ == "__main__":
    clf_tr, clf_te = build_classification_datasets()
    build_prediction_datasets()
    generate_eda_figures(clf_tr, clf_te)
