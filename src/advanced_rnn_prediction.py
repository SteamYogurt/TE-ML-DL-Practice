# -*- coding: utf-8 -*-
"""
附加题（20分）：基于深度学习（PyTorch RNN / LSTM / GRU）的 TE 工业过程时间序列预测与优化实践
- 预测目标：反应器压力 XMEAS(7) (kPa gauge)，严格遵循时间顺序与序列边界构造滑动窗口
- 基线模型：Vanilla RNN（全 52 维输入，单层隐藏层 32，Adam lr=2e-3）
- 优化消融：
  1. Baseline RNN (全 52 维, seq_len=12, hidden=32, layers=1)
  2. 特征选择 RNN (相关性 + 互信息精选 Top-16 相关特征, 去除冗余噪声)
  3. PCA 降维 RNN (保留 95% 累计方差的主成分输入)
  4. 超参数调优 RNN (Top-16 特征, seq_len=20, hidden=64, layers=2, dropout=0.2, CosineAnnealingLR)
  5. 结构升级 GRU (Top-16 特征, 2-layer GRU + Dropout + CosineAnnealingLR)
  6. 结构升级 LSTM (Top-16 特征, 2-layer LSTM + Dropout + CosineAnnealingLR)
  7. 附加对比：坚持法（Persistence Naive Baseline: y_hat(t+1)=y(t)），验证深度学习真实增量价值
- 评价指标：MAE, MSE, RMSE, R^2（物理量纲 kPa gauge 与归一化空间双报告）
"""

import json
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils import (
    FEATURE_COLS,
    FIG_ADV_DIR,
    RES_ADV_DIR,
    PALETTE,
    setup_plot_style,
    load_prediction_data,
)

TARGET_COL = "XMEAS(7)"
TARGET_IDX = FEATURE_COLS.index(TARGET_COL)
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_windows(df: pd.DataFrame, x_data: np.ndarray, y_scaled: np.ndarray, y_raw: np.ndarray, seq_len: int):
    """Build sliding windows strictly within each series_id so boundaries never bleed."""
    X_list, ys_list, yr_list, sid_list, ts_list = [], [], [], [], []
    start = 0
    for sid, grp in df.groupby("series_id", sort=False):
        n = len(grp)
        xs = x_data[start:start + n]
        yss = y_scaled[start:start + n]
        yrs = y_raw[start:start + n]
        ts = grp["time_step"].values
        # Predict step t using window [t - seq_len, ..., t - 1]
        for t in range(seq_len, n):
            X_list.append(xs[t - seq_len:t])
            ys_list.append(yss[t])
            yr_list.append(yrs[t])
            sid_list.append(sid)
            ts_list.append(int(ts[t]))
        start += n
    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(ys_list, dtype=np.float32),
        np.asarray(yr_list, dtype=np.float64),
        np.asarray(sid_list),
        np.asarray(ts_list),
    )


class RecurrentRegressor(nn.Module):
    def __init__(self, cell_type: str, input_dim: int, hidden_size: int = 32, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.cell_type = cell_type.upper()
        drop = dropout if num_layers > 1 else 0.0
        if self.cell_type == "RNN":
            self.rnn = nn.RNN(input_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=drop)
        elif self.cell_type == "GRU":
            self.rnn = nn.GRU(input_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=drop)
        elif self.cell_type == "LSTM":
            self.rnn = nn.LSTM(input_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=drop)
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}")

        self.head = nn.Sequential(
            nn.Dropout(dropout if dropout > 0 else 0.0),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


def train_and_eval(
    cfg: dict,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    X_tr_feat: np.ndarray,
    X_va_feat: np.ndarray,
    X_te_feat: np.ndarray,
    y_scaler: StandardScaler,
    y_tr_raw: np.ndarray,
    y_va_raw: np.ndarray,
    y_te_raw: np.ndarray,
    device: torch.device,
):
    set_seed(SEED)
    seq_len = cfg["seq_len"]
    y_tr_s = y_scaler.transform(y_tr_raw.reshape(-1, 1)).ravel()
    y_va_s = y_scaler.transform(y_va_raw.reshape(-1, 1)).ravel()
    y_te_s = y_scaler.transform(y_te_raw.reshape(-1, 1)).ravel()

    X_tr_w, y_tr_w, _, _, _ = make_windows(tr_df, X_tr_feat, y_tr_s, y_tr_raw, seq_len)
    X_va_w, y_va_w, _, _, _ = make_windows(va_df, X_va_feat, y_va_s, y_va_raw, seq_len)
    X_te_w, y_te_w, y_te_orig, te_sids, te_ts = make_windows(te_df, X_te_feat, y_te_s, y_te_raw, seq_len)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_w), torch.from_numpy(y_tr_w)),
        batch_size=cfg["batch_size"], shuffle=True,
    )
    va_x_t = torch.from_numpy(X_va_w).to(device)
    va_y_t = torch.from_numpy(y_va_w).to(device)
    te_x_t = torch.from_numpy(X_te_w).to(device)

    model = RecurrentRegressor(
        cell_type=cfg["cell_type"],
        input_dim=X_tr_feat.shape[1],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.05)
        if cfg["use_scheduler"] else None
    )
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    history = []
    t0 = time.time()

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        tr_losses = []
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_losses.append(loss.item())
        if scheduler is not None:
            scheduler.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(va_x_t)
            va_loss = criterion(va_pred, va_y_t).item()
            va_mae_s = torch.mean(torch.abs(va_pred - va_y_t)).item()

        tr_loss = float(np.mean(tr_losses))
        history.append({
            "epoch": ep,
            "train_mse_scaled": tr_loss,
            "val_mse_scaled": float(va_loss),
            "val_mae_scaled": float(va_mae_s),
        })
        if va_loss < best_val:
            best_val = va_loss
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_pred_s = model(te_x_t).cpu().numpy()

    te_pred_raw = y_scaler.inverse_transform(te_pred_s.reshape(-1, 1)).ravel()

    mse_raw = float(mean_squared_error(y_te_orig, te_pred_raw))
    rmse_raw = float(np.sqrt(mse_raw))
    mae_raw = float(mean_absolute_error(y_te_orig, te_pred_raw))
    r2 = float(r2_score(y_te_orig, te_pred_raw))

    mse_s = float(mean_squared_error(y_te_w, te_pred_s))
    mae_s = float(mean_absolute_error(y_te_w, te_pred_s))
    rmse_s = float(np.sqrt(mse_s))

    n_params = sum(p.numel() for p in model.parameters())
    metrics = {
        "name": cfg["name"],
        "short_name": cfg["short_name"],
        "cell_type": cfg["cell_type"],
        "feat_mode": cfg["feat_mode"],
        "input_dim": int(X_tr_feat.shape[1]),
        "seq_len": int(seq_len),
        "hidden_size": int(cfg["hidden_size"]),
        "num_layers": int(cfg["num_layers"]),
        "dropout": float(cfg["dropout"]),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "mae": mae_raw,
        "mse": mse_raw,
        "rmse": rmse_raw,
        "r2": r2,
        "mae_scaled": mae_s,
        "mse_scaled": mse_s,
        "rmse_scaled": rmse_s,
        "train_time_s": float(train_time),
    }
    return metrics, pd.DataFrame(history), y_te_orig, te_pred_raw, te_sids, te_ts


def main() -> None:
    setup_plot_style()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Advanced] Using PyTorch {torch.__version__} on device: {device}")

    tr_df, va_df, te_df = load_prediction_data()

    y_tr_raw = tr_df[TARGET_COL].values.astype(np.float64)
    y_va_raw = va_df[TARGET_COL].values.astype(np.float64)
    y_te_raw = te_df[TARGET_COL].values.astype(np.float64)

    # Fit scalers strictly on training set
    x_scaler = StandardScaler()
    X_tr_all = x_scaler.fit_transform(tr_df[FEATURE_COLS].values)
    X_va_all = x_scaler.transform(va_df[FEATURE_COLS].values)
    X_te_all = x_scaler.transform(te_df[FEATURE_COLS].values)

    y_scaler = StandardScaler()
    y_scaler.fit(y_tr_raw.reshape(-1, 1))

    # Feature selection on training set ONLY: combine |Pearson r| rank + Mutual Information rank
    abs_corr = np.abs(tr_df[FEATURE_COLS].corrwith(tr_df[TARGET_COL]).values)
    abs_corr = np.nan_to_num(abs_corr, nan=0.0)
    mi = mutual_info_regression(X_tr_all, y_tr_raw, random_state=SEED, n_neighbors=5)
    # Always keep target history itself plus top features by combined normalized score
    score = 0.5 * (abs_corr / (abs_corr.max() + 1e-12)) + 0.5 * (mi / (mi.max() + 1e-12))
    score[TARGET_IDX] = 10.0  # ensure target lag itself is included
    top_k = 16
    sel_idx = np.argsort(score)[::-1][:top_k]
    selected_features = [FEATURE_COLS[i] for i in sel_idx]
    print(f"[Advanced] Top-{top_k} selected features: {selected_features}")

    # Plot feature selection score chart
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    show_idx = np.argsort(score)[::-1]
    show_idx = [i for i in show_idx if i != TARGET_IDX][:15]
    y_lbls = [FEATURE_COLS[i] for i in show_idx][::-1]
    c_vals = abs_corr[show_idx][::-1]
    m_vals = (mi[show_idx] / (mi.max() + 1e-12))[::-1]
    yp = np.arange(len(y_lbls))
    ax.barh(yp + 0.19, c_vals, height=0.36, color=PALETTE[0], label="|Pearson 相关系数|")
    ax.barh(yp - 0.19, m_vals, height=0.36, color=PALETTE[1], label="归一化互信息 (MI)")
    ax.set_yticks(yp)
    ax.set_yticklabels(y_lbls)
    ax.set_xlabel("相关性得分")
    ax.set_title("基于 Pearson 相关系数与互信息的 Top 15 辅助特征选择（除目标滞后项外）")
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_ADV_DIR / "feature_selection_scores.png", bbox_inches="tight")
    plt.close(fig)

    # PCA features (95% variance on training set)
    pca = PCA(n_components=0.95, random_state=SEED)
    X_tr_pca = pca.fit_transform(X_tr_all)
    X_va_pca = pca.transform(X_va_all)
    X_te_pca = pca.transform(X_te_all)
    n_pca = X_tr_pca.shape[1]
    print(f"[Advanced] PCA(95%) reduced 52 features -> {n_pca} components")

    feat_sets = {
        "all52": (X_tr_all, X_va_all, X_te_all),
        "sel16": (X_tr_all[:, sel_idx], X_va_all[:, sel_idx], X_te_all[:, sel_idx]),
        "pca95": (X_tr_pca, X_va_pca, X_te_pca),
    }

    configs = [
        {
            "name": "Baseline RNN (全52维, h=32, L=1)",
            "short_name": "RNN-Base\n(52维)",
            "cell_type": "RNN", "feat_mode": "all52",
            "seq_len": 12, "hidden_size": 32, "num_layers": 1, "dropout": 0.0,
            "lr": 2e-3, "weight_decay": 0.0, "batch_size": 128, "epochs": 55, "use_scheduler": False,
        },
        {
            "name": f"特征选择 RNN (Top-{top_k}, h=32, L=1)",
            "short_name": f"RNN-FeatSel\n(Top-{top_k})",
            "cell_type": "RNN", "feat_mode": "sel16",
            "seq_len": 12, "hidden_size": 32, "num_layers": 1, "dropout": 0.0,
            "lr": 2e-3, "weight_decay": 0.0, "batch_size": 128, "epochs": 55, "use_scheduler": False,
        },
        {
            "name": f"PCA 降维 RNN (95%方差 d={n_pca}, h=32, L=1)",
            "short_name": f"RNN-PCA\n(d={n_pca})",
            "cell_type": "RNN", "feat_mode": "pca95",
            "seq_len": 12, "hidden_size": 32, "num_layers": 1, "dropout": 0.0,
            "lr": 2e-3, "weight_decay": 0.0, "batch_size": 128, "epochs": 55, "use_scheduler": False,
        },
        {
            "name": f"超参调优 RNN (Top-{top_k}, seq=20, h=64, L=2)",
            "short_name": "RNN-Tuned\n(h=64,L=2)",
            "cell_type": "RNN", "feat_mode": "sel16",
            "seq_len": 20, "hidden_size": 64, "num_layers": 2, "dropout": 0.15,
            "lr": 1.5e-3, "weight_decay": 1e-4, "batch_size": 128, "epochs": 70, "use_scheduler": True,
        },
        {
            "name": f"优化模型 GRU (Top-{top_k}, seq=20, h=64, L=2)",
            "short_name": "GRU-Opt\n(h=64,L=2)",
            "cell_type": "GRU", "feat_mode": "sel16",
            "seq_len": 20, "hidden_size": 64, "num_layers": 2, "dropout": 0.15,
            "lr": 1.5e-3, "weight_decay": 1e-4, "batch_size": 128, "epochs": 70, "use_scheduler": True,
        },
        {
            "name": f"优化模型 LSTM (Top-{top_k}, seq=20, h=64, L=2)",
            "short_name": "LSTM-Opt\n(h=64,L=2)",
            "cell_type": "LSTM", "feat_mode": "sel16",
            "seq_len": 20, "hidden_size": 64, "num_layers": 2, "dropout": 0.15,
            "lr": 1.5e-3, "weight_decay": 1e-4, "batch_size": 128, "epochs": 70, "use_scheduler": True,
        },
    ]

    results = []
    histories = {}
    preds_map = {}

    for cfg in configs:
        Xtr, Xva, Xte = feat_sets[cfg["feat_mode"]]
        metrics, hist_df, y_true_te, y_pred_te, te_sids, te_ts = train_and_eval(
            cfg, tr_df, va_df, te_df, Xtr, Xva, Xte, y_scaler, y_tr_raw, y_va_raw, y_te_raw, device
        )
        results.append(metrics)
        histories[cfg["name"]] = hist_df
        preds_map[cfg["name"]] = (y_true_te, y_pred_te, te_sids, te_ts)
        tag = cfg["cell_type"].lower() + "_" + cfg["feat_mode"] + f"_l{cfg['num_layers']}"
        hist_df.to_csv(RES_ADV_DIR / f"history_{tag}.csv", index=False)
        print(
            f"[Advanced] {cfg['name']:42s} | MAE={metrics['mae']:.3f} | "
            f"MSE={metrics['mse']:.3f} | RMSE={metrics['rmse']:.3f} | R2={metrics['r2']:.4f} | "
            f"best_ep={metrics['best_epoch']:2d} | {metrics['train_time_s']:.1f}s"
        )

    # Also compute Persistence Naive Baseline on seq_len=20 test set (strictly same test points!)
    naive_true, naive_pred = [], []
    for sid, grp in te_df.groupby("series_id", sort=False):
        vals = grp[TARGET_COL].values
        for t in range(20, len(vals)):
            naive_true.append(vals[t])
            naive_pred.append(vals[t - 1])
    naive_true = np.asarray(naive_true)
    naive_pred = np.asarray(naive_pred)
    naive_metrics = {
        "name": "Naive 持续法参考 (y_t = y_{t-1})",
        "mae": float(mean_absolute_error(naive_true, naive_pred)),
        "mse": float(mean_squared_error(naive_true, naive_pred)),
        "rmse": float(np.sqrt(mean_squared_error(naive_true, naive_pred))),
        "r2": float(r2_score(naive_true, naive_pred)),
    }
    print(f"[Advanced] {'Naive persistence baseline':42s} | MAE={naive_metrics['mae']:.3f} | MSE={naive_metrics['mse']:.3f} | RMSE={naive_metrics['rmse']:.3f} | R2={naive_metrics['r2']:.4f}")

    res_df = pd.DataFrame(results)
    res_df.to_csv(RES_ADV_DIR / "ablation_results.csv", index=False, encoding="utf-8-sig")

    base_name = configs[0]["name"]
    base_metrics = results[0]
    best_res = min(results, key=lambda r: r["rmse"])
    best_name = best_res["name"]
    print(f"[Advanced] >>> Best DL model: {best_name} | MAE={best_res['mae']:.3f}, MSE={best_res['mse']:.3f}, RMSE={best_res['rmse']:.3f}, R2={best_res['r2']:.4f}")

    # Save test predictions for best and baseline
    bt, bp, bs, bts = preds_map[best_name]
    pd.DataFrame({
        "series_id": bs, "time_step": bts,
        "y_true": bt, "y_pred_best": bp,
        "residual": bt - bp,
    }).to_csv(RES_ADV_DIR / "predictions_test_best.csv", index=False)

    # 1. Training & Validation Loss Curves (Baseline vs Feature-Selected/PCA vs Best)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    key_curves = [
        (base_name, "Baseline RNN (52维)", PALETTE[0], "-"),
        (configs[1]["name"], f"特征选择 RNN (Top-{top_k})", PALETTE[1], "--"),
        (configs[2]["name"], f"PCA 降维 RNN (d={n_pca})", PALETTE[4], "-."),
        (configs[3]["name"], "超参调优 RNN", PALETTE[2], ":"),
        (best_name, f"最优模型 ({best_res['cell_type']})", PALETTE[3], "-"),
    ]
    seen = set()
    for nm, lbl, col, ls in key_curves:
        if nm in seen:
            continue
        seen.add(nm)
        h = histories[nm]
        axes[0].plot(h["epoch"], h["train_mse_scaled"], color=col, ls=ls, lw=1.7, label=lbl)
        axes[1].plot(h["epoch"], h["val_mse_scaled"], color=col, ls=ls, lw=1.7, label=lbl)
    axes[0].set_xlabel("训练轮次 (Epoch)")
    axes[0].set_ylabel("训练集 MSE Loss (归一化空间)")
    axes[0].set_title("深度学习模型训练集 Loss 变化曲线")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=True, fontsize=8.5)

    axes[1].set_xlabel("训练轮次 (Epoch)")
    axes[1].set_ylabel("验证集 MSE Loss (归一化空间)")
    axes[1].set_title("深度学习模型验证集 Loss 变化曲线")
    axes[1].set_yscale("log")
    axes[1].legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_ADV_DIR / "training_loss_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Ablation comparison bar chart (MAE, RMSE, MSE)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    x = np.arange(len(res_df))
    labels_short = res_df["short_name"].tolist()
    for ax, col, title, color in [
        (axes[0], "mae", "MAE (kPa) ↓ 越低越好", PALETTE[0]),
        (axes[1], "rmse", "RMSE (kPa) ↓ 越低越好", PALETTE[3]),
        (axes[2], "mse", "MSE (kPa²) ↓ 越低越好", PALETTE[2]),
    ]:
        vals = res_df[col].values
        bars = ax.bar(x, vals, color=color, alpha=0.88, width=0.62)
        for b in bars:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, hv + hv * 0.02, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_short, fontsize=7.8)
        ax.set_title(title, fontsize=11.5)
        ax.set_ylim(0, max(vals) * 1.18)
    fig.suptitle("TE 反应器压力 (XMEAS 7) 预测：深度学习优化消融实验对比", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_ADV_DIR / "ablation_metrics_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Prediction vs Ground Truth curves (Baseline vs Best across 3 distinct test scenarios)
    b_t, b_p, b_s, b_ts_a = preds_map[base_name]
    o_t, o_p, o_s, o_ts_a = preds_map[best_name]
    show_sids = [
        ("d00_te_test", "正常工况 d00_te (后半段)"),
        ("d01_te_test", "故障1 d01_te (A/C进料比阶跃)"),
        ("d12_te_test", "故障12 d12_te (冷凝水温度波动)"),
        ("d13_te_test", "故障13 d13_te (反应动力学漂移)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.6))
    for ax, (sid, stitle) in zip(axes.ravel(), show_sids):
        mb = (b_s == sid)
        mo = (o_s == sid)
        ax.plot(o_ts_a[mo], o_t[mo], color="#1f2937", lw=1.7, label="真实值 (Ground Truth)")
        ax.plot(b_ts_a[mb], b_p[mb], color=PALETTE[0], lw=1.2, ls="--", alpha=0.85, label="Baseline RNN")
        ax.plot(o_ts_a[mo], o_p[mo], color=PALETTE[3], lw=1.3, alpha=0.92, label=f"最优模型 ({best_res['cell_type']})")
        local_rmse_b = np.sqrt(mean_squared_error(b_t[mb], b_p[mb]))
        local_rmse_o = np.sqrt(mean_squared_error(o_t[mo], o_p[mo]))
        ax.set_title(f"{stitle}\nBase RMSE={local_rmse_b:.2f} | Opt RMSE={local_rmse_o:.2f} kPa", fontsize=10.5)
        ax.set_xlabel("采样时间步 (每步 3 min)")
        ax.set_ylabel("XMEAS(7) (kPa)")
        ax.legend(loc="best", frameon=True, fontsize=8.0)
    fig.suptitle("TE 测试集不同工况下反应器压力 XMEAS(7) 预测曲线对比（优化前 vs 优化后）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_ADV_DIR / "prediction_vs_actual.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Residual analysis & Parity scatter plot (Best model)
    residuals = o_t - o_p
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    axes[0].scatter(o_t, o_p, s=8, alpha=0.45, color=PALETTE[0], edgecolors="none")
    mn, mx = min(o_t.min(), o_p.min()), max(o_t.max(), o_p.max())
    axes[0].plot([mn, mx], [mn, mx], color=PALETTE[3], ls="--", lw=1.6, label="理想对角线 y=x")
    axes[0].set_xlabel("真实值 XMEAS(7) (kPa)")
    axes[0].set_ylabel("预测值 XMEAS(7) (kPa)")
    axes[0].set_title(f"最优模型 ({best_res['cell_type']}) 预测-真实散点图 (R²={best_res['r2']:.4f})")
    axes[0].legend(frameon=True)

    axes[1].hist(residuals, bins=48, color=PALETTE[2], alpha=0.80, edgecolor="white", linewidth=0.4)
    axes[1].axvline(0, color=PALETTE[3], ls="--", lw=1.4)
    axes[1].axvline(residuals.mean(), color=PALETTE[0], ls="-", lw=1.4, label=f"均值={residuals.mean():.2f} kPa\n标准差={residuals.std():.2f} kPa")
    axes[1].set_xlabel("预测残差 e = y_true - y_pred (kPa)")
    axes[1].set_ylabel("样本频数")
    axes[1].set_title("最优模型预测误差残差分布")
    axes[1].legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_ADV_DIR / "residual_analysis.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "torch_version": torch.__version__,
        "device": str(device),
        "target_col": TARGET_COL,
        "selected_features_top16": selected_features,
        "pca_95_n_components": int(n_pca),
        "baseline_model": base_metrics,
        "best_model": best_res,
        "naive_persistence_baseline": naive_metrics,
        "mae_reduction_pct": float((base_metrics["mae"] - best_res["mae"]) / base_metrics["mae"] * 100.0),
        "mse_reduction_pct": float((base_metrics["mse"] - best_res["mse"]) / base_metrics["mse"] * 100.0),
        "rmse_reduction_pct": float((base_metrics["rmse"] - best_res["rmse"]) / base_metrics["rmse"] * 100.0),
        "ablation_results": results,
    }
    with open(RES_ADV_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Advanced] Done. RMSE improved by {summary['rmse_reduction_pct']:.2f}%, MAE by {summary['mae_reduction_pct']:.2f}%")


if __name__ == "__main__":
    main()
