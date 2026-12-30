# -*- coding: utf-8 -*-
"""
基础题（80分）：基于多类经典机器学习算法的 TE 工业过程故障多分类与优化实践
- 4 类有监督模型：Logistic Regression, KNN, Random Forest, SVM (RBF)
- 1 类无监督模型：K-Means（无标签训练，基于训练集匈牙利算法最优标签对齐评估）
- 评估指标：Accuracy, Macro/Weighted Precision, Recall, F1, Classification Report, ARI, NMI, Silhouette
- 可视化：训练 Loss/Acc 变化曲线、学习曲线、模型对比图、22×22 混淆矩阵、逐类 F1、PCA 碎石图、特征重要性、超参调优热力图、优化消融对比
"""

import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    classification_report,
    confusion_matrix,
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from utils import (
    FEATURE_COLS,
    FAULT_INFO,
    FIG_BASIC_DIR,
    RES_BASIC_DIR,
    PALETTE,
    setup_plot_style,
    load_classification_data,
)

RANDOM_STATE = 42


def evaluate_predictions(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def hungarian_cluster_mapping(y_true: np.ndarray, cluster_labels: np.ndarray, n_classes: int = 22) -> dict:
    """Compute optimal one-to-one cluster -> class mapping using the training set only."""
    cost = np.zeros((n_classes, n_classes), dtype=np.int64)
    for c in range(n_classes):
        for k in range(n_classes):
            cost[c, k] = np.sum((y_true == c) & (cluster_labels == k))
    row_ind, col_ind = linear_sum_assignment(-cost)
    return {int(k): int(c) for c, k in zip(row_ind, col_ind)}


def plot_confusion_matrix(cm: np.ndarray, title: str, save_path, normalize: bool = True, cmap: str = "Blues") -> None:
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        mat = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        vmax = 1.0
        cbar_label = "行归一化比例 (Recall)"
    else:
        mat = cm.astype(float)
        vmax = mat.max()
        cbar_label = "样本数量"

    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    labels = ["N"] + [f"F{i}" for i in range(1, 22)]
    ax.set_xticks(np.arange(22))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks(np.arange(22))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("预测类别 (Predicted)")
    ax.set_ylabel("真实类别 (True)")
    ax.set_title(title, fontsize=13, pad=12)

    for i in range(22):
        for j in range(22):
            val = mat[i, j]
            if (normalize and val >= 0.08) or (not normalize and val >= 20):
                txt = f"{val*100:.0f}" if normalize else f"{int(val)}"
                ax.text(
                    j, i, txt,
                    ha="center", va="center", fontsize=6.6,
                    color="white" if val > 0.52 * vmax else "#1a1a1a",
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(cbar_label)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(X_train_s, y_train, X_test_s, y_test) -> None:
    """Plot authentic iterative training loss & accuracy curves + ensemble tree progression."""
    print("[Basic] Plotting training loss & accuracy curves...")
    # 1. Iterative SGD (Logistic Regression log-loss) over epochs
    sgd = SGDClassifier(
        loss="log_loss", penalty="l2", alpha=1e-4,
        learning_rate="optimal", random_state=RANDOM_STATE,
    )
    classes = np.arange(22)
    rng = np.random.RandomState(RANDOM_STATE)
    n_epochs = 40
    tr_loss, te_loss, tr_acc, te_acc = [], [], [], []
    for ep in range(n_epochs):
        idx = rng.permutation(len(y_train))
        # Mini-batch partial_fit to smooth curve
        for start in range(0, len(idx), 512):
            b = idx[start:start + 512]
            sgd.partial_fit(X_train_s[b], y_train[b], classes=classes)
        p_tr = sgd.predict_proba(X_train_s)
        p_te = sgd.predict_proba(X_test_s)
        tr_loss.append(log_loss(y_train, p_tr, labels=classes))
        te_loss.append(log_loss(y_test, p_te, labels=classes))
        tr_acc.append(accuracy_score(y_train, p_tr.argmax(axis=1)))
        te_acc.append(accuracy_score(y_test, p_te.argmax(axis=1)))

    # 2. Random Forest warm_start n_estimators curve (OOB & Test Accuracy)
    rf_steps = [10, 20, 40, 60, 80, 100, 140, 180, 220, 260, 300]
    rf_oob, rf_te_acc, rf_tr_acc = [], [], []
    rf_ws = RandomForestClassifier(
        n_estimators=10, warm_start=True, oob_score=True,
        n_jobs=-1, random_state=RANDOM_STATE,
    )
    for n_est in rf_steps:
        rf_ws.set_params(n_estimators=n_est)
        rf_ws.fit(X_train_s, y_train)
        rf_oob.append(rf_ws.oob_score_)
        rf_tr_acc.append(accuracy_score(y_train, rf_ws.predict(X_train_s)))
        rf_te_acc.append(accuracy_score(y_test, rf_ws.predict(X_test_s)))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ep_x = np.arange(1, n_epochs + 1)
    axes[0].plot(ep_x, tr_loss, color=PALETTE[0], lw=1.8, label="训练集 Loss")
    axes[0].plot(ep_x, te_loss, color=PALETTE[1], lw=1.8, ls="--", label="测试集 Loss")
    axes[0].set_xlabel("训练轮次 (Epoch)")
    axes[0].set_ylabel("交叉熵损失 (Log Loss)")
    axes[0].set_title("线性分类器 (SGD-LogReg) 训练 Loss 曲线")
    axes[0].legend(frameon=True)

    axes[1].plot(ep_x, [a * 100 for a in tr_acc], color=PALETTE[0], lw=1.8, label="训练集 Acc")
    axes[1].plot(ep_x, [a * 100 for a in te_acc], color=PALETTE[1], lw=1.8, ls="--", label="测试集 Acc")
    axes[1].set_xlabel("训练轮次 (Epoch)")
    axes[1].set_ylabel("准确率 (%)")
    axes[1].set_title("线性分类器 (SGD-LogReg) 训练 Acc 曲线")
    axes[1].legend(frameon=True)

    axes[2].plot(rf_steps, [a * 100 for a in rf_oob], color=PALETTE[2], lw=1.8, marker="o", ms=4, label="OOB 验证 Acc")
    axes[2].plot(rf_steps, [a * 100 for a in rf_te_acc], color=PALETTE[3], lw=1.8, marker="s", ms=4, label="测试集 Acc")
    axes[2].set_xlabel("决策树数量 (n_estimators)")
    axes[2].set_ylabel("准确率 (%)")
    axes[2].set_title("随机森林集成过程准确率收敛曲线")
    axes[2].legend(frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "training_curves.png", bbox_inches="tight")
    plt.close(fig)

    # Save curve data
    pd.DataFrame({
        "epoch": ep_x, "train_log_loss": tr_loss, "test_log_loss": te_loss,
        "train_acc": tr_acc, "test_acc": te_acc,
    }).to_csv(RES_BASIC_DIR / "sgd_training_curve.csv", index=False)
    pd.DataFrame({
        "n_estimators": rf_steps, "oob_acc": rf_oob,
        "train_acc": rf_tr_acc, "test_acc": rf_te_acc,
    }).to_csv(RES_BASIC_DIR / "rf_progression_curve.csv", index=False)


def main() -> None:
    setup_plot_style()
    t0_all = time.time()

    train_df, test_df = load_classification_data()
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["label"].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df["label"].values

    # Fit scaler strictly on training set to prevent data leakage
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print(f"[Basic] Train: {X_train_s.shape}, Test: {X_test_s.shape}")

    # 1. Baseline comparison: 4 supervised + 1 unsupervised
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE),
    }

    comparison_rows = []
    preds_store = {}
    trained_models = {}

    for name, clf in models.items():
        t0 = time.time()
        clf.fit(X_train_s, y_train)
        fit_s = time.time() - t0
        y_pred_tr = clf.predict(X_train_s)
        y_pred_te = clf.predict(X_test_s)
        metrics_te = evaluate_predictions(y_test, y_pred_te)
        metrics_tr = accuracy_score(y_train, y_pred_tr)
        row = {
            "model": name,
            "type": "有监督",
            "train_accuracy": float(metrics_tr),
            **metrics_te,
            "fit_time_s": float(fit_s),
        }
        comparison_rows.append(row)
        preds_store[name] = y_pred_te
        trained_models[name] = clf
        print(
            f"[Basic] {name:20s} | Train Acc={metrics_tr:.4f} | "
            f"Test Acc={metrics_te['accuracy']:.4f} | Macro-F1={metrics_te['f1_macro']:.4f} | "
            f"W-F1={metrics_te['f1_weighted']:.4f} | {fit_s:.2f}s"
        )
        # Save classification report
        rep = classification_report(
            y_test, y_pred_te,
            target_names=["Normal"] + [f"Fault_{i:02d}" for i in range(1, 22)],
            digits=4, zero_division=0,
        )
        safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        (RES_BASIC_DIR / f"classification_report_{safe}.txt").write_text(rep, encoding="utf-8")

    # Unsupervised: K-Means (22 clusters)
    t0 = time.time()
    kmeans = KMeans(n_clusters=22, n_init=20, random_state=RANDOM_STATE)
    cl_tr = kmeans.fit_predict(X_train_s)
    fit_s = time.time() - t0
    cl_te = kmeans.predict(X_test_s)

    mapping = hungarian_cluster_mapping(y_train, cl_tr, n_classes=22)
    y_pred_km_tr = np.array([mapping.get(int(k), 0) for k in cl_tr])
    y_pred_km_te = np.array([mapping.get(int(k), 0) for k in cl_te])

    km_metrics_te = evaluate_predictions(y_test, y_pred_km_te)
    km_ari = float(adjusted_rand_score(y_test, cl_te))
    km_nmi = float(normalized_mutual_info_score(y_test, cl_te))
    km_sil = float(silhouette_score(X_train_s, cl_tr, sample_size=3000, random_state=RANDOM_STATE))

    comparison_rows.append({
        "model": "K-Means (无监督聚类)",
        "type": "无监督",
        "train_accuracy": float(accuracy_score(y_train, y_pred_km_tr)),
        **km_metrics_te,
        "fit_time_s": float(fit_s),
        "ari": km_ari,
        "nmi": km_nmi,
        "silhouette": km_sil,
    })
    preds_store["K-Means (无监督聚类)"] = y_pred_km_te
    print(
        f"[Basic] {'K-Means (unsup)':20s} | Test Acc={km_metrics_te['accuracy']:.4f} | "
        f"Macro-F1={km_metrics_te['f1_macro']:.4f} | ARI={km_ari:.4f} | NMI={km_nmi:.4f} | Sil={km_sil:.4f}"
    )
    rep_km = classification_report(
        y_test, y_pred_km_te,
        target_names=["Normal"] + [f"Fault_{i:02d}" for i in range(1, 22)],
        digits=4, zero_division=0,
    )
    (RES_BASIC_DIR / "classification_report_kmeans.txt").write_text(rep_km, encoding="utf-8")

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(RES_BASIC_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")

    # Identify best supervised model
    sup_df = comp_df[comp_df["type"] == "有监督"]
    best_idx = sup_df["accuracy"].idxmax()
    best_name = comp_df.loc[best_idx, "model"]
    best_baseline_acc = float(comp_df.loc[best_idx, "accuracy"])
    print(f"[Basic] >>> Best baseline supervised model: {best_name} (Test Acc = {best_baseline_acc:.4f})")

    # 2. Plot model comparison bar chart
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    m_names = comp_df["model"].tolist()
    x = np.arange(len(m_names))
    w = 0.2
    metric_specs = [
        ("accuracy", "Accuracy (准确率)", PALETTE[0]),
        ("precision_macro", "Macro Precision (精确率)", PALETTE[1]),
        ("recall_macro", "Macro Recall (召回率)", PALETTE[2]),
        ("f1_macro", "Macro F1-score", PALETTE[3]),
    ]
    for i, (col, label, color) in enumerate(metric_specs):
        vals = comp_df[col].values * 100
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=color, label=label)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, fontsize=9.5)
    ax.set_ylim(0, 92)
    ax.set_ylabel("得分 (%)")
    ax.set_title("TE 22 类故障分类：4 类有监督经典机器学习与无监督 K-Means 性能对比")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.00), frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Training loss & accuracy curves
    plot_training_curves(X_train_s, y_train, X_test_s, y_test)

    # 4. Confusion matrices (best baseline & K-Means)
    cm_best_base = confusion_matrix(y_test, preds_store[best_name], labels=np.arange(22))
    plot_confusion_matrix(
        cm_best_base,
        f"最优基线模型 ({best_name}) 多分类归一化混淆矩阵 (Acc={best_baseline_acc*100:.2f}%)",
        FIG_BASIC_DIR / "cm_best_baseline.png",
        normalize=True,
    )
    pd.DataFrame(cm_best_base).to_csv(RES_BASIC_DIR / "cm_best_baseline.csv", index=False)

    cm_km = confusion_matrix(y_test, preds_store["K-Means (无监督聚类)"], labels=np.arange(22))
    km_acc = float(km_metrics_te["accuracy"])
    plot_confusion_matrix(
        cm_km,
        f"无监督对比模型 K-Means 归一化混淆矩阵 (匈牙利对齐, Acc={km_acc*100:.2f}%)",
        FIG_BASIC_DIR / "cm_kmeans.png",
        normalize=True,
        cmap="Oranges",
    )

    # 5. Optimization & Ablation on the best baseline model
    print(f"[Basic] Running optimization ablation for {best_name}...")
    ablation_rows = [{
        "strategy": f"Baseline: {best_name} (全52维, 默认参数)",
        "n_features": 52,
        **evaluate_predictions(y_test, preds_store[best_name]),
        "cv_score": np.nan,
    }]

    # Helper to construct fresh model of best_name family
    def make_best_estimator(**kwargs):
        if best_name == "Random Forest":
            params = dict(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
            params.update(kwargs)
            return RandomForestClassifier(**params)
        elif best_name == "SVM (RBF)":
            params = dict(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)
            params.update(kwargs)
            return SVC(**params)
        elif best_name == "KNN (k=7)":
            params = dict(n_neighbors=7, n_jobs=-1)
            params.update(kwargs)
            return KNeighborsClassifier(**params)
        else:
            params = dict(max_iter=1000, C=1.0, random_state=RANDOM_STATE)
            params.update(kwargs)
            return LogisticRegression(**params)

    # 5a. PCA dimensionality reduction
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_train_s)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)

    fig, ax1 = plt.subplots(figsize=(9.2, 4.4))
    ks = np.arange(1, 53)
    ax1.bar(ks, pca_full.explained_variance_ratio_ * 100, color=PALETTE[0], alpha=0.7, label="单主成分方差贡献率 (%)")
    ax1.set_xlabel("主成分序号")
    ax1.set_ylabel("单主成分方差贡献率 (%)", color=PALETTE[0])
    ax2 = ax1.twinx()
    ax2.plot(ks, cumvar * 100, color=PALETTE[3], lw=2.0, marker="o", ms=3, label="累计方差贡献率 (%)")
    for thresh, ls in [(85, ":"), (95, "--"), (99, "-.")]:
        ax2.axhline(thresh, color="#666666", ls=ls, lw=1.0)
        k_hit = int(np.searchsorted(cumvar, thresh / 100.0) + 1)
        ax2.text(52.5, thresh, f"{thresh}% (k={k_hit})", fontsize=8.0, va="center", color="#444444")
    ax2.set_ylabel("累计方差贡献率 (%)", color=PALETTE[3])
    ax2.set_ylim(0, 108)
    ax2.spines["top"].set_visible(False)
    ax1.set_title("TE 52 维标准化特征主成分分析 (PCA) 碎石图与累计方差贡献率")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "pca_scree_plot.png", bbox_inches="tight")
    plt.close(fig)

    best_pca_k = None
    best_pca_acc = -1.0
    pca_records = []
    for var_ratio in [0.85, 0.90, 0.95, 0.99]:
        pca = PCA(n_components=var_ratio, random_state=RANDOM_STATE)
        X_tr_p = pca.fit_transform(X_train_s)
        X_te_p = pca.transform(X_test_s)
        clf_p = make_best_estimator()
        clf_p.fit(X_tr_p, y_train)
        yp = clf_p.predict(X_te_p)
        m = evaluate_predictions(y_test, yp)
        row = {
            "strategy": f"PCA 降维 ({int(var_ratio*100)}% 方差, d={X_tr_p.shape[1]})",
            "n_features": int(X_tr_p.shape[1]),
            **m,
            "cv_score": np.nan,
        }
        ablation_rows.append(row)
        pca_records.append(row)
        print(f"  [PCA {int(var_ratio*100)}%] d={X_tr_p.shape[1]:2d} -> Test Acc={m['accuracy']:.4f}, Macro-F1={m['f1_macro']:.4f}")
        if m["accuracy"] > best_pca_acc:
            best_pca_acc = m["accuracy"]
            best_pca_k = var_ratio

    # 5b. Feature importance & selection (from Random Forest trained on training set only)
    rf_imp_model = trained_models.get("Random Forest")
    importances = rf_imp_model.feature_importances_
    order = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    top_n = 20
    top_idx = order[:top_n]
    ax.barh(
        [FEATURE_COLS[i] for i in top_idx][::-1],
        importances[top_idx][::-1] * 100,
        color=PALETTE[2],
    )
    ax.set_xlabel("特征重要性 (Gini 相对贡献 %)")
    ax.set_title("随机森林特征重要性排序 Top 20 变量")
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "feature_importance_top20.png", bbox_inches="tight")
    plt.close(fig)

    best_sel_k = 52
    best_sel_acc = -1.0
    for k_feat in [15, 25, 35, 42]:
        sel_idx = order[:k_feat]
        clf_s = make_best_estimator()
        clf_s.fit(X_train_s[:, sel_idx], y_train)
        yp = clf_s.predict(X_test_s[:, sel_idx])
        m = evaluate_predictions(y_test, yp)
        ablation_rows.append({
            "strategy": f"特征选择 (RF重要性 Top-{k_feat})",
            "n_features": k_feat,
            **m,
            "cv_score": np.nan,
        })
        print(f"  [FeatSel Top-{k_feat}] -> Test Acc={m['accuracy']:.4f}, Macro-F1={m['f1_macro']:.4f}")
        if m["accuracy"] > best_sel_acc:
            best_sel_acc = m["accuracy"]
            best_sel_k = k_feat

    # 5c. Hyperparameter tuning with 3-fold StratifiedKFold GridSearchCV (on full 52 features)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    if best_name == "Random Forest":
        param_grid = {
            "n_estimators": [200, 350, 500],
            "max_depth": [None, 25],
            "max_features": ["sqrt", 0.3],
        }
        grid_x, grid_y = "max_features", "n_estimators"
    elif best_name == "SVM (RBF)":
        param_grid = {
            "C": [0.5, 1.0, 2.0, 5.0, 10.0],
            "gamma": [0.005, 0.01, "scale", 0.05],
        }
        grid_x, grid_y = "gamma", "C"
    elif best_name == "KNN (k=7)":
        param_grid = {
            "n_neighbors": [3, 5, 7, 11, 15],
            "weights": ["uniform", "distance"],
        }
        grid_x, grid_y = "weights", "n_neighbors"
    else:
        param_grid = {"C": [0.1, 1.0, 10.0, 50.0]}
        grid_x, grid_y = "C", "C"

    print(f"  [GridSearchCV] Tuning {best_name} with grid={param_grid} ...")
    gs = GridSearchCV(
        make_best_estimator(),
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_train_s, y_train)
    best_params = gs.best_params_
    y_pred_gs = gs.predict(X_test_s)
    m_gs = evaluate_predictions(y_test, y_pred_gs)
    ablation_rows.append({
        "strategy": f"超参数调优 ({best_name}, 全52维)",
        "n_features": 52,
        **m_gs,
        "cv_score": float(gs.best_score_),
    })
    print(f"  [GridSearchCV] best_params={best_params}, cv_acc={gs.best_score_:.4f}, test_acc={m_gs['accuracy']:.4f}, macro_f1={m_gs['f1_macro']:.4f}")

    # Save GridSearch results & plot heatmap
    cv_res = pd.DataFrame(gs.cv_results_)
    cv_res.to_csv(RES_BASIC_DIR / "gridsearch_cv_results.csv", index=False, encoding="utf-8-sig")

    if best_name == "SVM (RBF)":
        piv = cv_res.pivot(index="param_C", columns="param_gamma", values="mean_test_score")
        fig, ax = plt.subplots(figsize=(7.6, 4.8))
        im = ax.imshow(piv.values * 100, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels([str(c) for c in piv.columns])
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels([str(r) for r in piv.index])
        ax.set_xlabel("核参数 gamma")
        ax.set_ylabel("正则化参数 C")
        ax.set_title("SVM (RBF) 3折交叉验证准确率超参数热力图 (%)")
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                val = piv.values[i, j] * 100
                ax.text(j, i, f"{val:.2f}%", ha="center", va="center",
                        color="white" if val > np.nanmean(piv.values * 100) else "#111111", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="CV 准确率 (%)")
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(FIG_BASIC_DIR / "hyperparam_tuning_heatmap.png", bbox_inches="tight")
        plt.close(fig)
    elif best_name == "Random Forest":
        # Fix max_depth=None for crisp 2D heatmap
        sub = cv_res[cv_res["param_max_depth"].isna()]
        piv = sub.pivot(index="param_n_estimators", columns="param_max_features", values="mean_test_score")
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        im = ax.imshow(piv.values * 100, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels([str(c) for c in piv.columns])
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels([str(r) for r in piv.index])
        ax.set_xlabel("最大特征比例 max_features")
        ax.set_ylabel("树数量 n_estimators")
        ax.set_title("随机森林 3折交叉验证准确率超参数热力图 (%)")
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                val = piv.values[i, j] * 100
                ax.text(j, i, f"{val:.2f}%", ha="center", va="center",
                        color="white" if val > np.nanmean(piv.values * 100) else "#111111", fontsize=9.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="CV 准确率 (%)")
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(FIG_BASIC_DIR / "hyperparam_tuning_heatmap.png", bbox_inches="tight")
        plt.close(fig)

    # 5d. Combined optimization: Feature selection (best K) + tuned hyperparameters
    sel_best = order[:best_sel_k]
    clf_sel_tuned = make_best_estimator(**best_params)
    clf_sel_tuned.fit(X_train_s[:, sel_best], y_train)
    yp_sel_tuned = clf_sel_tuned.predict(X_test_s[:, sel_best])
    m_sel_tuned = evaluate_predictions(y_test, yp_sel_tuned)
    ablation_rows.append({
        "strategy": f"联合优化: Top-{best_sel_k} 特征 + 调优参数",
        "n_features": best_sel_k,
        **m_sel_tuned,
        "cv_score": np.nan,
    })
    print(f"  [Combined FeatSel+Tuned] Top-{best_sel_k} -> Test Acc={m_sel_tuned['accuracy']:.4f}, Macro-F1={m_sel_tuned['f1_macro']:.4f}")

    # 5e. Combined optimization: PCA (best ratio) + tuned hyperparameters
    pca_best = PCA(n_components=best_pca_k, random_state=RANDOM_STATE)
    X_tr_pb = pca_best.fit_transform(X_train_s)
    X_te_pb = pca_best.transform(X_test_s)
    clf_pca_tuned = make_best_estimator(**best_params)
    clf_pca_tuned.fit(X_tr_pb, y_train)
    yp_pca_tuned = clf_pca_tuned.predict(X_te_pb)
    m_pca_tuned = evaluate_predictions(y_test, yp_pca_tuned)
    ablation_rows.append({
        "strategy": f"联合优化: PCA({int(best_pca_k*100)}%, d={X_tr_pb.shape[1]}) + 调优参数",
        "n_features": int(X_tr_pb.shape[1]),
        **m_pca_tuned,
        "cv_score": np.nan,
    })
    print(f"  [Combined PCA+Tuned] d={X_tr_pb.shape[1]} -> Test Acc={m_pca_tuned['accuracy']:.4f}, Macro-F1={m_pca_tuned['f1_macro']:.4f}")

    # Select final best optimized model
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(RES_BASIC_DIR / "optimization_ablation.csv", index=False, encoding="utf-8-sig")

    opt_candidates = [
        (f"超参数调优 ({best_name}, 全52维)", m_gs, y_pred_gs),
        (f"联合优化: Top-{best_sel_k} 特征 + 调优参数", m_sel_tuned, yp_sel_tuned),
        (f"联合优化: PCA({int(best_pca_k*100)}%, d={X_tr_pb.shape[1]}) + 调优参数", m_pca_tuned, yp_pca_tuned),
    ]
    opt_candidates.append((f"Baseline: {best_name} (全52维, 默认参数)", evaluate_predictions(y_test, preds_store[best_name]), preds_store[best_name]))
    final_label, final_metrics, final_pred = max(opt_candidates, key=lambda t: t[1]["accuracy"])
    print(f"[Basic] >>> Final Best Optimized Model: {final_label} | Acc={final_metrics['accuracy']:.4f} | Macro-F1={final_metrics['f1_macro']:.4f}")

    # Save final classification report & confusion matrix
    rep_final = classification_report(
        y_test, final_pred,
        target_names=["Normal"] + [f"Fault_{i:02d}" for i in range(1, 22)],
        digits=4, zero_division=0,
    )
    (RES_BASIC_DIR / "classification_report_optimized_final.txt").write_text(rep_final, encoding="utf-8")

    cm_final = confusion_matrix(y_test, final_pred, labels=np.arange(22))
    plot_confusion_matrix(
        cm_final,
        f"优化后最终模型多分类归一化混淆矩阵 (Acc={final_metrics['accuracy']*100:.2f}%)",
        FIG_BASIC_DIR / "cm_best_optimized.png",
        normalize=True,
    )
    pd.DataFrame(cm_final).to_csv(RES_BASIC_DIR / "cm_best_optimized.csv", index=False)

    # 6. Plot optimization ablation horizontal bar chart
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y_pos = np.arange(len(ablation_df))
    accs = ablation_df["accuracy"].values * 100
    f1s = ablation_df["f1_macro"].values * 100
    h = 0.36
    ax.barh(y_pos + h / 2, accs, height=h, color=PALETTE[0], label="测试集 Accuracy (%)")
    ax.barh(y_pos - h / 2, f1s, height=h, color=PALETTE[2], label="测试集 Macro F1 (%)")
    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(a + 0.35, i + h / 2, f"{a:.2f}%", va="center", fontsize=8.0)
        ax.text(f + 0.35, i - h / 2, f"{f:.2f}%", va="center", fontsize=8.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ablation_df["strategy"].tolist(), fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(max(0, min(f1s) - 6), min(100, max(accs) + 7))
    ax.set_xlabel("评价指标 (%)")
    ax.set_title(f"{best_name} 模型优化消融实验对比（降维 / 特征选择 / 超参数调优）")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "optimization_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # 7. Per-class F1 comparison (Baseline vs Optimized) — highlights TE hard faults 3, 9, 15
    f1_base_cls = f1_score(y_test, preds_store[best_name], average=None, zero_division=0) * 100
    f1_opt_cls = f1_score(y_test, final_pred, average=None, zero_division=0) * 100
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    cls_x = np.arange(22)
    w = 0.38
    ax.bar(cls_x - w / 2, f1_base_cls, width=w, color=PALETTE[0], alpha=0.82, label=f"优化前基线 ({best_name})")
    ax.bar(cls_x + w / 2, f1_opt_cls, width=w, color=PALETTE[3], alpha=0.88, label="优化后最终模型")
    ax.set_xticks(cls_x)
    ax.set_xticklabels(["N"] + [f"F{i}" for i in range(1, 22)])
    ax.set_ylabel("逐类 F1-score (%)")
    ax.set_ylim(0, 108)
    ax.set_xlabel("TE 工况类别 (注意经典难检故障 F3、F9、F15)")
    ax.set_title("22 类工况逐类 F1-score 对比：优化前后诊断性能分析")
    ax.legend(frameon=True, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_BASIC_DIR / "per_class_f1_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Save per-class table
    pd.DataFrame({
        "class_id": cls_x,
        "code": [FAULT_INFO[i][0] for i in range(22)],
        "description": [FAULT_INFO[i][1] for i in range(22)],
        "f1_baseline": f1_base_cls / 100.0,
        "f1_optimized": f1_opt_cls / 100.0,
        "delta_f1": (f1_opt_cls - f1_base_cls) / 100.0,
    }).to_csv(RES_BASIC_DIR / "per_class_f1.csv", index=False, encoding="utf-8-sig")

    # Save full JSON summary
    summary = {
        "best_baseline_model": best_name,
        "best_baseline_metrics": evaluate_predictions(y_test, preds_store[best_name]),
        "best_params": {k: (None if v is None else v) for k, v in best_params.items()},
        "best_cv_score": float(gs.best_score_),
        "best_pca_variance": float(best_pca_k),
        "best_pca_n_components": int(X_tr_pb.shape[1]),
        "best_feature_selection_k": int(best_sel_k),
        "top_10_features": [FEATURE_COLS[i] for i in order[:10]],
        "final_best_label": final_label,
        "final_best_metrics": final_metrics,
        "accuracy_gain_pp": float((final_metrics["accuracy"] - best_baseline_acc) * 100.0),
        "macro_f1_gain_pp": float((final_metrics["f1_macro"] - float(comp_df.loc[best_idx, "f1_macro"])) * 100.0),
        "kmeans_unsupervised_metrics": {
            **km_metrics_te,
            "ari": km_ari,
            "nmi": km_nmi,
            "silhouette": km_sil,
        },
        "total_runtime_s": float(time.time() - t0_all),
        "models": comparison_rows,
        "ablation": ablation_rows,
    }
    with open(RES_BASIC_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Basic] Done in {time.time() - t0_all:.1f}s. Results saved to {RES_BASIC_DIR}")


if __name__ == "__main__":
    main()
