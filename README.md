# TE 工业过程多类机器学习分类与深度学习预测实践

《机器学习实践》课程大作业完整实现，涵盖 **基础题（80分，经典机器学习多故障分类 + 无监督对比 + 优化消融）** 与 **附加题（20分，PyTorch RNN/GRU/LSTM 过程变量时间序列预测 + 优化消融）**。

数据集采用 Prof. Richard Braatz 课题组发布的标准闭环仿真 **Tennessee Eastman (TE) Process** 基准数据集（正常工况 `d00` + 21 种故障工况 `d01`–`d21`，共 52 维连续特征）。

---

## 核心实验结果

### 1. 基础题（80分）：22 类 TE 故障多分类（`10,580` 训练 / `17,760` 独立测试）

| 模型名称 | 范式 | 测试 Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 有监督 | 43.19% | 44.52% | 43.47% | 42.16% |
| KNN (k=7) | 有监督 | 37.47% | 46.06% | 37.57% | 39.85% |
| **Random Forest (Baseline)** | 有监督 | **63.19%** | **67.17%** | **63.57%** | **63.42%** |
| SVM (RBF) | 有监督 | 49.16% | 55.31% | 49.44% | 50.63% |
| K-Means (匈牙利对齐) | 无监督 | 24.26% | 32.39% | 24.34% | 25.90% |
| **Random Forest（Top-42 特征 + 调优参数）** | 优化后 | **63.68%** | **67.56%** | **64.07%** | **64.10%** |

- K-Means 无监督聚类外部/内部指标：`ARI = 0.1100`，`NMI = 0.3099`，`Silhouette = 0.0932`。
- 逐类诊断分析准确再现了 TE 工业过程经典难检故障（`F3`、`F9`、`F15` 与正常工况在稳态单时刻下高度重叠）。

### 2. 附加题（20分）：反应器压力 `XMEAS(7)` 时间序列预测（PyTorch）

| 模型 / 优化方案 | 输入维 | MAE (kPa) | MSE (kPa²) | RMSE (kPa) | R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline RNN (`h=32, L=1`) | 52 | 2.158 | 9.892 | 3.145 | 0.9972 |
| **特征选择 RNN (`Top-16, h=32, L=1`)** | 16 | **2.077** | **8.262** | **2.874** | **0.9977** |
| PCA 降维 RNN (`95% 方差, d=23`) | 23 | 9.585 | 179.118 | 13.384 | 0.9497 |
| 超参调优 RNN (`Top-16, seq=20, h=64, L=2`) | 16 | 2.088 | 8.817 | 2.969 | 0.9976 |
| 优化模型 GRU (`Top-16, seq=20, h=64, L=2`) | 16 | 2.668 | 16.253 | 4.032 | 0.9955 |
| 优化模型 LSTM (`Top-16, seq=20, h=64, L=2`) | 16 | 2.973 | 22.298 | 4.722 | 0.9938 |
| Naive 持续法参考 (`y_t = y_{t-1}`) | 1 | 3.952 | 32.462 | 5.698 | 0.9910 |

- 相比基线 RNN，最优模型 **特征选择 RNN (Top-16)** 将 **MAE 降低 3.75%**、**MSE 降低 16.48%**、**RMSE 降低 8.61%**；相比持续法基线 RMSE 降低 **49.6%**。

---

## 目录结构

```text
TE-ML-DL-Practice/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                  # Braatz TE 原始 44 个 .dat 文件与说明文档
│   └── processed/            # 预处理后的分类/预测训练、验证与测试 CSV 文件
├── src/
│   ├── utils.py              # 变量/故障字典、数据加载、绘图配置
│   ├── prepare_data.py       # 数据格式修正(d00 转置)、切分与 EDA 出图
│   ├── basic_classification.py     # 基础题：4+1 经典模型 + 训练曲线 + 优化消融
│   ├── advanced_rnn_prediction.py  # 附加题：PyTorch RNN/GRU/LSTM + 优化消融
│   └── generate_report.py    # 自动生成精美 Word 实验报告
├── figures/
│   ├── basic/                # 基础题 14 张 300 DPI 可视化图
│   └── advanced/             # 附加题 6 张 300 DPI 可视化图
├── results/
│   ├── basic/                # metrics.json、消融 CSV、分类报告、混淆矩阵
│   └── advanced/             # metrics.json、消融 CSV、训练历史、测试预测结果
└── report/
    └── 机器学习实践大作业实验报告.docx
```

## 快速复现

```bash
pip install -r requirements.txt
python src/prepare_data.py
python src/basic_classification.py
python src/advanced_rnn_prediction.py
python src/generate_report.py
```

## 数据来源与致谢

- Downs, J. J., & Vogel, E. F. (1993). *A plant-wide industrial process control problem*. Computers & Chemical Engineering, 17(3), 245–255.
- Braatz Research Group Tennessee Eastman Process dataset (`camaramm/tennessee-eastman-profBraatz`), University of Illinois at Urbana-Champaign.
