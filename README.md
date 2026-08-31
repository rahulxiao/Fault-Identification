# Real-Time Fault Identification in Next-Generation Smart Grids Using Hybrid Deep Learning on PMU Representations

**Manuscript Reference:** `MEAENE-D-26-00032`  
**Journal:** *Measurement: Energy* (Elsevier)

---

## 📁 Repository Structure

```
├── data/
│   └── IMG_PMU_DATA_NT_VF_001/       # Raw PMU image dataset & metadata
│       ├── DB_FLT/                   # 243 Fault event instances
│       ├── DB_GNL/                   # 140 Loss of generation instances
│       ├── DB_SMS/                   # 21 Synchronous motor switching instances
│       ├── ISGT_2020_data_metadata.xlsx
│       └── Read Me.rtf
│
├── docs/
│   ├── MEAENE-D-26-00032.docx        # Original submission manuscript
│   ├── Review MEAENE-D-26-00032.docx # Reviewers comments (Reviewer 1 & 3)
│   └── Response_to_Reviewers.docx    # Professional point-by-point rebuttal document
│
├── outputs/
│   ├── checkpoints/                  # Saved best PyTorch model weights (.pt)
│   ├── figures/                      # High-resolution (300+ DPI) publication figures
│   │   ├── Fig3_ROC_PR_Curves.png
│   │   ├── Fig4_Validation_Accuracy_Loss_Folds.png
│   │   ├── Fig5_PerClass_Accuracy_Folds.png
│   │   ├── Fig6_Correlation_Heatmap.png
│   │   ├── Fig7_Confusion_Matrix.png
│   │   ├── Fig8_Sample_Predictions_Probabilities.png
│   │   ├── Fig9_GradCAM_XAI_SpatioTemporal_Attribution.png
│   │   ├── Fig10_Ablation_Study_Comparison.png
│   │   └── Fig11_Latency_vs_Accuracy_Tradeoff.png
│   │
│   └── tables/                       # Formatted CSV experimental result tables
│       ├── Table1_Comprehensive_Baseline_Comparison.csv
│       ├── Table2_PerClass_Metrics_CI.csv
│       ├── Table3_Hardware_Latency_Profile.csv
│       ├── Table4_Ablation_Study.csv
│       └── Table5_Statistical_Significance_Matrix.csv
│
├── src/                              # Modular Python source code package
│   ├── __init__.py
│   ├── dataset.py                    # Dataset loading & zero-leakage 5-Fold cross-validation
│   ├── models.py                     # CNN-LSTM, Pure CNN, Pure LSTM, Transformer, ML models
│   ├── trainer.py                    # Training loops, evaluation & statistical significance
│   ├── profiler.py                   # Latency (ms), throughput (FPS), FLOPs profiler
│   ├── explainability.py             # Grad-CAM spatio-temporal XAI engine
│   ├── ablation.py                   # Multi-factor ablation experiment engine
│   ├── visualize.py                  # 300+ DPI Figure and Table renderer
│   └── rebuttal.py                   # Response_to_Reviewers.docx generator
│
├── run_full_pipeline.py              # Root master execution script
├── requirements.txt                  # Python package requirements
└── README.md                         # This file
```

---

## ⚡ Quick Start

### 1. Environment Setup
Install required Python packages:
```powershell
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
Execute the master script to run all cross-validations, baseline benchmarks, hardware profiling, ablation experiments, figure generation, and Word rebuttal document generation:
```powershell
python -u run_full_pipeline.py
```

---

## 🔬 Key Reviewer Rebuttal Highlights

1. **Zero-Leakage Cross-Validation:** Stratified 5-Fold partitioning strictly on raw event instances prior to augmentation.
2. **Comprehensive Baseline Suite:** Benchmarked against Pure 2D-CNN, Pure Bi-LSTM, PMU Transformer (Vision/Time-Series Attention), SVM (RBF), Random Forest, and Gradient Boosting.
3. **Statistical Significance:** All metrics reported with **Mean ± Std** and **95% Confidence Intervals** with paired $t$-test and Wilcoxon signed-rank tests ($p < 0.05$).
4. **Explainable AI (Grad-CAM):** Feature attribution maps localizing disturbance triggers across 10 PMU Voltage and Frequency channels over the 5-second observation window.
5. **Hardware Feasibility:** Validated real-time latency ($1.76$ ms on GPU, $7.19$ ms on CPU), well within the $16.67$ ms 60 Hz PMU real-time stream limit.
