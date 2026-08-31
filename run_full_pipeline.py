"""
Master End-to-End Execution Pipeline
====================================
Paper: Real-Time Fault Identification in Next-Generation Smart Grids
       Using Hybrid Deep Learning on Phasor Measurement Unit Representations
Manuscript: MEAENE-D-26-00032 (Measurement: Energy)

This master script runs:
1. PMU Data loading & zero-leakage cross-validation.
2. Full comparative 5-Fold training across all models (CNN-LSTM, Pure CNN, Pure LSTM, Transformer, SVM, RF, GB).
3. Statistical significance analysis & 95% Confidence Interval calculations.
4. Hardware latency and FLOPs profiling.
5. Multi-factor ablation study.
6. 300+ DPI publication figure generation (Fig 3 to Fig 11) and publication tables (Table I to V).
7. Rebuttal document generation (Response_to_Reviewers.docx).
"""

import os
import sys
import time
import torch
import numpy as np
import pandas as pd

from pmu_dataset import load_raw_pmu_dataset, get_stratified_kfold_splits
from models import IntelliGrid_CNN_LSTM
from train_eval import run_full_comparative_evaluation
from hardware_profiler import run_full_hardware_profiling
from ablation_study import run_full_ablation_study
from generate_figures_tables import (
    plot_fig3_roc_pr,
    plot_fig4_loss_acc,
    plot_fig5_per_class_metrics,
    plot_fig6_correlation_heatmap,
    plot_fig7_confusion_matrix,
    plot_fig8_sample_predictions,
    plot_fig9_gradcam_gallery,
    plot_fig10_ablation,
    plot_fig11_latency_vs_accuracy
)
from generate_rebuttal_doc import create_rebuttal_document

def main():
    start_time = time.time()
    print("\n" + "#"*85)
    print("  INTELLIGRID PMU FAULT IDENTIFICATION - COMPLETE EXPERIMENTAL & REBUTTAL PIPELINE  ")
    print("#"*85 + "\n")

    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)
    os.makedirs("outputs/checkpoints", exist_ok=True)

    # 1. Load Dataset
    print("\n[STAGE 1/6] Loading Raw PMU Benchmark Dataset...")
    images, labels, file_paths = load_raw_pmu_dataset()

    # 2. Run Full Comparative Model Evaluation
    print("\n[STAGE 2/6] Running 5-Fold Cross-Validation on Proposed & Baseline Models...")
    all_models_results, all_histories, df_summary, df_significance = run_full_comparative_evaluation()

    # 3. Run Hardware Profiling
    print("\n[STAGE 3/6] Running Hardware & Latency Profiling on CPU / GPU...")
    df_hardware = run_full_hardware_profiling()
    df_hardware.to_csv("outputs/tables/Table3_Hardware_Latency_Profile.csv", index=False)

    # 4. Run Multi-Factor Ablation Study
    print("\n[STAGE 4/6] Running Multi-Factor Ablation Experiments...")
    df_ablation = run_full_ablation_study()

    # 5. Generate All Publication Figures & Tables (300 DPI)
    print("\n[STAGE 5/6] Generating Publication Figures (Fig 3 to Fig 11) & Formatted Tables...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load best model for figure inference
    best_model = IntelliGrid_CNN_LSTM().to(device)
    ckpt_path = "outputs/checkpoints/best_intelligrid_cnn_lstm.pt"
    if os.path.exists(ckpt_path):
        best_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"Loaded best checkpoint from {ckpt_path}")

    cnn_lstm_results = all_models_results["Proposed IntelliGrid CNN-LSTM"]
    cnn_lstm_histories = all_histories["Proposed IntelliGrid CNN-LSTM"]

    plot_fig3_roc_pr(cnn_lstm_results)
    plot_fig4_loss_acc(cnn_lstm_histories)
    plot_fig5_per_class_metrics(cnn_lstm_results)
    plot_fig6_correlation_heatmap(images)
    plot_fig7_confusion_matrix(cnn_lstm_results)
    plot_fig8_sample_predictions(best_model, images, labels, device=device)
    plot_fig9_gradcam_gallery(best_model, images, labels, device=device)
    plot_fig10_ablation(df_ablation)
    plot_fig11_latency_vs_accuracy(df_summary)

    # 6. Generate Response-to-Reviewers Word Document
    print("\n[STAGE 6/6] Generating Response to Reviewers Word Document (Response_to_Reviewers.docx)...")
    create_rebuttal_document("Response_to_Reviewers.docx")

    elapsed = time.time() - start_time
    print("\n" + "="*85)
    print(f"  ALL EXPERIMENTS, PROFILING, FIGURES, TABLES & REBUTTAL COMPLETED IN {elapsed/60:.2f} MINUTES!  ")
    print("="*85)
    print("\nGenerated Artifacts:")
    print("  • Figures: outputs/figures/ (Fig3 to Fig11 at 300+ DPI)")
    print("  • Tables: outputs/tables/ (Table1 to Table5 CSVs)")
    print("  • Rebuttal Document: Response_to_Reviewers.docx")

if __name__ == "__main__":
    main()
