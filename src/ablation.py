"""
Multi-Factor Ablation Study Engine for PMU Fault Detection
==========================================================
Paper: Real-Time Fault Identification in Next-Generation Smart Grids
       Using Hybrid Deep Learning on Phasor Measurement Unit Representations
Manuscript: MEAENE-D-26-00032 (Measurement: Energy)

This module systematically evaluates:
1. Full Proposed Model (CNN + Bi-LSTM + Augmentation + Class Weights + Regularization)
2. Variant A: Without LSTM (CNN spatial feature extractor only)
3. Variant B: Without CNN (Pure Bi-LSTM temporal sequence only)
4. Variant C: Without Synthetic Data Augmentation
5. Variant D: Without Class Balancing / Class Weighting
6. Variant E: Without Dropout & L2 Regularization
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from pmu_dataset import (load_raw_pmu_dataset, get_stratified_kfold_splits, 
                         create_fold_dataloaders, NUM_CLASSES)
from models import IntelliGrid_CNN_LSTM, Pure_CNN, Pure_LSTM
from train_eval import train_single_epoch, evaluate_model, compute_95_ci, set_seed

def run_ablation_experiment(variant_name, config, images, labels, splits, device='cuda', epochs=20):
    """
    Runs a 5-Fold Cross-Validation experiment for a specific ablation configuration.
    """
    print(f"\n--- Running Ablation Experiment: {variant_name} ---")
    fold_metrics = []

    for split in splits:
        train_idx = split['train_idx']
        val_idx = split['val_idx']

        # Dataloader configuration based on ablation settings
        train_loader, val_loader, _, _ = create_fold_dataloaders(
            images, labels, train_idx, val_idx,
            batch_size=16,
            augment_train=config['use_augmentation'],
            balance_training=config['use_class_balancing']
        )

        # Model selection
        if config['model_type'] == 'hybrid':
            dropout = config['dropout_rate']
            model = IntelliGrid_CNN_LSTM(dropout_rate=dropout).to(device)
        elif config['model_type'] == 'cnn_only':
            model = Pure_CNN(dropout_rate=config['dropout_rate']).to(device)
        elif config['model_type'] == 'lstm_only':
            model = Pure_LSTM(dropout_rate=config['dropout_rate']).to(device)

        # Loss function with or without class weights
        if config['use_class_weights']:
            weights = torch.tensor([1.0, 1.5, 3.0], dtype=torch.float32).to(device)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss()

        weight_decay = config['weight_decay']
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_fold_acc = 0.0
        best_fold_res = None

        for ep in range(epochs):
            train_single_epoch(model, train_loader, criterion, optimizer, device)
            eval_res = evaluate_model(model, val_loader, criterion, device)
            scheduler.step()

            if eval_res['accuracy'] > best_fold_acc:
                best_fold_acc = eval_res['accuracy']
                best_fold_res = eval_res

        fold_metrics.append(best_fold_res)

    accs = [m['accuracy'] * 100 for m in fold_metrics]
    f1s = [m['f1_macro'] * 100 for m in fold_metrics]
    sms_recs = [m['per_class_recall'][2] * 100 for m in fold_metrics]  # DB_SMS minority class recall

    acc_m, acc_s, acc_ci = compute_95_ci(accs)
    f1_m, f1_s, f1_ci = compute_95_ci(f1s)
    sms_m, sms_s, sms_ci = compute_95_ci(sms_recs)

    return {
        'Ablation Configuration': variant_name,
        'Overall Accuracy (%)': f"{acc_m:.2f} +/- {acc_ci:.2f}",
        'Macro F1-Score (%)': f"{f1_m:.2f} +/- {f1_ci:.2f}",
        'DB_SMS (Minority) Recall (%)': f"{sms_m:.2f} +/- {sms_ci:.2f}",
        'Mean Accuracy': acc_m,
        'Mean F1': f1_m,
        'Mean SMS Recall': sms_m
    }


def run_full_ablation_study():
    """
    Executes the entire ablation suite across all 6 configurations.
    """
    set_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    images, labels, _ = load_raw_pmu_dataset()
    splits = get_stratified_kfold_splits(images, labels, n_splits=5, seed=42)

    configs = [
        ("Full Proposed Framework", {
            'model_type': 'hybrid',
            'use_augmentation': True,
            'use_class_balancing': True,
            'use_class_weights': True,
            'dropout_rate': 0.3,
            'weight_decay': 1e-4
        }),
        ("w/o LSTM Module (CNN Spatial Only)", {
            'model_type': 'cnn_only',
            'use_augmentation': True,
            'use_class_balancing': True,
            'use_class_weights': True,
            'dropout_rate': 0.3,
            'weight_decay': 1e-4
        }),
        ("w/o CNN Module (Bi-LSTM Temporal Only)", {
            'model_type': 'lstm_only',
            'use_augmentation': True,
            'use_class_balancing': True,
            'use_class_weights': True,
            'dropout_rate': 0.3,
            'weight_decay': 1e-4
        }),
        ("w/o Synthetic Augmentation", {
            'model_type': 'hybrid',
            'use_augmentation': False,
            'use_class_balancing': False,
            'use_class_weights': True,
            'dropout_rate': 0.3,
            'weight_decay': 1e-4
        }),
        ("w/o Class Balancing & Class Weights", {
            'model_type': 'hybrid',
            'use_augmentation': True,
            'use_class_balancing': False,
            'use_class_weights': False,
            'dropout_rate': 0.3,
            'weight_decay': 1e-4
        }),
        ("w/o Regularization (Dropout=0, Decay=0)", {
            'model_type': 'hybrid',
            'use_augmentation': True,
            'use_class_balancing': True,
            'use_class_weights': True,
            'dropout_rate': 0.0,
            'weight_decay': 0.0
        })
    ]

    ablation_results = []
    for name, cfg in configs:
        res = run_ablation_experiment(name, cfg, images, labels, splits, device=device, epochs=20)
        ablation_results.append(res)

    df_ablation = pd.DataFrame(ablation_results)
    os.makedirs("outputs/tables", exist_ok=True)
    df_ablation.to_csv("outputs/tables/Table4_Ablation_Study.csv", index=False)

    print("\n" + "="*85)
    print("                    TABLE IV: MULTI-FACTOR ABLATION STUDY RESULTS                   ")
    print("="*85)
    print(df_ablation[['Ablation Configuration', 'Overall Accuracy (%)', 'Macro F1-Score (%)', 'DB_SMS (Minority) Recall (%)']].to_string(index=False))

    return df_ablation


if __name__ == "__main__":
    run_full_ablation_study()
