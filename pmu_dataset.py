"""
PMU Dataset Loader, Preprocessing, and Zero-Leakage Cross-Validation
=====================================================================
Paper: Real-Time Fault Identification in Next-Generation Smart Grids
       Using Hybrid Deep Learning on Phasor Measurement Unit Representations
Manuscript: MEAENE-D-26-00032 (Measurement: Energy)

This module handles:
1. Loading PMU image representations (80x300x3) from IMG_PMU_DATA_NT_VF_001.
2. Label encoding for the 3 physical disturbance classes:
   - DB_FLT (Class 0): Power System Faults (243 samples)
   - DB_GNL (Class 1): Loss of Generation (140 samples)
   - DB_SMS (Class 2): Synchronous Motor Switching (21 samples)
3. Zero-leakage Stratified K-Fold CV partitioning (split prior to augmentation).
4. Physics-informed data augmentation applied strictly to training folds.
5. Standardized PyTorch Dataset and DataLoader generation.
"""

import os
import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold

# Class definitions and metadata
CLASS_NAMES = ['DB_FLT', 'DB_GNL', 'DB_SMS']
CLASS_DESCRIPTIONS = {
    'DB_FLT': 'Power System Transmission Line Faults (Symmetrical & Unsymmetrical)',
    'DB_GNL': 'Loss of Generation / Generator Tripping Disturbance',
    'DB_SMS': 'Synchronous Motor Switching & Load Transient Events'
}
LABEL_MAP = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

class PMUDataset(Dataset):
    """PyTorch Dataset for PMU Image Representations."""
    def __init__(self, images, labels, transform=None, is_train=False):
        """
        Args:
            images (np.ndarray): Array of shape (N, H, W, C) float32 in [0, 1].
            labels (np.ndarray): Array of shape (N,) int64.
            transform (callable, optional): Augmentation transform.
            is_train (bool): Whether this is a training split.
        """
        self.images = images.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.transform = transform
        self.is_train = is_train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].copy() # Shape: (H, W, C)
        label = self.labels[idx]

        if self.is_train and self.transform is not None:
            img = self.transform(img)

        # Transpose from (H, W, C) to PyTorch tensor format (C, H, W)
        tensor_img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
        tensor_label = torch.tensor(label, dtype=torch.long)
        return tensor_img, tensor_label


class PhysicsInformedPMUAugmentor:
    """
    Physics-informed PMU data augmentation applied strictly during training.
    Simulates sensor noise, timing drift, and measurement scaling:
    1. Amplitude scaling: alpha ~ U(0.98, 1.02)
    2. Temporal shifting: s in [-3, 3] time points
    3. Additive Gaussian noise: epsilon ~ N(0, 0.01)
    """
    def __init__(self, scale_range=(0.98, 1.02), shift_range=(-3, 3), noise_std=0.01):
        self.scale_range = scale_range
        self.shift_range = shift_range
        self.noise_std = noise_std

    def __call__(self, img):
        # img shape: (H, W, C), values in [0, 1]
        H, W, C = img.shape
        augmented = img.copy()

        # 1. Amplitude scaling
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        augmented = augmented * scale

        # 2. Temporal shift (along W axis, corresponding to time dimension 300 steps)
        shift = np.random.randint(self.shift_range[0], self.shift_range[1] + 1)
        if shift != 0:
            augmented = np.roll(augmented, shift=shift, axis=1)
            # Fill boundary with nearest value to maintain physical continuity
            if shift > 0:
                augmented[:, :shift, :] = augmented[:, shift:shift+1, :]
            else:
                augmented[:, shift:, :] = augmented[:, shift-1:shift, :]

        # 3. Additive Gaussian sensor noise
        noise = np.random.normal(0, self.noise_std, size=augmented.shape)
        augmented = augmented + noise

        # Clip values to valid range [0, 1]
        augmented = np.clip(augmented, 0.0, 1.0)
        return augmented


def load_raw_pmu_dataset(data_dir="IMG_PMU_DATA_NT_VF_001"):
    """
    Scans data directory and loads all original PMU images and labels.
    Automatically checks current directory and 'data/' subdirectory.
    """
    if not os.path.exists(data_dir):
        alt_path = os.path.join("data", data_dir)
        if os.path.exists(alt_path):
            data_dir = alt_path

    images_list = []
    labels_list = []
    file_paths = []

    for class_name in CLASS_NAMES:
        class_folder = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_folder):
            raise FileNotFoundError(f"Class folder not found: {class_folder}")

        files = sorted(glob.glob(os.path.join(class_folder, "*.jpg")) + 
                       glob.glob(os.path.join(class_folder, "*.png")))
        label = LABEL_MAP[class_name]

        print(f"Loading class '{class_name}' ({CLASS_DESCRIPTIONS[class_name]}): {len(files)} files")
        for f in files:
            img = Image.open(f).convert("RGB")
            arr = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1]
            images_list.append(arr)
            labels_list.append(label)
            file_paths.append(f)

    images = np.array(images_list, dtype=np.float32)
    labels = np.array(labels_list, dtype=np.int64)

    print(f"Total PMU images loaded: {len(images)}, Shape: {images.shape}")
    for c_idx, c_name in enumerate(CLASS_NAMES):
        count = (labels == c_idx).sum()
        pct = (count / len(labels)) * 100
        print(f"  - {c_name} (Class {c_idx}): {count} samples ({pct:.1f}%)")

    return images, labels, file_paths


def get_stratified_kfold_splits(images, labels, n_splits=5, seed=42):
    """
    Creates stratified K-fold cross validation splits strictly on raw data
    before any data augmentation to guarantee zero data leakage.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(images, labels)):
        splits.append({
            'fold': fold + 1,
            'train_idx': train_idx,
            'val_idx': val_idx
        })
    return splits


def create_fold_dataloaders(images, labels, train_idx, val_idx, batch_size=16, 
                           augment_train=True, balance_training=True, target_train_samples=800):
    """
    Constructs PyTorch DataLoaders for a specific cross-validation fold.
    Applies augmentation and optional class balancing ONLY to the training fold.
    The validation fold remains untouched raw PMU signals.
    """
    X_train_raw = images[train_idx]
    y_train_raw = labels[train_idx]
    X_val = images[val_idx]
    y_val = labels[val_idx]

    augmentor = PhysicsInformedPMUAugmentor() if augment_train else None

    if balance_training:
        # Augment / balance training set to target_train_samples per fold
        unique_classes, counts = np.unique(y_train_raw, return_counts=True)
        max_count = max(counts)
        target_per_class = max(target_train_samples // len(unique_classes), max_count)

        X_train_augmented = []
        y_train_augmented = []

        for c in unique_classes:
            c_mask = (y_train_raw == c)
            c_imgs = X_train_raw[c_mask]
            
            # Always include original raw samples
            X_train_augmented.extend(c_imgs)
            y_train_augmented.extend([c] * len(c_imgs))

            # Augment remaining samples to reach target
            needed = target_per_class - len(c_imgs)
            if needed > 0:
                for i in range(needed):
                    src_img = c_imgs[i % len(c_imgs)]
                    aug_img = augmentor(src_img) if augmentor else src_img.copy()
                    X_train_augmented.append(aug_img)
                    y_train_augmented.append(c)

        X_train = np.array(X_train_augmented, dtype=np.float32)
        y_train = np.array(y_train_augmented, dtype=np.int64)
    else:
        X_train = X_train_raw
        y_train = y_train_raw

    train_dataset = PMUDataset(X_train, y_train, transform=augmentor, is_train=True)
    val_dataset = PMUDataset(X_val, y_val, transform=None, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    return train_loader, val_loader, (X_train, y_train), (X_val, y_val)


if __name__ == "__main__":
    imgs, lbls, paths = load_raw_pmu_dataset()
    splits = get_stratified_kfold_splits(imgs, lbls, n_splits=5)
    print(f"Generated {len(splits)} stratified folds successfully.")
    t_loader, v_loader, (Xt, yt), (Xv, yv) = create_fold_dataloaders(
        imgs, lbls, splits[0]['train_idx'], splits[0]['val_idx']
    )
    print(f"Fold 1 - Train samples: {len(Xt)}, Val samples: {len(Xv)}")
    for batch_x, batch_y in t_loader:
        print(f"Batch X shape: {batch_x.shape}, Batch y shape: {batch_y.shape}")
        break
