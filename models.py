"""
Deep Learning and Machine Learning Architectures for PMU Fault Detection
=========================================================================
Paper: Real-Time Fault Identification in Next-Generation Smart Grids
       Using Hybrid Deep Learning on Phasor Measurement Unit Representations
Manuscript: MEAENE-D-26-00032 (Measurement: Energy)

This module implements:
1. IntelliGrid_CNN_LSTM: Proposed Hybrid Spatial-Temporal Network with Grad-CAM hook support.
2. Pure_CNN: 2D Deep Convolutional Baseline.
3. Pure_LSTM: Multi-layer Bidirectional Recurrent Baseline.
4. PMU_Transformer: SOTA Vision/Time-Series Multi-Head Self-Attention Baseline.
5. Traditional Machine Learning Baselines: SVM, Random Forest, Gradient Boosting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class IntelliGrid_CNN_LSTM(nn.Module):
    """
    Proposed Hybrid CNN-LSTM Architecture for PMU Spatio-Temporal Representation Learning.
    Input Shape: (Batch, 3, 80, 300) [Channels, Spatial PMU Channels, Temporal Window]
    """
    def __init__(self, num_classes=3, conv_channels=[32, 64, 128], lstm_hidden=128, lstm_layers=2, dropout_rate=0.3):
        super(IntelliGrid_CNN_LSTM, self).__init__()
        self.num_classes = num_classes
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers

        # 1. Spatial Convolutional Feature Extraction Block
        self.conv1 = nn.Conv2d(3, conv_channels[0], kernel_size=(3, 3), stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(conv_channels[0])
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # (80, 300) -> (40, 150)

        self.conv2 = nn.Conv2d(conv_channels[0], conv_channels[1], kernel_size=(3, 3), stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(conv_channels[1])
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # (40, 150) -> (20, 75)

        self.conv3 = nn.Conv2d(conv_channels[1], conv_channels[2], kernel_size=(3, 3), stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(conv_channels[2])
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # (20, 75) -> (10, 75)

        # Spatial squeeze pooling to preserve temporal sequence length while collapsing spatial height
        self.spatial_pool = nn.AdaptiveAvgPool2d((1, None))  # (128, 10, 75) -> (128, 1, 75)

        # 2. Temporal Sequence Modeling Block (Bi-LSTM)
        # Input to LSTM: Sequence length = 75, Feature size = 128
        self.lstm = nn.LSTM(
            input_size=conv_channels[2],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if lstm_layers > 1 else 0.0
        )

        # 3. Dense Classification Head
        self.fc1 = nn.Linear(lstm_hidden * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)

        # Gradients hook storage for Grad-CAM
        self.gradients = None
        self.activations = None

    def activations_hook(self, grad):
        self.gradients = grad

    def get_activations_gradient(self):
        return self.gradients

    def get_activations(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.pool1(h)
        h = F.relu(self.bn2(self.conv2(h)))
        h = self.pool2(h)
        h = F.relu(self.bn3(self.conv3(h)))
        return h

    def forward(self, x):
        # x shape: (B, 3, 80, 300)
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.pool1(h)
        h = F.relu(self.bn2(self.conv2(h)))
        h = self.pool2(h)
        h = F.relu(self.bn3(self.conv3(h)))

        # Register hook for Grad-CAM
        if self.train_mode_cam():
            self.activations = h
            h.register_hook(self.activations_hook)

        h = self.pool3(h)  # (B, 128, 10, 75)
        h = self.spatial_pool(h)  # (B, 128, 1, 75)
        h = h.squeeze(2)  # (B, 128, 75)

        # Transpose to (B, Sequence_Length=75, Feature_Dim=128)
        seq = h.permute(0, 2, 1)

        # Temporal modeling via Bi-LSTM
        lstm_out, (hn, cn) = self.lstm(seq)  # (B, 75, 256)

        # Global temporal average pooling + last state representation
        temporal_avg = torch.mean(lstm_out, dim=1)  # (B, 256)

        # Classification
        out = self.fc1(temporal_avg)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.fc2(out)
        return logits

    def train_mode_cam(self):
        return hasattr(self, '_enable_cam') and self._enable_cam


class Pure_CNN(nn.Module):
    """
    Pure 2D Convolutional Baseline for Comparison.
    Uses deep convolutional layers followed by global average pooling.
    """
    def __init__(self, num_classes=3, dropout_rate=0.3):
        super(Pure_CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)  # (40, 150)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)  # (20, 75)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)  # (10, 37)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(256, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.pool1(h)
        h = F.relu(self.bn2(self.conv2(h)))
        h = self.pool2(h)
        h = F.relu(self.bn3(self.conv3(h)))
        h = self.pool3(h)
        h = F.relu(self.bn4(self.conv4(h)))
        h = self.global_pool(h).squeeze(-1).squeeze(-1)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


class Pure_LSTM(nn.Module):
    """
    Pure Recurrent (Bi-LSTM) Baseline for Comparison.
    Directly processes temporal sequence (300 time steps x 240 spatial features).
    """
    def __init__(self, num_classes=3, input_size=240, hidden_size=128, num_layers=2, dropout_rate=0.3):
        super(Pure_LSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,  # 80 * 3 = 240 features per time step
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0.0
        )
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x shape: (B, 3, 80, 300) -> permute to (B, 300, 3, 80) -> reshape to (B, 300, 240)
        B, C, H, W = x.shape
        seq = x.permute(0, 3, 1, 2).reshape(B, W, C * H)
        lstm_out, _ = self.lstm(seq)
        temporal_pool = torch.mean(lstm_out, dim=1)
        h = F.relu(self.fc1(temporal_pool))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x shape: (B, Seq_Len, d_model)
        return x + self.pe[:, :x.size(1)]


class PMU_Transformer(nn.Module):
    """
    SOTA Time-Series Transformer Baseline for PMU Disturbance Recognition.
    Applies Multi-Head Self-Attention over downsampled temporal PMU patches.
    """
    def __init__(self, num_classes=3, d_model=128, nhead=4, num_layers=2, dim_feedforward=256, dropout_rate=0.2):
        super(PMU_Transformer, self).__init__()
        # Initial projection of spatial columns to d_model
        self.input_proj = nn.Linear(80 * 3, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=500)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout_rate,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        
        self.fc1 = nn.Linear(d_model, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x shape: (B, 3, 80, 300) -> permute to (B, 300, 240)
        B, C, H, W = x.shape
        seq = x.permute(0, 3, 1, 2).reshape(B, W, C * H)
        proj = self.input_proj(seq)  # (B, 300, d_model)
        
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
        proj = torch.cat((cls_tokens, proj), dim=1)  # (B, 301, d_model)
        
        proj = self.pos_encoder(proj)
        encoded = self.transformer_encoder(proj)  # (B, 301, d_model)
        
        cls_out = encoded[:, 0, :]  # Class token representation (B, d_model)
        h = F.relu(self.fc1(cls_out))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


def count_parameters(model):
    """Counts total and trainable parameters of a PyTorch model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


if __name__ == "__main__":
    dummy_input = torch.randn(4, 3, 80, 300)
    
    models = {
        "IntelliGrid CNN-LSTM": IntelliGrid_CNN_LSTM(),
        "Pure CNN": Pure_CNN(),
        "Pure LSTM": Pure_LSTM(),
        "PMU Transformer": PMU_Transformer()
    }
    
    for name, model in models.items():
        total, trainable = count_parameters(model)
        out = model(dummy_input)
        print(f"[{name}] Output Shape: {out.shape}, Total Params: {total:,}, Trainable: {trainable:,}")
