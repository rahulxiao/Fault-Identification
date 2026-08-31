"""
Explainable AI (XAI) Engine: Grad-CAM & Spatio-Temporal Saliency Visualization
=============================================================================
Paper: Real-Time Fault Identification in Next-Generation Smart Grids
       Using Hybrid Deep Learning on Phasor Measurement Unit Representations
Manuscript: MEAENE-D-26-00032 (Measurement: Energy)

This module implements:
1. Grad-CAM (Gradient-weighted Class Activation Mapping) for CNN-LSTM.
2. Temporal and Spatio-channel feature attribution maps for PMU disturbance events.
3. Publication-quality multi-class XAI visualization overlays (DB_FLT, DB_GNL, DB_SMS).
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

class GradCAM:
    """
    Grad-CAM implementation tailored for the IntelliGrid CNN-LSTM architecture.
    Extracts gradient-weighted activations from the final convolutional layer.
    """
    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        # Hook to conv3 (final convolutional layer before spatial squeeze)
        target_layer = self.model.conv3
        self.hook_handles.append(target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(target_layer.register_full_backward_hook(backward_hook))

    def generate_cam(self, input_tensor, target_class=None):
        """
        Generates Grad-CAM heatmap for a single input tensor of shape (1, 3, 80, 300).
        """
        prev_cudnn = torch.backends.cudnn.enabled
        prev_mode = self.model.training
        try:
            # Temporarily disable cuDNN to allow backward pass through RNN in eval mode
            torch.backends.cudnn.enabled = False
            self.model.eval()
            self.model.zero_grad()
            
            output = self.model(input_tensor)

            if target_class is None:
                target_class = torch.argmax(output, dim=1).item()

            target_score = output[0, target_class]
            target_score.backward(retain_graph=True)
        finally:
            torch.backends.cudnn.enabled = prev_cudnn
            self.model.train(prev_mode)

        # Gradients shape: (1, 128, 20, 75)
        # Activations shape: (1, 128, 20, 75)
        gradients = self.gradients.detach()
        activations = self.activations.detach()

        # Global average pooling over spatial/temporal dimensions of feature maps
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (1, 128, 1, 1)

        # Weighted combination of forward activation maps
        cam = torch.sum(weights * activations, dim=1, keepdim=True)  # (1, 1, 20, 75)
        cam = F.relu(cam)  # Apply ReLU to retain only features with positive influence

        # Upsample CAM to original image size (80, 300)
        cam = F.interpolate(cam, size=(80, 300), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Min-max normalization
        cam_min, cam_max = np.min(cam), np.max(cam)
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        pred_probs = F.softmax(output, dim=1).squeeze().detach().cpu().numpy()
        return cam, pred_probs, target_class

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()


def plot_gradcam_explanation(raw_img_np, cam_map, true_class_name, pred_class_name, 
                            pred_prob, save_path=None):
    """
    Creates a comprehensive 3-panel XAI visualization:
    1. Original PMU Pseudo-Color Representation (Voltage & Frequency channels across 10 PMUs)
    2. Grad-CAM Spatial-Temporal Heatmap Overlay
    3. Temporal Importance Profile across the 5s Disturbance Window
    """
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), gridspec_kw={'height_ratios': [1.2, 1.2, 0.8]})
    plt.subplots_adjust(hspace=0.35)

    time_axis = np.linspace(-0.5, 4.5, 300)  # 5-second window: -0.5s pre-trigger to 4.5s post-trigger

    # Panel 1: Original PMU pseudo-color representation
    ax1 = axes[0]
    ax1.imshow(raw_img_np, aspect='auto', extent=[-0.5, 4.5, 80, 0])
    ax1.set_title(f"Original PMU Spatio-Temporal Representation | True Class: {true_class_name}", fontsize=12, fontweight='bold')
    ax1.set_ylabel("PMU Channels\n(V: 1-10, F: 1-10)", fontsize=10)
    ax1.axvline(0.0, color='yellow', linestyle='--', linewidth=1.5, label='Disturbance Trigger (t = 0s)')
    ax1.legend(loc='upper right', framealpha=0.8)

    # Panel 2: Grad-CAM Heatmap Overlay
    ax2 = axes[1]
    ax2.imshow(raw_img_np, aspect='auto', extent=[-0.5, 4.5, 80, 0], alpha=0.55)
    im = ax2.imshow(cam_map, cmap='jet', alpha=0.55, aspect='auto', extent=[-0.5, 4.5, 80, 0])
    status_color = 'green' if true_class_name == pred_class_name else 'red'
    ax2.set_title(f"Grad-CAM Spatio-Temporal Attribution | Predicted: {pred_class_name} (Confidence: {pred_prob*100:.1f}%)", 
                  fontsize=12, fontweight='bold', color=status_color)
    ax2.set_ylabel("PMU Channels\n(V: 1-10, F: 1-10)", fontsize=10)
    ax2.axvline(0.0, color='white', linestyle='--', linewidth=1.5)
    cbar = fig.colorbar(im, ax=ax2, orientation='vertical', fraction=0.025, pad=0.02)
    cbar.set_label('Attribution Weight', fontsize=9)

    # Panel 3: Temporal Importance Profile (Mean across spatial channels)
    temporal_profile = np.mean(cam_map, axis=0)
    ax3 = axes[2]
    ax3.plot(time_axis, temporal_profile, color='#1f77b4', linewidth=2.0, label='Temporal Attention')
    ax3.fill_between(time_axis, 0, temporal_profile, color='#1f77b4', alpha=0.3)
    ax3.axvline(0.0, color='red', linestyle='--', linewidth=1.5, label='Disturbance Trigger (t = 0s)')
    ax3.set_xlim([-0.5, 4.5])
    ax3.set_ylim([0, 1.05])
    ax3.set_xlabel("Time Relative to Disturbance Trigger (seconds)", fontsize=10)
    ax3.set_ylabel("Attention Score", fontsize=10)
    ax3.set_title("Temporal Feature Saliency Dynamics", fontsize=11, fontweight='bold')
    ax3.grid(True, linestyle=':', alpha=0.6)
    ax3.legend(loc='upper right', framealpha=0.8)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    from models import IntelliGrid_CNN_LSTM
    model = IntelliGrid_CNN_LSTM()
    gradcam = GradCAM(model)
    dummy = torch.randn(1, 3, 80, 300)
    cam, probs, target = gradcam.generate_cam(dummy)
    print(f"GradCAM generated successfully! CAM shape: {cam.shape}, Probabilities: {probs}")
    gradcam.remove_hooks()
