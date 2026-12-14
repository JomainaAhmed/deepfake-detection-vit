import math
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def _infer_patch_grid(model, spatial_size: Tuple[int, int], num_patches: int) -> Tuple[int, int]:
    """Determine (H_patches, W_patches) from model.patch_size or square fallback."""
    H, W = spatial_size
    patch_size = getattr(model, "patch_size", None)
    if patch_size and H % patch_size == 0 and W % patch_size == 0:
        h_p, w_p = H // patch_size, W // patch_size
        if h_p * w_p == num_patches:
            return h_p, w_p

    side = int(math.isqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(
            f"Cannot reshape {num_patches} patches into a 2D grid for spatial size {spatial_size}."
        )
    return side, side


def _normalize_cam_batch(cam_upsampled: torch.Tensor) -> np.ndarray:
    """Normalize a [B, H, W] CAM tensor per sample to [0, 1] and return numpy array."""
    B = cam_upsampled.shape[0]
    flat = cam_upsampled.view(B, -1)
    min_vals = flat.min(dim=1, keepdim=True).values.view(B, 1, 1)
    cam_shifted = cam_upsampled - min_vals
    max_vals = cam_shifted.view(B, -1).max(dim=1, keepdim=True).values.view(B, 1, 1)
    cam_norm = cam_shifted / (max_vals + 1e-8)
    result = cam_norm.detach().cpu().numpy()
    return result[0] if B == 1 else result


class ViTGradCAM:
    """Gradient-weighted Class Activation Mapping for Vision Transformers."""

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None):
        self.model = model
        if target_layer is None:
            # LayerNorm at the start of the last attention block retains non-zero
            # gradients across all spatial patch tokens, unlike post-MSA layers.
            target_layer = model.transformer_encoder[-1].msa_block.layer_norm
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self.fwd_hook = target_layer.register_forward_hook(self.save_activation)
        self.bwd_hook = target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        """Remove registered hooks to prevent memory leaks."""
        if getattr(self, "fwd_hook", None) is not None:
            self.fwd_hook.remove()
            self.fwd_hook = None
        if getattr(self, "bwd_hook", None) is not None:
            self.bwd_hook.remove()
            self.bwd_hook = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()

    def generate_cam_and_logits(
        self, input_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> Tuple[Optional[np.ndarray], torch.Tensor]:
        """Compute both model logits and Grad-CAM heatmap in a single forward+backward pass."""
        self.model.eval()
        self.gradients = None
        self.activations = None

        if input_tensor.dim() == 3:
            model_input = input_tensor.unsqueeze(0)
            spatial_size = (input_tensor.shape[1], input_tensor.shape[2])
        elif input_tensor.dim() == 4:
            model_input = input_tensor
            spatial_size = (input_tensor.shape[2], input_tensor.shape[3])
        else:
            raise ValueError(
                f"Expected 3D (C, H, W) or 4D (B, C, H, W) tensor, got {input_tensor.shape}"
            )

        with torch.enable_grad():
            output = self.model(model_input)
            if target_class is None:
                target_indices = output.argmax(dim=1)
            else:
                target_indices = torch.full(
                    (output.shape[0],), target_class, dtype=torch.long, device=output.device
                )

            self.model.zero_grad(set_to_none=True)
            selected_scores = output.gather(1, target_indices.unsqueeze(1)).sum()
            selected_scores.backward()

        if self.gradients is None or self.activations is None:
            print("WARNING: No gradients or activations captured!")
            return None, output.detach()

        B, N, _ = self.activations.shape
        num_patches = N - 1  # Spatial patches are 0..N-2; CLS token is at N-1.
        h_patches, w_patches = _infer_patch_grid(self.model, spatial_size, num_patches)

        spatial_grads = self.gradients[:, :num_patches, :]
        spatial_acts = self.activations[:, :num_patches, :]

        if spatial_grads.abs().sum().item() == 0.0:
            print(
                "WARNING: Captured spatial gradients are zero; choose an earlier layer "
                "such as transformer_encoder[-1].msa_block.layer_norm."
            )

        weights = spatial_grads.mean(dim=1, keepdim=True)  # [B, 1, D]
        cam = torch.matmul(spatial_acts, weights.transpose(1, 2)).squeeze(-1)  # [B, num_patches]
        cam = F.relu(cam)
        cam_spatial = cam.view(B, h_patches, w_patches)

        cam_upsampled = F.interpolate(
            cam_spatial.unsqueeze(1),
            size=spatial_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        return _normalize_cam_batch(cam_upsampled), output.detach()

    def generate_cam(
        self, input_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> Optional[np.ndarray]:
        cam, _ = self.generate_cam_and_logits(input_tensor, target_class=target_class)
        return cam


class ViTAttentionRollout:
    """Gradient-weighted Attention Rollout for class-specific ViT explainability."""

    def __init__(self, model: torch.nn.Module):
        self.model = model

    def generate_cam_and_logits(
        self, input_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """Compute logits and gradient-weighted attention rollout map."""
        self.model.eval()

        if input_tensor.dim() == 3:
            model_input = input_tensor.unsqueeze(0)
            spatial_size = (input_tensor.shape[1], input_tensor.shape[2])
        elif input_tensor.dim() == 4:
            model_input = input_tensor
            spatial_size = (input_tensor.shape[2], input_tensor.shape[3])
        else:
            raise ValueError(
                f"Expected 3D (C, H, W) or 4D (B, C, H, W) tensor, got {input_tensor.shape}"
            )

        with torch.enable_grad():
            output, attentions = self.model.forward_with_attentions(model_input)
            for attn in attentions:
                attn.retain_grad()

            if target_class is None:
                target_indices = output.argmax(dim=1)
            else:
                target_indices = torch.full(
                    (output.shape[0],), target_class, dtype=torch.long, device=output.device
                )

            self.model.zero_grad(set_to_none=True)
            selected_scores = output.gather(1, target_indices.unsqueeze(1)).sum()
            selected_scores.backward()

        B, _, N, _ = attentions[0].shape
        num_patches = N - 1
        h_patches, w_patches = _infer_patch_grid(self.model, spatial_size, num_patches)

        eye = torch.eye(N, device=model_input.device).unsqueeze(0)
        rollout = eye.expand(B, -1, -1).clone()

        for attn in attentions:
            grad = attn.grad if attn.grad is not None else torch.ones_like(attn)
            # Chefer-style positive relevance weighting across attention heads
            weighted = F.relu(attn.detach() * grad.detach()).mean(dim=1)
            a_hat = 0.5 * weighted + 0.5 * eye
            a_hat = a_hat / (a_hat.sum(dim=-1, keepdim=True) + 1e-8)
            rollout = torch.bmm(a_hat, rollout)

        # CLS token is at index N-1; take its relevance to spatial patches 0..N-2
        cls_relevance = rollout[:, -1, :num_patches]
        cam_spatial = cls_relevance.view(B, h_patches, w_patches)

        cam_upsampled = F.interpolate(
            cam_spatial.unsqueeze(1),
            size=spatial_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        return _normalize_cam_batch(cam_upsampled), output.detach()

    def generate_cam(
        self, input_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> np.ndarray:
        cam, _ = self.generate_cam_and_logits(input_tensor, target_class=target_class)
        return cam
