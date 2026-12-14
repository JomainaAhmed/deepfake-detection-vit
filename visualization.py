from __future__ import annotations
import os
from typing import Sequence, Tuple
import matplotlib.pyplot as plt
import torch


class MIMVisualizer:
    """Save patch-reconstruction panels and loss curves during MIM pretraining."""

    def __init__(self, save_dir: str = "visualizations"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def denormalize_image(
        self,
        tensor: torch.Tensor,
        mean: Sequence[float] = (0.5, 0.5, 0.5),
        std: Sequence[float] = (0.5, 0.5, 0.5),
    ) -> torch.Tensor:
        """Undo dataset normalization and clamp to [0, 1] for consistent display."""
        t = tensor.detach().float().cpu()
        mean_t = torch.tensor(mean, dtype=t.dtype).view(-1, 1, 1)
        std_t = torch.tensor(std, dtype=t.dtype).view(-1, 1, 1)
        return torch.clamp(t * std_t + mean_t, 0.0, 1.0)

    def image_to_patches(self, img: torch.Tensor, patch_size: int) -> torch.Tensor:
        """Convert [C, H, W] image into [N, C * P * P] patches."""
        C, H, W = img.shape
        N = (H // patch_size) * (W // patch_size)
        patches = img.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
        patches = patches.contiguous().view(C, N, patch_size, patch_size).permute(1, 0, 2, 3)
        return patches.reshape(N, -1)

    def visualize_patch_reconstruction(
        self,
        original_img: torch.Tensor,
        reconstructed_patches: torch.Tensor,
        mask: torch.Tensor,
        step: int,
        loss_value: float,
        patch_size: int = 16,
        norm_pix: bool = False,
        mean: Sequence[float] = (0.5, 0.5, 0.5),
        std: Sequence[float] = (0.5, 0.5, 0.5),
    ) -> str:
        """Visualize original image, reconstructed patches, error map, mask, and histograms."""
        _, C, H, W = original_img.shape
        P = patch_size
        patches_per_h = H // P
        patches_per_w = W // P
        N = patches_per_h * patches_per_w

        orig_raw = original_img[0].detach().float().cpu()
        pred_patches = reconstructed_patches[0].detach().float().cpu().view(N, -1)

        if norm_pix:
            orig_patches = self.image_to_patches(orig_raw, P)
            patch_mean = orig_patches.mean(dim=-1, keepdim=True)
            patch_std = (orig_patches.var(dim=-1, keepdim=True, unbiased=False) + 1e-6).sqrt()
            pred_patches = pred_patches * patch_std + patch_mean

        spatial_range = [pred_patches.min().item(), pred_patches.max().item()]
        log_file = os.path.join(self.save_dir, "recon_range.txt")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(
                f"Step {step} | Loss: {loss_value:.4f} | "
                f"Spatial range: [{spatial_range[0]:.4f}, {spatial_range[1]:.4f}]\n"
            )

        mean_t = torch.tensor(mean, dtype=torch.float32).view(1, C, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(1, C, 1, 1)

        original_display = self.denormalize_image(orig_raw, mean=mean, std=std)
        pred_patches_img = torch.clamp(pred_patches.view(N, C, P, P) * std_t + mean_t, 0.0, 1.0)
        reconstructed_img = self.patches_to_image(
            pred_patches_img, patches_per_row=patches_per_w, patches_per_col=patches_per_h
        )

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        axes[0, 0].imshow(original_display.permute(1, 2, 0).numpy())
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(reconstructed_img.permute(1, 2, 0).numpy())
        axes[0, 1].set_title("Reconstructed (Spatial)")
        axes[0, 1].axis("off")

        # Mean absolute error across channels produces a 2D map so cmap='hot' applies.
        diff = torch.abs(original_display - reconstructed_img).mean(dim=0)
        axes[0, 2].imshow(diff.numpy(), cmap="hot", vmin=0.0, vmax=1.0)
        axes[0, 2].set_title("Absolute Difference Map")
        axes[0, 2].axis("off")

        mask_flat = mask[0].detach().cpu().view(patches_per_h, patches_per_w).numpy()
        axes[1, 0].imshow(mask_flat, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, 0].set_title(
            f"Mask (White=Masked)\nRatio: {mask[0].float().mean().item():.2f}"
        )
        axes[1, 0].axis("off")

        self.plot_patch_statistics(orig_raw, pred_patches, axes[1, 1])

        info_text = (
            f"Step: {step}\n"
            f"Loss: {loss_value:.4f}\n"
            f"Pred range: [{spatial_range[0]:.3f}, {spatial_range[1]:.3f}]"
        )
        axes[1, 2].text(
            0.5, 0.5, info_text, ha="center", va="center", transform=axes[1, 2].transAxes, fontsize=11
        )
        axes[1, 2].set_title("Training Info + Ranges")
        axes[1, 2].axis("off")

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f"recon_step_{step:06d}.png")
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def patches_to_image(
        self, patches: torch.Tensor, patches_per_row: int, patches_per_col: int | None = None
    ) -> torch.Tensor:
        """Convert patches [N, C, P, P] back to full image [C, H, W]."""
        if len(patches.shape) != 4:
            raise ValueError(f"Unexpected patches shape: {patches.shape}")
        N, C, P, _ = patches.shape
        if patches_per_col is None:
            patches_per_col = N // patches_per_row
        patches = patches.view(patches_per_col, patches_per_row, C, P, P)
        patches = patches.permute(2, 0, 3, 1, 4)
        return patches.contiguous().view(C, patches_per_col * P, patches_per_row * P)

    def plot_patch_statistics(
        self, original_img: torch.Tensor, reconstructed_patches: torch.Tensor, ax
    ):
        """Plot histogram of original vs reconstructed normalized pixel values."""
        orig_vals = original_img.detach().flatten().cpu().numpy()
        recon_vals = reconstructed_patches.detach().flatten().cpu().numpy()

        ax.hist(orig_vals, bins=50, alpha=0.7, label="Original", color="blue", density=True)
        ax.hist(recon_vals, bins=50, alpha=0.7, label="Reconstructed", color="red", density=True)
        ax.set_xlabel("Pixel Values")
        ax.set_ylabel("Density")
        ax.set_title("Pixel Value Distribution")
        ax.legend()
        ax.grid(True, alpha=0.3)

    def plot_loss_curve(self, losses: Sequence[float], steps: Sequence[int], step: int) -> str:
        """Plot and save training loss curve."""
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(steps, losses, "b-", linewidth=2)
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("MIM Loss")
        ax.set_title("Training Loss Curve")
        ax.grid(True, alpha=0.3)
        save_path = os.path.join(self.save_dir, f"loss_curve_step_{step:06d}.png")
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return save_path
