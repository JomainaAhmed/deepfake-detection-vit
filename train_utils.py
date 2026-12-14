import math
import os
import random
import re
from typing import Dict, List, Optional
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_adamw_param_groups(
    model: torch.nn.Module, weight_decay: float = 0.05
) -> List[Dict]:
    """Separate trainable parameters into decayed weights and non-decayed norms/biases/embeddings."""
    decay_params = []
    no_decay_params = []
    no_decay_keywords = ("bias", "layer_norm", "position_embed", "class_embed", "mask_token", "decoder_pos_embed")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or any(kw in name for kw in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear-warmup + cosine-decay learning rate scheduler."""
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def optimizer_step(
    loss: torch.Tensor,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: str,
    max_grad_norm: Optional[float] = 1.0,
) -> None:
    """Perform backward pass, optional gradient clipping, and optimizer update."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if device == "cuda":
        scaler.scale(loss).backward()
        if max_grad_norm is not None and max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if max_grad_norm is not None and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        optimizer.step()


def find_latest_checkpoint(checkpoint_dir: str, prefix: str) -> Optional[str]:
    """Return the highest-epoch checkpoint matching `<prefix>*epoch_<N>*.pth` in `checkpoint_dir`."""
    if not os.path.isdir(checkpoint_dir):
        return None

    pattern = re.compile(rf"^{re.escape(prefix)}.*epoch_(\d+).*\.pth$")
    candidates = []
    for fname in os.listdir(checkpoint_dir):
        match = pattern.match(fname)
        if match:
            candidates.append((int(match.group(1)), os.path.join(checkpoint_dir, fname)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]
