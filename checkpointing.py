import os
from typing import Any, Dict, Optional, Tuple
import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    save_dir: str,
    filename: str,
    loss: Optional[float] = None,
    accuracy: Optional[float] = None,
    step: int = 0,
    scheduler: Optional[Any] = None,
    best_metric: Optional[float] = None,
    history: Optional[Dict[str, Any]] = None,
    model_config: Optional[Dict[str, Any]] = None,
    class_to_idx: Optional[Dict[str, int]] = None,
) -> str:
    """Save complete training checkpoint with optimizer, scaler, scheduler, and RNG states."""
    os.makedirs(save_dir, exist_ok=True)

    resolved_config = model_config
    if resolved_config is None and hasattr(model, "get_config"):
        resolved_config = model.get_config()

    checkpoint = {
        "epoch": epoch,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "loss": loss,
        "accuracy": accuracy,
        "best_metric": best_metric,
        "history": history,
        "model_config": resolved_config,
        "class_to_idx": class_to_idx,
        "rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    filepath = os.path.join(save_dir, filename)
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")
    return filepath


def _load_model_weights(model: torch.nn.Module, state_dict: dict, strict: bool = True):
    if hasattr(model, "load_state_dict_compat"):
        return model.load_state_dict_compat(state_dict, strict=strict)
    return model.load_state_dict(state_dict, strict=strict)


def load_checkpoint_with_state(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[torch.amp.GradScaler],
    checkpoint_path: str,
    map_location: Optional[str] = None,
    scheduler: Optional[Any] = None,
    weights_only: bool = True,
) -> Tuple[int, int, Optional[float], Dict[str, Any]]:
    """Load training checkpoint and return (epoch, step, loss, metadata)."""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return 0, 0, None, {}

    if map_location is None:
        map_location = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=weights_only)
    _load_model_weights(model, checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        print("GradScaler state loaded")
    elif scaler is not None:
        print("Warning: No GradScaler state found in checkpoint")

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if "rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        try:
            cuda_states = [s.cpu() for s in checkpoint["cuda_rng_state"]]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception as e:
            print(f"Warning: Could not restore CUDA RNG state: {e}")

    epoch = checkpoint.get("epoch", 0)
    step = checkpoint.get("step", 0)
    loss = checkpoint.get("loss", None)
    metadata = {
        "accuracy": checkpoint.get("accuracy"),
        "best_metric": checkpoint.get("best_metric"),
        "history": checkpoint.get("history"),
        "model_config": checkpoint.get("model_config"),
        "class_to_idx": checkpoint.get("class_to_idx"),
    }

    print(f"Checkpoint successfully loaded from epoch {epoch}, step {step}")
    return epoch, step, loss, metadata


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[torch.amp.GradScaler],
    checkpoint_path: str,
    map_location: Optional[str] = None,
    scheduler: Optional[Any] = None,
    weights_only: bool = True,
):
    """Backward-compatible checkpoint loader returning (epoch, step, loss, model, optimizer, scaler)."""
    epoch, step, loss, _ = load_checkpoint_with_state(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        checkpoint_path=checkpoint_path,
        map_location=map_location,
        scheduler=scheduler,
        weights_only=weights_only,
    )
    return epoch, step, loss, model, optimizer, scaler


def save_model_bundle(
    filepath: str,
    model: torch.nn.Module,
    model_config: Optional[Dict[str, Any]] = None,
    class_to_idx: Optional[Dict[str, int]] = None,
) -> str:
    """Save model weights alongside architecture config and class mapping."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    resolved_config = model_config
    if resolved_config is None and hasattr(model, "get_config"):
        resolved_config = model.get_config()

    bundle = {
        "state_dict": model.state_dict(),
        "model_config": resolved_config,
        "class_to_idx": class_to_idx,
    }
    torch.save(bundle, filepath)
    return filepath


def load_model_bundle(
    filepath: str,
    map_location: Optional[str] = "cpu",
    weights_only: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]], Optional[Dict[str, int]]]:
    """Load a saved model bundle or legacy raw state_dict safely."""
    payload = torch.load(filepath, map_location=map_location, weights_only=weights_only)
    if isinstance(payload, dict) and "state_dict" in payload:
        return (
            payload["state_dict"],
            payload.get("model_config"),
            payload.get("class_to_idx"),
        )
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return (
            payload["model_state_dict"],
            payload.get("model_config"),
            payload.get("class_to_idx"),
        )
    return payload, None, None
