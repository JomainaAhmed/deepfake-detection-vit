import argparse
import os
import time
from typing import Dict, Optional
import torch
from torch.amp import autocast, GradScaler
import torchvision
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

import checkpointing
import dataloaders
import train_utils
import vision_transformer


class Config:
    def __init__(self):
        self.batch_size = 64
        self.epoch = 15
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.num_workers = 4 if torch.cuda.is_available() else 0
        self.persistent_workers = self.num_workers > 0
        self.prefetch_factor = 2 if self.num_workers > 0 else None
        self.pin_memory = torch.cuda.is_available()
        self.data_dir = "data"

        self.img_size = 224
        self.in_channels = 3
        self.patch_size = 16
        self.num_transformer_layers = 12
        self.embedding_dim = 896
        self.mlp_size = 3072
        self.num_heads = 14
        self.attn_dropout = 0.0
        self.mlp_dropout = 0.1
        self.embedding_dropout = 0.1
        self.phase = "finetuning"
        self.projection_head_mode = "linear"
        self.mask_ratio = 0.75
        self.num_classes = 2
        self.norm_pix = False

        self.unfreezed_transformer_layers = 4
        self.init_mode = "mim"
        self.learning_rate = 1e-5
        self.weight_decay = 0.05
        self.warmup_ratio = 0.1
        self.max_grad_norm = 1.0
        self.weighted_loss = False
        self.seed = 42

        self.resume_training = False
        self.checkpoint_path = None
        self.pretrained_model_state_dict = "Spatial_Only_More_than_Base_PreTrained_4.pth"


def parse_args(config: Config) -> Config:
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning for DeepFake Detection ViT")
    parser.add_argument("--data_dir", type=str, default=config.data_dir)
    parser.add_argument("--epochs", type=int, default=config.epoch)
    parser.add_argument("--batch_size", type=int, default=config.batch_size)
    parser.add_argument("--lr", type=float, default=config.learning_rate)
    parser.add_argument("--weight_decay", type=float, default=config.weight_decay)
    parser.add_argument(
        "--init_mode",
        type=str,
        choices=["mim", "scratch", "imagenet"],
        default=config.init_mode,
        help="Weight initialization strategy for ablation studies",
    )
    parser.add_argument("--unfreeze_layers", type=int, default=None)
    parser.add_argument("--pretrained_path", type=str, default=config.pretrained_model_state_dict)
    parser.add_argument("--weighted_loss", action="store_true", default=config.weighted_loss)
    parser.add_argument("--num_workers", type=int, default=config.num_workers)
    parser.add_argument("--seed", type=int, default=config.seed)
    parser.add_argument("--resume", action="store_true", default=config.resume_training)
    parser.add_argument("--checkpoint_path", type=str, default=config.checkpoint_path)
    args = parser.parse_args()

    config.data_dir = args.data_dir
    config.epoch = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr
    config.weight_decay = args.weight_decay
    config.init_mode = args.init_mode
    if args.unfreeze_layers is not None:
        config.unfreezed_transformer_layers = args.unfreeze_layers
    elif args.init_mode == "scratch":
        config.unfreezed_transformer_layers = config.num_transformer_layers
    config.pretrained_model_state_dict = args.pretrained_path
    config.weighted_loss = args.weighted_loss
    config.num_workers = args.num_workers
    config.persistent_workers = args.num_workers > 0
    config.prefetch_factor = 2 if args.num_workers > 0 else None
    config.seed = args.seed
    config.resume_training = args.resume
    config.checkpoint_path = args.checkpoint_path
    return config


def _load_pretrained_weights(model: vision_transformer.ViT, pretrained_path: str, device: str) -> None:
    print(f"Loading pretrained weights from {pretrained_path}...")
    pretrained_state_dict, _, _ = checkpointing.load_model_bundle(
        pretrained_path, map_location=device
    )
    current_state_dict = model.state_dict()
    filtered_state_dict = {
        k: v
        for k, v in pretrained_state_dict.items()
        if k in current_state_dict and current_state_dict[k].shape == v.shape
    }

    pos_key = "patch_and_embed.position_embed"
    if pos_key in pretrained_state_dict and pos_key in current_state_dict:
        pretrained_pos = pretrained_state_dict[pos_key].to(device)
        expected_tokens = current_state_dict[pos_key].shape[1]
        if pretrained_pos.shape[1] + 1 == expected_tokens:
            class_pos = torch.zeros(1, 1, model.embedding_dim, device=device)
            torch.nn.init.trunc_normal_(class_pos, std=0.02)
            filtered_state_dict[pos_key] = torch.cat((pretrained_pos, class_pos), dim=1)

    result = model.load_state_dict(filtered_state_dict, strict=False)
    enc_missing = [k for k in result.missing_keys if k.startswith("transformer_encoder")]
    if enc_missing:
        raise RuntimeError(f"Encoder weights failed to load: {enc_missing[:5]} ...")
    print(
        f"Loaded {len(filtered_state_dict)} tensors; "
        f"missing (expected: head/class token): {len(result.missing_keys)}"
    )


def _get_encoder_blocks(model: torch.nn.Module):
    if hasattr(model, "transformer_encoder"):
        return model.transformer_encoder
    if hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
        return model.encoder.layers
    raise AttributeError("Model does not expose recognizable transformer encoder blocks.")


def _freeze_early_blocks(model: torch.nn.Module, unfreezed_layers: int) -> None:
    blocks = _get_encoder_blocks(model)
    num_layers = len(blocks)
    freeze_until = max(0, num_layers - unfreezed_layers)
    for i, block in enumerate(blocks):
        requires_grad = i >= freeze_until
        for param in block.parameters():
            param.requires_grad = requires_grad


def _set_training_mode(model: torch.nn.Module, unfreezed_layers: int) -> None:
    """Put the model in train mode while keeping frozen encoder blocks in eval mode."""
    model.train()
    blocks = _get_encoder_blocks(model)
    num_layers = len(blocks)
    freeze_until = max(0, num_layers - unfreezed_layers)
    for i in range(freeze_until):
        blocks[i].eval()


def build_finetuning_model(config: Config, num_classes: int):
    """Build custom ViT (MIM/scratch) or torchvision ImageNet-pretrained ViT-B/16 baseline."""
    if config.init_mode == "imagenet":
        if config.img_size != 224 or config.patch_size != 16:
            raise ValueError("ImageNet ViT-B/16 baseline requires img_size=224 and patch_size=16.")
        model = torchvision.models.vit_b_16(
            weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1
        )
        model.heads.head = torch.nn.Linear(model.hidden_dim, num_classes)
        model_config = {
            "arch": "torchvision_vit_b_16",
            "img_size": 224,
            "patch_size": 16,
            "num_classes": num_classes,
            "init_mode": "imagenet",
        }
        return model, model_config

    model = vision_transformer.ViT(
        img_size=config.img_size,
        in_channels=config.in_channels,
        patch_size=config.patch_size,
        num_transformer_layers=config.num_transformer_layers,
        embedding_dim=config.embedding_dim,
        mlp_size=config.mlp_size,
        num_heads=config.num_heads,
        attn_dropout=config.attn_dropout,
        mlp_dropout=config.mlp_dropout,
        embedding_dropout=config.embedding_dropout,
        phase=config.phase,
        projection_head_mode=config.projection_head_mode,
        mask_ratio=config.mask_ratio,
        num_classes=num_classes,
        norm_pix=config.norm_pix,
    )
    model_config = model.get_config()
    model_config["init_mode"] = config.init_mode
    return model, model_config


def _build_class_weights(dataset, device: str) -> Optional[torch.Tensor]:
    targets = getattr(dataset, "targets", None)
    if not targets:
        return None
    counts = torch.bincount(torch.tensor(targets, dtype=torch.long)).float()
    if (counts == 0).any():
        return None
    weights = counts.sum() / (len(counts) * counts)
    return weights.to(device)


def comprehensive_evaluation(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    device: str,
    class_to_idx: Optional[Dict[str, int]] = None,
):
    """Single-pass comprehensive test evaluation for metrics, loss, and ROC-AUC."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    total_samples = 0
    correct = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating Test Set"):
            images = images.to(device, non_blocking=(device == "cuda"))
            labels = labels.to(device, non_blocking=(device == "cuda"))
            with autocast(device_type="cuda", enabled=(device == "cuda")):
                outputs = model(images)
                loss = loss_fn(outputs, labels)

            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

            probs = torch.softmax(outputs.float(), dim=1)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = correct / max(total_samples, 1)

    if class_to_idx:
        idx_to_class = {idx: name for name, idx in class_to_idx.items()}
        target_names = [idx_to_class[i] for i in sorted(idx_to_class)]
    else:
        target_names = ["FAKE", "REAL"]

    print("\n--- Test Evaluation Results ---")
    print(f"Test Loss: {avg_loss:.6f} | Test Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report ({', '.join(f'{i}: {n}' for i, n in enumerate(target_names))}):")
    print(
        classification_report(
            all_labels,
            all_preds,
            labels=list(range(len(target_names))),
            target_names=target_names,
            digits=4,
            zero_division=0,
        )
    )

    if len(target_names) == 2:
        fake_idx = next(
            (idx for idx, name in enumerate(target_names) if name.upper() == "FAKE"),
            0,
        )
        try:
            auc = roc_auc_score(
                [int(y == fake_idx) for y in all_labels],
                [p[fake_idx] for p in all_probs],
            )
            print(f"ROC-AUC: {auc:.4f}")
        except ValueError as e:
            print(f"Warning: Could not compute ROC-AUC (single class present in test set): {e}")

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(target_names))))
    print("Confusion Matrix:")
    print(cm)

    return avg_loss, accuracy


def main():
    config = parse_args(Config())
    train_utils.set_seed(config.seed)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    scaler = GradScaler("cuda", enabled=(config.device == "cuda"))

    train_data, val_data, test_data = dataloaders.get_dataloader(
        phase=config.phase,
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor,
        persistent_workers=config.persistent_workers,
        img_size=config.img_size,
        seed=config.seed,
    )

    class_to_idx = getattr(train_data.dataset, "class_to_idx", {"FAKE": 0, "REAL": 1})
    num_classes = len(class_to_idx)

    model, model_config = build_finetuning_model(config, num_classes)
    model = model.to(config.device)

    _freeze_early_blocks(model, config.unfreezed_transformer_layers)

    param_groups = train_utils.build_adamw_param_groups(model, weight_decay=config.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=config.learning_rate)

    total_steps = max(1, config.epoch * len(train_data))
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = train_utils.build_cosine_warmup_scheduler(
        optimizer, total_steps=total_steps, warmup_steps=warmup_steps
    )

    class_weights = _build_class_weights(train_data.dataset, config.device) if config.weighted_loss else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    current_step = 0
    start_epoch = 0
    best_val_loss = float("inf")

    resume_path = config.checkpoint_path
    if config.resume_training and not resume_path:
        resume_path = train_utils.find_latest_checkpoint("checkpoints", "checkpoint_finetuning")

    if config.resume_training and resume_path and os.path.exists(resume_path):
        print(f"Loading checkpoint from {resume_path}...")
        start_epoch, current_step, _, metadata = checkpointing.load_checkpoint_with_state(
            model,
            optimizer,
            scaler,
            resume_path,
            map_location=config.device,
            scheduler=scheduler,
        )
        if metadata.get("best_metric") is not None:
            best_val_loss = float(metadata["best_metric"])
        print(f"Resuming from epoch {start_epoch + 1}")
    elif config.init_mode == "mim":
        pretrained_path = (
            config.pretrained_model_state_dict
            if os.path.exists(config.pretrained_model_state_dict)
            else os.path.join("models", config.pretrained_model_state_dict)
        )
        if os.path.exists(pretrained_path):
            _load_pretrained_weights(model, pretrained_path, config.device)
        else:
            raise FileNotFoundError(
                f"Pretrained weights not found at '{pretrained_path}'. "
                "Run pre_training.py first or pass --pretrained_path."
            )
        print("Starting MIM fine-tuning from epoch 1")
    elif config.init_mode == "scratch":
        print("Starting training from scratch (ablation mode) from epoch 1")
    else:
        print("Starting ImageNet-pretrained ViT-B/16 fine-tuning (ablation mode) from epoch 1")

    mode_suffix = "" if config.init_mode == "mim" else f"_{config.init_mode}"
    best_model_path = (
        f"models/More_than_Base_Finetuned{mode_suffix}_{config.epoch}_Last_{config.unfreezed_transformer_layers}_best.pt"
    )

    for epoch in range(start_epoch, config.epoch):
        start_time = time.time()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        _set_training_mode(model, config.unfreezed_transformer_layers)
        for train_img, train_labels in tqdm(train_data, desc=f"Epoch {epoch + 1}/{config.epoch} [Train]"):
            train_img = train_img.to(config.device, non_blocking=(config.device == "cuda"))
            train_labels = train_labels.to(config.device, non_blocking=(config.device == "cuda"))
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=(config.device == "cuda")):
                train_preds = model(train_img)
                loss = loss_fn(train_preds, train_labels)

            train_utils.optimizer_step(
                loss=loss,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                device=config.device,
                max_grad_norm=config.max_grad_norm,
            )
            scheduler.step()

            train_loss += loss.item() * train_img.size(0)
            preds = train_preds.argmax(dim=1)
            train_correct += (preds == train_labels).sum().item()
            train_total += train_labels.size(0)
            current_step += 1

        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for val_img, val_labels in tqdm(val_data, desc=f"Epoch {epoch + 1}/{config.epoch} [Val]"):
                val_img = val_img.to(config.device, non_blocking=(config.device == "cuda"))
                val_labels = val_labels.to(config.device, non_blocking=(config.device == "cuda"))

                with autocast(device_type="cuda", enabled=(config.device == "cuda")):
                    val_preds = model(val_img)
                    loss = loss_fn(val_preds, val_labels)
                    val_loss += loss.item() * val_img.size(0)

                val_pred = val_preds.argmax(dim=1)
                val_correct += (val_pred == val_labels).sum().item()
                val_total += val_labels.size(0)

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        end_time = time.time()

        print(
            f"Epoch {epoch + 1}/{config.epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Time: {end_time - start_time:.2f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpointing.save_model_bundle(
                best_model_path, model, model_config=model_config, class_to_idx=class_to_idx
            )
            print(f"New best validation loss ({best_val_loss:.4f}) saved to {best_model_path}")

        checkpointing.save_checkpoint(
            model,
            optimizer,
            scaler,
            epoch + 1,
            "checkpoints",
            f"checkpoint_finetuning{mode_suffix}_epoch_{epoch + 1}_last_{config.unfreezed_transformer_layers}.pth",
            loss=val_loss,
            accuracy=val_acc,
            step=current_step,
            scheduler=scheduler,
            best_metric=best_val_loss,
            model_config=model_config,
            class_to_idx=class_to_idx,
        )

    final_model_path = (
        f"models/More_than_Base_Finetuned{mode_suffix}_{config.epoch}_Last_{config.unfreezed_transformer_layers}.pt"
    )
    checkpointing.save_model_bundle(
        final_model_path, model, model_config=model_config, class_to_idx=class_to_idx
    )
    print(f"Saved final fine-tuned model to {final_model_path}")

    if os.path.exists(best_model_path):
        print(f"Loading best checkpoint ({best_model_path}) for final test evaluation...")
        best_state_dict, _, _ = checkpointing.load_model_bundle(
            best_model_path, map_location=config.device
        )
        if hasattr(model, "load_state_dict_compat"):
            model.load_state_dict_compat(best_state_dict)
        else:
            model.load_state_dict(best_state_dict)

    comprehensive_evaluation(model, test_data, loss_fn, config.device, class_to_idx=class_to_idx)


if __name__ == "__main__":
    main()
