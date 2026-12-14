import argparse
import os
import time
import torch
from torch.amp import autocast, GradScaler
from tqdm import tqdm

import checkpointing
import dataloaders
import train_utils
import vision_transformer
import visualization


class Config:
    def __init__(self):
        self.batch_size = 120
        self.epoch = 4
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
        self.num_decoder_layers = 2
        self.embedding_dim = 896
        self.mlp_size = 3072
        self.num_heads = 14
        self.attn_dropout = 0.0
        self.mlp_dropout = 0.1
        self.embedding_dropout = 0.1
        self.phase = "pretraining"
        self.projection_head_mode = "linear"
        self.mask_ratio = 0.75
        self.num_classes = 2
        self.norm_pix = False

        self.learning_rate = 1e-4
        self.weight_decay = 0.05
        self.warmup_ratio = 0.05
        self.max_grad_norm = 1.0
        self.vis_every = 250
        self.seed = 42

        self.resume_training = False
        self.checkpoint_path = None


def parse_args(config: Config) -> Config:
    parser = argparse.ArgumentParser(description="MIM Pretraining for DeepFake Detection ViT")
    parser.add_argument("--data_dir", type=str, default=config.data_dir)
    parser.add_argument("--epochs", type=int, default=config.epoch)
    parser.add_argument("--batch_size", type=int, default=config.batch_size)
    parser.add_argument("--lr", type=float, default=config.learning_rate)
    parser.add_argument("--weight_decay", type=float, default=config.weight_decay)
    parser.add_argument("--mask_ratio", type=float, default=config.mask_ratio)
    parser.add_argument("--norm_pix", action="store_true", default=config.norm_pix)
    parser.add_argument(
        "--projection_head_mode",
        type=str,
        choices=["linear", "conv"],
        default=config.projection_head_mode,
    )
    parser.add_argument("--vis_every", type=int, default=config.vis_every)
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
    config.mask_ratio = args.mask_ratio
    config.norm_pix = args.norm_pix
    config.projection_head_mode = args.projection_head_mode
    config.vis_every = args.vis_every
    config.num_workers = args.num_workers
    config.persistent_workers = args.num_workers > 0
    config.prefetch_factor = 2 if args.num_workers > 0 else None
    config.seed = args.seed
    config.resume_training = args.resume
    config.checkpoint_path = args.checkpoint_path
    return config


def main():
    config = parse_args(Config())
    train_utils.set_seed(config.seed)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    scaler = GradScaler("cuda", enabled=(config.device == "cuda"))

    model = vision_transformer.ViT(
        img_size=config.img_size,
        in_channels=config.in_channels,
        patch_size=config.patch_size,
        num_transformer_layers=config.num_transformer_layers,
        num_decoder_layers=config.num_decoder_layers,
        embedding_dim=config.embedding_dim,
        mlp_size=config.mlp_size,
        num_heads=config.num_heads,
        attn_dropout=config.attn_dropout,
        mlp_dropout=config.mlp_dropout,
        embedding_dropout=config.embedding_dropout,
        phase=config.phase,
        projection_head_mode=config.projection_head_mode,
        mask_ratio=config.mask_ratio,
        num_classes=config.num_classes,
        norm_pix=config.norm_pix,
    ).to(config.device)

    pretrain_data = dataloaders.get_dataloader(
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

    param_groups = train_utils.build_adamw_param_groups(model, weight_decay=config.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=config.learning_rate)

    total_steps = max(1, config.epoch * len(pretrain_data))
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = train_utils.build_cosine_warmup_scheduler(
        optimizer, total_steps=total_steps, warmup_steps=warmup_steps
    )
    visualizer = visualization.MIMVisualizer()

    all_losses = []
    all_steps = []
    current_step = 0
    start_epoch = 0

    resume_path = config.checkpoint_path
    if config.resume_training and not resume_path:
        resume_path = train_utils.find_latest_checkpoint("checkpoints", "checkpoint_spatial_pretraining")

    if config.resume_training and resume_path and os.path.exists(resume_path):
        start_epoch, current_step, _, metadata = checkpointing.load_checkpoint_with_state(
            model,
            optimizer,
            scaler,
            resume_path,
            map_location=config.device,
            scheduler=scheduler,
        )
        history = metadata.get("history") or {}
        all_losses = list(history.get("losses", []))
        all_steps = list(history.get("steps", []))
    else:
        print("Starting Training from Scratch")

    model.train()
    for epoch in range(start_epoch, config.epoch):
        start_time = time.time()
        epoch_loss = 0.0
        steps = 0

        for data, _ in tqdm(pretrain_data, desc=f"Epoch {epoch + 1}/{config.epoch}"):
            data = data.to(config.device, non_blocking=(config.device == "cuda"))
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=(config.device == "cuda")):
                reconstructed_patches, loss, mask = model(data)

            train_utils.optimizer_step(
                loss=loss,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                device=config.device,
                max_grad_norm=config.max_grad_norm,
            )
            scheduler.step()

            loss_value = loss.item()
            current_step += 1
            all_losses.append(loss_value)
            all_steps.append(current_step)
            epoch_loss += loss_value
            steps += 1

            if config.vis_every > 0 and current_step % config.vis_every == 0:
                with torch.no_grad():
                    visualizer.visualize_patch_reconstruction(
                        data[:1],
                        reconstructed_patches[:1].float(),
                        mask[:1],
                        current_step,
                        loss_value,
                        patch_size=config.patch_size,
                        norm_pix=config.norm_pix,
                    )
                    visualizer.plot_loss_curve(all_losses, all_steps, current_step)

        epoch_loss = epoch_loss / max(steps, 1)
        end_time = time.time()
        print(
            f"Epoch {epoch + 1}/{config.epoch} | Avg Loss: {epoch_loss:.6f} | "
            f"Time: {end_time - start_time:.2f}s"
        )

        checkpointing.save_checkpoint(
            model,
            optimizer,
            scaler,
            epoch + 1,
            "checkpoints",
            f"checkpoint_spatial_pretraining_epoch_{epoch + 1}.pth",
            loss=epoch_loss,
            accuracy=0,
            step=current_step,
            scheduler=scheduler,
            history={"losses": all_losses, "steps": all_steps},
        )

    model_save_path = f"models/Spatial_Only_More_than_Base_PreTrained_{config.epoch}.pth"
    checkpointing.save_model_bundle(model_save_path, model)
    print(f"Final model weights saved to {model_save_path}")


if __name__ == "__main__":
    main()
