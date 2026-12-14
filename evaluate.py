import argparse
import json
import os
import torch
import torchvision

import checkpointing
import dataloaders
import fine_tuning
import vision_transformer


def _build_eval_model(saved_config: dict, num_classes: int, args) -> torch.nn.Module:
    cfg = saved_config or {}
    if cfg.get("arch") == "torchvision_vit_b_16":
        model = torchvision.models.vit_b_16(weights=None)
        model.heads.head = torch.nn.Linear(model.hidden_dim, num_classes)
        return model

    return vision_transformer.ViT(
        img_size=cfg.get("img_size", args.img_size),
        in_channels=cfg.get("in_channels", 3),
        patch_size=cfg.get("patch_size", args.patch_size),
        num_transformer_layers=cfg.get("num_transformer_layers", args.num_layers),
        embedding_dim=cfg.get("embedding_dim", args.embedding_dim),
        mlp_size=cfg.get("mlp_size", args.mlp_size),
        num_heads=cfg.get("num_heads", args.num_heads),
        phase="finetuning",
        num_classes=cfg.get("num_classes", num_classes),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a fine-tuned ViT checkpoint on any ImageFolder dataset (e.g., Celeb-DF, FaceForensics++)."
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to fine-tuned model bundle")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Evaluation directory with class subfolders (e.g., FAKE/ and REAL/)",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4 if torch.cuda.is_available() else 0)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--embedding_dim", type=int, default=896)
    parser.add_argument("--mlp_size", type=int, default=3072)
    parser.add_argument("--num_heads", type=int, default=14)
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--json_out", type=str, default=None, help="Optional path to save evaluation summary JSON")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model weights not found: '{args.model_path}'")
    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"Evaluation dataset directory not found: '{args.data_dir}'")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state_dict, saved_config, saved_class_to_idx = checkpointing.load_model_bundle(
        args.model_path, map_location=device
    )

    cfg = saved_config or {}
    img_size = cfg.get("img_size", args.img_size)
    dataset = torchvision.datasets.ImageFolder(
        args.data_dir, transform=dataloaders.build_eval_transform(img_size=img_size)
    )

    if saved_class_to_idx and dataset.class_to_idx != saved_class_to_idx:
        raise ValueError(
            f"Evaluation dataset class_to_idx {dataset.class_to_idx} does not match "
            f"checkpoint class_to_idx {saved_class_to_idx}."
        )

    num_classes = len(dataset.class_to_idx)
    model = _build_eval_model(cfg, num_classes, args)
    if hasattr(model, "load_state_dict_compat"):
        model.load_state_dict_compat(state_dict, strict=True)
    else:
        model.load_state_dict(state_dict, strict=True)
    model.to(device)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    loss_fn = torch.nn.CrossEntropyLoss()
    avg_loss, accuracy = fine_tuning.comprehensive_evaluation(
        model, loader, loss_fn, device, class_to_idx=dataset.class_to_idx
    )

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_path": args.model_path,
                    "data_dir": args.data_dir,
                    "num_samples": len(dataset),
                    "loss": round(avg_loss, 6),
                    "accuracy": round(accuracy, 6),
                },
                f,
                indent=2,
            )
        print(f"Saved evaluation summary to {args.json_out}")


if __name__ == "__main__":
    main()
