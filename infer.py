import argparse
from datetime import datetime
import json
import os
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import torch
from torch.amp import autocast

import checkpointing
import dataloaders
import grad_cam
import vision_transformer


IMAGE_EXTENSIONS = dataloaders.IMAGE_EXTENSIONS


def preprocess_img(img_path: str, img_size: int = 224) -> Tuple[torch.Tensor, PIL.Image.Image]:
    """Load and preprocess an input image using the exact eval/validation transform."""
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Input image not found: {img_path}")

    transform = dataloaders.build_eval_transform(img_size=img_size)
    with PIL.Image.open(img_path) as img:
        rgb_img = img.convert("RGB")
        input_tensor = transform(rgb_img).unsqueeze(0)
        return input_tensor, rgb_img.copy()


def _resolve_class_names(class_to_idx: Optional[Dict[str, int]], num_classes: int) -> Dict[int, str]:
    if class_to_idx:
        return {idx: name for name, idx in class_to_idx.items()}
    if num_classes == 2:
        return {0: "FAKE", 1: "REAL"}
    return {i: f"Class {i}" for i in range(num_classes)}


def _compute_cam_and_logits(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_class: Optional[int],
    cam_method: str = "grad_cam",
) -> Tuple[np.ndarray, torch.Tensor]:
    if cam_method == "attention_rollout":
        explainer = grad_cam.ViTAttentionRollout(model)
        cam, logits = explainer.generate_cam_and_logits(image_tensor, target_class=target_class)
    elif cam_method == "grad_cam":
        target_layer = model.transformer_encoder[-1].msa_block.layer_norm
        with grad_cam.ViTGradCAM(model, target_layer) as explainer:
            cam, logits = explainer.generate_cam_and_logits(image_tensor, target_class=target_class)
    else:
        raise ValueError(f"Unsupported cam_method '{cam_method}'. Expected 'grad_cam' or 'attention_rollout'.")

    if cam is None:
        raise RuntimeError("Failed to generate explainability heatmap.")
    return cam, logits


def save_explainability_panels(
    cam: np.ndarray,
    image_tensor: torch.Tensor,
    target_class: int,
    original_image: PIL.Image.Image,
    output_dir: str = "results",
    prefix: str = "",
    class_names: Optional[Dict[int, str]] = None,
    img_size: int = 224,
) -> str:
    """Save original, overlay, heatmap-only, and combined 3-panel explainability plots."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = f"{prefix}_{timestamp}" if prefix else timestamp

    def denormalize(tensor: torch.Tensor) -> np.ndarray:
        t = (tensor.detach().cpu() * 0.5 + 0.5).clamp(0.0, 1.0)
        return t.permute(1, 2, 0).numpy()

    resolved_names = class_names or {0: "FAKE", 1: "REAL"}
    target_name = resolved_names.get(target_class, f"Class {target_class}")
    role_description = (
        "Suspicious Manipulated Regions"
        if target_name.upper() == "FAKE"
        else f"{target_name} Evidence Regions"
    )

    display_tensor_img = denormalize(image_tensor.squeeze(0))
    if isinstance(original_image, PIL.Image.Image):
        resized_orig = np.array(original_image.resize((img_size, img_size)))
    else:
        resized_orig = display_tensor_img

    # 1. Original Image
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(original_image if isinstance(original_image, PIL.Image.Image) else display_tensor_img)
    ax.set_title(f"Original Image\nTarget Class: {target_name}")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"original_{tag}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Heatmap Overlay
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(display_tensor_img)
    ax.imshow(cam, alpha=0.5, cmap="jet")
    ax.set_title(f"Attention Heatmap - {target_name}\n({role_description})")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"heatmap_overlay_{tag}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Heatmap Only
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cam, cmap="jet")
    ax.set_title(f"Heatmap Only ({target_name})")
    ax.axis("off")
    fig.colorbar(im, ax=ax, label="Attention Intensity")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"heatmap_only_{tag}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Combined 3-panel view
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(resized_orig)
    axes[0].set_title(f"Original ({target_name})")
    axes[0].axis("off")

    axes[1].imshow(display_tensor_img)
    axes[1].imshow(cam, alpha=0.5, cmap="jet")
    axes[1].set_title(f"Overlay ({role_description})")
    axes[1].axis("off")

    im = axes[2].imshow(cam, cmap="jet")
    axes[2].set_title("Attention Heatmap")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    combined_path = os.path.join(output_dir, f"combined_{tag}.png")
    fig.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Visualizations saved to '{output_dir}/':")
    print(f"  - original_{tag}.png")
    print(f"  - heatmap_overlay_{tag}.png")
    print(f"  - heatmap_only_{tag}.png")
    print(f"  - combined_{tag}.png")

    return combined_path


def save_manipulated_regions(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_class: int,
    original_image: PIL.Image.Image,
    output_dir: str = "results",
    cam_method: str = "grad_cam",
    prefix: str = "",
    class_names: Optional[Dict[int, str]] = None,
) -> Tuple[np.ndarray, str]:
    """Generate and save explainability visual maps for a preprocessed image tensor."""
    cam, _ = _compute_cam_and_logits(
        model, image_tensor, target_class=target_class, cam_method=cam_method
    )
    img_size = int(image_tensor.shape[-1])
    combined_path = save_explainability_panels(
        cam=cam,
        image_tensor=image_tensor,
        target_class=target_class,
        original_image=original_image,
        output_dir=output_dir,
        prefix=prefix,
        class_names=class_names,
        img_size=img_size,
    )
    return cam, combined_path


def predict_and_save(
    model: torch.nn.Module,
    image_path: str,
    device: Optional[str] = None,
    explain_class: Optional[int] = None,
    output_dir: str = "results",
    cam_method: str = "grad_cam",
    save_vis: bool = True,
    class_names: Optional[Dict[int, str]] = None,
    img_size: Optional[int] = None,
):
    """Run prediction and optionally generate explainability maps in a single pass."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    resolved_img_size = img_size or getattr(model, "img_size", 224)
    input_tensor, original_image = preprocess_img(image_path, img_size=resolved_img_size)
    input_tensor = input_tensor.to(device)
    model.to(device)
    model.eval()

    if save_vis:
        cam, outputs = _compute_cam_and_logits(
            model, input_tensor, target_class=explain_class, cam_method=cam_method
        )
    else:
        cam = None
        with torch.no_grad():
            with autocast(device_type="cuda", enabled=(device == "cuda")):
                outputs = model(input_tensor)

    probabilities = torch.softmax(outputs.float(), dim=1)
    predicted_class = int(outputs.argmax(dim=1).item())
    confidence = float(probabilities[0, predicted_class].item())

    resolved_names = class_names or _resolve_class_names(None, probabilities.shape[1])
    prediction = resolved_names.get(predicted_class, f"Class {predicted_class}")

    print("\n--- Prediction Results ---")
    print(f"Image: {image_path}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence * 100:.2f}%")
    for idx in sorted(resolved_names):
        print(f"{resolved_names[idx]} probability (Class {idx}): {probabilities[0, idx].item():.4f}")

    output_path = None
    if save_vis and cam is not None:
        target_class_for_cam = predicted_class if explain_class is None else explain_class
        stem = os.path.splitext(os.path.basename(image_path))[0]
        output_path = save_explainability_panels(
            cam=cam,
            image_tensor=input_tensor,
            target_class=target_class_for_cam,
            original_image=original_image,
            output_dir=output_dir,
            prefix=stem,
            class_names=resolved_names,
            img_size=resolved_img_size,
        )

    return prediction, confidence, probabilities, cam, output_path


def _collect_image_paths(target: str) -> List[str]:
    if os.path.isfile(target):
        return [target]
    if os.path.isdir(target):
        return sorted(
            os.path.join(target, fname)
            for fname in os.listdir(target)
            if fname.lower().endswith(IMAGE_EXTENSIONS)
        )
    return []


def main():
    parser = argparse.ArgumentParser(description="Inference and Explainability for DeepFake Detection ViT")
    parser.add_argument("--image", type=str, default="example_images/sample_fake.jpg", help="Image file or directory")
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/More_than_Base_Finetuned_15_Last_4.pt",
        help="Path to model weights",
    )
    parser.add_argument("--output_dir", type=str, default="results", help="Directory for visual outputs")
    parser.add_argument("--img_size", type=int, default=224, help="Input image resolution")
    parser.add_argument("--patch_size", type=int, default=16, help="Patch size")
    parser.add_argument("--embedding_dim", type=int, default=896, help="Transformer embedding dimension")
    parser.add_argument("--mlp_size", type=int, default=3072, help="MLP hidden dimension")
    parser.add_argument("--num_heads", type=int, default=14, help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=12, help="Number of transformer layers")
    parser.add_argument("--num_classes", type=int, default=2, help="Number of output classes")
    parser.add_argument(
        "--cam_method",
        type=str,
        choices=["grad_cam", "attention_rollout"],
        default="grad_cam",
        help="Explainability method",
    )
    parser.add_argument("--explain_fake", action="store_true", help="Always explain FAKE class regardless of prediction")
    parser.add_argument("--no_vis", action="store_true", help="Skip saving Grad-CAM / attention visualizations")
    parser.add_argument("--json_out", type=str, default=None, help="Optional JSON path to save prediction results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if not os.path.exists(args.model_path):
        print(f"Error: Model weights not found at '{args.model_path}'.")
        print("Please train the model using 'python fine_tuning.py' or provide valid weights via --model_path.")
        return

    image_paths = _collect_image_paths(args.image)
    if not image_paths:
        print(f"Error: No valid images found at '{args.image}'.")
        return

    state_dict, saved_config, class_to_idx = checkpointing.load_model_bundle(
        args.model_path, map_location=device
    )

    cfg = saved_config or {}
    img_size = cfg.get("img_size", args.img_size)
    num_classes = cfg.get("num_classes", len(class_to_idx) if class_to_idx else args.num_classes)

    model = vision_transformer.ViT(
        img_size=img_size,
        in_channels=cfg.get("in_channels", 3),
        patch_size=cfg.get("patch_size", args.patch_size),
        num_transformer_layers=cfg.get("num_transformer_layers", args.num_layers),
        embedding_dim=cfg.get("embedding_dim", args.embedding_dim),
        mlp_size=cfg.get("mlp_size", args.mlp_size),
        num_heads=cfg.get("num_heads", args.num_heads),
        phase="finetuning",
        num_classes=num_classes,
    )
    model.load_state_dict_compat(state_dict, strict=True)
    model.to(device)
    model.eval()

    class_names = _resolve_class_names(class_to_idx, num_classes)
    fake_idx = next((idx for idx, name in class_names.items() if name.upper() == "FAKE"), 0)
    explain_class = fake_idx if args.explain_fake else None

    results_summary = []
    for image_path in image_paths:
        prediction, confidence, probabilities, _, output_path = predict_and_save(
            model,
            image_path,
            device=device,
            explain_class=explain_class,
            output_dir=args.output_dir,
            cam_method=args.cam_method,
            save_vis=not args.no_vis,
            class_names=class_names,
            img_size=img_size,
        )
        results_summary.append(
            {
                "image": image_path,
                "prediction": prediction,
                "confidence": round(confidence, 6),
                "probabilities": {
                    class_names[i]: round(float(probabilities[0, i].item()), 6)
                    for i in sorted(class_names)
                },
                "visualization": output_path,
            }
        )

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results_summary, f, indent=2)
        print(f"Saved JSON predictions to {args.json_out}")


if __name__ == "__main__":
    main()
