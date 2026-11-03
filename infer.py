import argparse
import os
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import torch
import torchvision
from torch.amp import autocast

import grad_cam
import vision_transformer

torch.manual_seed(42)

def preprocess_img(img_path, img_size=224):
    """Load and preprocess an input image for ViT inference."""
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Input image not found: {img_path}")
        
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((img_size, img_size)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    img = PIL.Image.open(img_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0)
    
    return input_tensor, img

def save_manipulated_regions(model, image_tensor, target_class, original_image, output_dir="results"):
    """
    Generate and save Grad-CAM visual explanations.
    Properly frees hooks upon completion to avoid memory leaks.
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Target the last transformer encoder MLP layer
    target_layer = model.transformer_encoder[-1].mlp_block.mlp[0]
    gradcam = grad_cam.ViTGradCAM(model, target_layer)
    
    try:
        cam = gradcam.generate_cam(image_tensor, target_class=target_class)
    finally:
        gradcam.remove_hooks()
        
    if cam is None:
        raise RuntimeError("Failed to generate Grad-CAM heatmap.")
    
    def denormalize(tensor):
        tensor = tensor * 0.5 + 0.5
        return tensor.cpu().permute(1, 2, 0).numpy()
    
    class_names = {0: 'FAKE', 1: 'REAL'}
    target_name = class_names.get(target_class, f'Class {target_class}')
    role_description = "Suspicious Manipulated Regions" if target_class == 0 else "Authentic / Real Evidence Regions"
    
    # 1. Original Image
    plt.figure(figsize=(8, 6))
    if isinstance(original_image, PIL.Image.Image):
        plt.imshow(original_image)
    else:
        plt.imshow(denormalize(image_tensor.squeeze(0)))
    plt.title(f'Original Image\nTarget Class: {target_name}')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/original_{timestamp}.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Heatmap Overlay
    plt.figure(figsize=(8, 6))
    if isinstance(original_image, PIL.Image.Image):
        display_img = np.array(original_image.resize((224, 224)))
        plt.imshow(display_img)
    else:
        plt.imshow(denormalize(image_tensor.squeeze(0)))
    plt.imshow(cam, alpha=0.5, cmap='jet')
    plt.title(f'Attention Heatmap - {target_name}\n({role_description})')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/heatmap_overlay_{timestamp}.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Heatmap Only
    plt.figure(figsize=(8, 6))
    plt.imshow(cam, cmap='jet')
    plt.title(f'Heatmap Only ({target_name})')
    plt.axis('off')
    plt.colorbar(label='Attention Intensity')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/heatmap_only_{timestamp}.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Combined 3-panel view
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    if isinstance(original_image, PIL.Image.Image):
        axes[0].imshow(original_image)
    else:
        axes[0].imshow(denormalize(image_tensor.squeeze(0)))
    axes[0].set_title(f'Original ({target_name})')
    axes[0].axis('off')
    
    if isinstance(original_image, PIL.Image.Image):
        display_img = np.array(original_image.resize((224, 224)))
        axes[1].imshow(display_img)
    else:
        axes[1].imshow(denormalize(image_tensor.squeeze(0)))
    axes[1].imshow(cam, alpha=0.5, cmap='jet')
    axes[1].set_title(f'Overlay ({role_description})')
    axes[1].axis('off')
    
    im = axes[2].imshow(cam, cmap='jet')
    axes[2].set_title('Attention Heatmap')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    combined_path = f'{output_dir}/combined_{timestamp}.png'
    plt.savefig(combined_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to '{output_dir}/':")
    print(f"  - original_{timestamp}.png")
    print(f"  - heatmap_overlay_{timestamp}.png") 
    print(f"  - heatmap_only_{timestamp}.png")
    print(f"  - combined_{timestamp}.png")
    
    return cam, combined_path

def predict_and_save(model, image_path, device=None, explain_class=None):
    """
    Run model prediction and generate explainability maps.
    explain_class: 0 to explain FAKE features, 1 to explain REAL features, or None for predicted class.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    input_tensor, original_image = preprocess_img(image_path)
    input_tensor = input_tensor.to(device)
    model.to(device)
    model.eval()
    
    with torch.no_grad():
        with autocast(device_type=device if device == 'cuda' else 'cpu', enabled=(device == 'cuda')):
            outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(outputs, dim=1).item()
        confidence = probabilities[0, predicted_class].item()
        
    class_names = {0: 'FAKE', 1: 'REAL'}
    prediction = class_names[predicted_class]
    
    print(f"\n--- Prediction Results ---")
    print(f"Image: {image_path}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"FAKE probability (Class 0): {probabilities[0, 0].item():.4f}")
    print(f"REAL probability (Class 1): {probabilities[0, 1].item():.4f}")
    
    target_class_for_cam = predicted_class if explain_class is None else explain_class
    cam, output_path = save_manipulated_regions(model, input_tensor, target_class_for_cam, original_image)
    
    return prediction, confidence, probabilities, cam, output_path

def main():
    parser = argparse.ArgumentParser(description="Inference and Grad-CAM for DeepFake Detection ViT")
    parser.add_argument("--image", type=str, default="example_images/real.jpg", help="Path to input image")
    parser.add_argument("--model_path", type=str, default="models/More_than_Base_Finetuned_15_Last_4.pt", help="Path to model weights")
    parser.add_argument("--embedding_dim", type=int, default=896, help="Transformer embedding dimension")
    parser.add_argument("--num_heads", type=int, default=14, help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=12, help="Number of transformer layers")
    parser.add_argument("--explain_fake", action="store_true", help="Always explain FAKE class (0) regardless of prediction")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    if not os.path.exists(args.model_path):
        print(f"Error: Model weights not found at '{args.model_path}'.")
        print("Please train the model using 'python fine_tuning.py' or provide valid weights via --model_path.")
        return

    if not os.path.exists(args.image):
        print(f"Error: Input image not found at '{args.image}'.")
        print("Please provide a valid image path via --image.")
        return

    model = vision_transformer.ViT(
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_transformer_layers=args.num_layers,
        phase='finetuning',
        num_classes=2
    )

    state_dict = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    explain_class = 0 if args.explain_fake else None
    predict_and_save(model, args.image, device=device, explain_class=explain_class)

if __name__ == '__main__':
    main()
