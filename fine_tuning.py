import os
import time
import torch
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

import checkpointing
import dataloaders
import vision_transformer

torch.manual_seed(42)

class Config:
    def __init__(self):
        self.batch_size = 64
        self.epoch = 15
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.num_workers = 4 if torch.cuda.is_available() else 0
        self.persistent_workers = True if self.num_workers > 0 else False
        self.prefetch_factor = 2 if self.num_workers > 0 else None
        self.pin_memory = True if torch.cuda.is_available() else False
        self.data_dir = "data"
        
        self.img_size = 224
        self.in_channels = 3
        self.patch_size = 16
        self.num_transformer_layers = 12
        self.embedding_dim = 896
        self.mlp_size = 3072
        self.num_heads = 14
        self.attn_dropout = 0
        self.mlp_dropout = 0.1
        self.embedding_dropout = 0.1
        self.phase = "finetuning"
        self.projection_head_mode = "linear"
        self.mask_ratio = 0.75
        self.num_classes = 2
        self.norm_pix = False
        self.unfreezed_transformer_layers = 4
        self.learning_rate = 0.00001
        self.resume_training = False
        self.checkpoint_path = f"checkpoints/checkpoint_finetuning_epoch_{self.epoch}_last_{self.unfreezed_transformer_layers}.pth"
        self.pretrained_model_state_dict = 'Spatial_Only_More_than_Base_PreTrained_4.pth'

def comprehensive_evaluation(model, test_loader, loss_fn, device):
    """Single-pass comprehensive test evaluation for metrics, loss, and ROC-AUC"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    total_samples = 0
    correct = 0
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Evaluating Test Set'):
            images, labels = images.to(device), labels.to(device)
            with autocast(device_type=device if device == 'cuda' else 'cpu', enabled=(device == 'cuda')):
                outputs = model(images)
                loss = loss_fn(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
            
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    avg_loss = total_loss / max(total_samples, 1)
    accuracy = correct / max(total_samples, 1)
    
    print("\n--- Test Evaluation Results ---")
    print(f"Test Loss: {avg_loss:.6f} | Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report (0: FAKE, 1: REAL):")
    print(classification_report(all_labels, all_preds, target_names=['FAKE', 'REAL'], digits=4))
    
    try:
        # Probability of class 1 (REAL)
        roc_real = roc_auc_score(all_labels, [p[1] for p in all_probs])
        # Probability of class 0 (FAKE) - standard deepfake detection metric
        roc_fake = roc_auc_score([1 - y for y in all_labels], [p[0] for p in all_probs])
        print(f"ROC-AUC (Fake Detection): {roc_fake:.4f}")
        print(f"ROC-AUC (Real Detection): {roc_real:.4f}")
    except ValueError as e:
        print(f"Warning: Could not compute ROC-AUC (single class present in test set): {e}")
        
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(cm)
    
    return avg_loss, accuracy

def main():
    config = Config()
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    scaler = GradScaler(enabled=(config.device == 'cuda'))

    VisionTransformer = vision_transformer.ViT(
        batch_size=config.batch_size,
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
        num_classes=config.num_classes,
        norm_pix=config.norm_pix
    )

    train_data, val_data, test_data = dataloaders.get_dataloader(
        phase=config.phase,
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor,
        persistent_workers=config.persistent_workers
    )

    optimizer = torch.optim.AdamW(VisionTransformer.parameters(), lr=config.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()

    VisionTransformer.to(config.device)
    
    # Load pretrained weights if available
    pretrained_path = os.path.join("models", config.pretrained_model_state_dict)
    if os.path.exists(pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path}...")
        pretrained_state_dict = torch.load(pretrained_path, map_location=config.device)
        current_state_dict = VisionTransformer.state_dict()
        filtered_state_dict = {}

        for k, v in pretrained_state_dict.items():
            if k in current_state_dict and current_state_dict[k].shape == v.shape:
                filtered_state_dict[k] = v
                
        # Adapt pretraining position embeddings to finetuning by appending class token embedding
        if 'patch_and_embed.position_embed' in pretrained_state_dict:
            class_embedding = torch.randn(1, 1, config.embedding_dim, device=config.device) * 0.02
            pretrained_pos = pretrained_state_dict['patch_and_embed.position_embed'].to(config.device)
            filtered_state_dict['patch_and_embed.position_embed'] = torch.cat((pretrained_pos, class_embedding), dim=1)
            
        VisionTransformer.load_state_dict(filtered_state_dict, strict=False)
        print("Pretrained weights successfully loaded.")
    else:
        print(f"Pretrained weights not found at '{pretrained_path}'. Initializing from scratch.")

    # Freeze early layers for transfer learning
    for i, block in enumerate(VisionTransformer.transformer_encoder):
        if i < config.num_transformer_layers - config.unfreezed_transformer_layers:
            for param in block.parameters():
                param.requires_grad = False
        else:
            for param in block.parameters():
                param.requires_grad = True

    all_losses = []
    all_steps = []
    current_step = 0
    start_epoch = 0

    if config.resume_training and os.path.exists(config.checkpoint_path):
        print(f"Loading checkpoint from {config.checkpoint_path}...")
        start_epoch, current_step, _, VisionTransformer, optimizer, scaler = checkpointing.load_checkpoint(
            VisionTransformer, optimizer, scaler, config.checkpoint_path, map_location=config.device
        )
        print(f"Resuming from epoch {start_epoch + 1}")
    else:
        print("Starting fine-tuning from epoch 1")
        
    for epoch in range(start_epoch, config.epoch):
        start_time = time.time()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        VisionTransformer.train()
        for train_img, train_labels in tqdm(train_data, desc=f"Epoch {epoch+1}/{config.epoch} [Train]"):
            train_img, train_labels = train_img.to(config.device), train_labels.to(config.device)
            optimizer.zero_grad()
            
            with autocast(device_type=config.device if config.device == 'cuda' else 'cpu', enabled=(config.device == 'cuda')):
                train_preds = VisionTransformer(train_img)
                loss = loss_fn(train_preds, train_labels)
                    
            if config.device == 'cuda':
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            loss_value = loss.item()
            train_loss += loss_value * train_img.size(0)
            
            _, preds = torch.max(train_preds, dim=1)
            train_correct += (preds == train_labels).sum().item()
            train_total += train_labels.size(0)
            
            current_step += 1
            all_losses.append(loss_value)
            all_steps.append(current_step)
        
        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        VisionTransformer.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for val_img, val_labels in tqdm(val_data, desc=f"Epoch {epoch+1}/{config.epoch} [Val]"):
                val_img, val_labels = val_img.to(config.device), val_labels.to(config.device)
                
                with autocast(device_type=config.device if config.device == 'cuda' else 'cpu', enabled=(config.device == 'cuda')):
                    val_preds = VisionTransformer(val_img)
                    loss = loss_fn(val_preds, val_labels)
                    val_loss += loss.item() * val_img.size(0)
                    
                _, val_pred = torch.max(val_preds, dim=1)
                val_correct += (val_pred == val_labels).sum().item()
                val_total += val_labels.size(0)
        
        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        
        end_time = time.time()
        
        print(f"Epoch {epoch+1}/{config.epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Time: {end_time-start_time:.2f}s")
        
        checkpointing.save_checkpoint(
            VisionTransformer, 
            optimizer, 
            scaler,
            epoch + 1,
            "checkpoints", 
            f'checkpoint_finetuning_epoch_{epoch+1}_last_{config.unfreezed_transformer_layers}.pth',
            loss=val_loss,
            accuracy=val_acc,
            step=current_step
        )

    final_model_path = f"models/More_than_Base_Finetuned_{config.epoch}_Last_{config.unfreezed_transformer_layers}.pt"
    torch.save(VisionTransformer.state_dict(), final_model_path)
    print(f"Saved final fine-tuned model to {final_model_path}")

    # Final single-pass comprehensive evaluation on Test split
    comprehensive_evaluation(VisionTransformer, test_data, loss_fn, config.device)

if __name__ == '__main__':
    main()
