import torch
import os

def save_checkpoint(model, optimizer, scaler, epoch, save_dir, filename, loss=None, accuracy=None, step=0):
    """Save complete training checkpoint with GradScaler and RNG states"""
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'loss': loss,
        'accuracy': accuracy,
        'rng_state': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint['cuda_rng_state'] = torch.cuda.get_rng_state_all()
    
    filepath = os.path.join(save_dir, filename)
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")

def load_checkpoint(model, optimizer, scaler, checkpoint_path, map_location=None):
    """Load complete training checkpoint with device mapping support"""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return 0, 0, None, model, optimizer, scaler
    
    if map_location is None:
        map_location = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scaler is not None and checkpoint.get('scaler_state_dict') is not None:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        print("GradScaler state loaded")
    elif scaler is not None:
        print("Warning: No GradScaler state found in checkpoint")

    if 'rng_state' in checkpoint:
        torch.set_rng_state(checkpoint['rng_state'])
    if torch.cuda.is_available() and 'cuda_rng_state' in checkpoint:
        try:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])
        except Exception as e:
            print(f"Warning: Could not restore CUDA RNG state: {e}")
    
    epoch = checkpoint.get('epoch', 0)
    step = checkpoint.get('step', 0)
    loss = checkpoint.get('loss', None)
    
    print(f"Checkpoint successfully loaded from epoch {epoch}, step {step}")
    return epoch, step, loss, model, optimizer, scaler
