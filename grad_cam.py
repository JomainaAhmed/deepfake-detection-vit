import torch
import torch.nn.functional as F
import math

class ViTGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.fwd_hook = target_layer.register_forward_hook(self.save_activation)
        self.bwd_hook = target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def remove_hooks(self):
        """Remove registered hooks to prevent memory leaks."""
        if hasattr(self, 'fwd_hook') and self.fwd_hook is not None:
            self.fwd_hook.remove()
            self.fwd_hook = None
        if hasattr(self, 'bwd_hook') and self.bwd_hook is not None:
            self.bwd_hook.remove()
            self.bwd_hook = None
            
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()
    
    def generate_cam(self, input_tensor, target_class=None):
        self.model.eval()
        
        if input_tensor.dim() == 3:
            model_input = input_tensor.unsqueeze(0)
            spatial_size = (input_tensor.shape[1], input_tensor.shape[2])
        elif input_tensor.dim() == 4:
            model_input = input_tensor
            spatial_size = (input_tensor.shape[2], input_tensor.shape[3])
        else:
            raise ValueError(f"Expected 3D (C, H, W) or 4D (1, C, H, W) tensor, got {input_tensor.shape}")
        
        with torch.enable_grad():
            output = self.model(model_input)
            
            if target_class is None:
                target_class = output.argmax(dim=1).item()
            self.model.zero_grad()
            output[0, target_class].backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            print("WARNING: No gradients or activations captured!")
            return None
        
        B, N, D = self.activations.shape
        # Average across tokens to get channel importance weights
        weights = self.gradients.mean(dim=1, keepdim=True)  # [B, 1, D]
        cam = torch.matmul(self.activations, weights.transpose(1, 2))  # [B, N, 1]
        cam = F.relu(cam.squeeze(-1))  # [B, N]
        
        # In this ViT architecture, image patches are at indices 0..N-2, and the CLS token is at index N-1.
        num_patches = N - 1
        H_patches = W_patches = int(math.sqrt(num_patches))
        
        # Take the spatial patches (0 to num_patches-1), excluding the CLS token at the end
        cam_patches = cam[:, :num_patches]
        
        cam_spatial = cam_patches.reshape(B, H_patches, W_patches)
        
        cam_upsampled = F.interpolate(cam_spatial.unsqueeze(1), 
                                      size=spatial_size, 
                                      mode='bilinear', 
                                      align_corners=False)
        
        cam_final = cam_upsampled.squeeze()
        cam_final = cam_final - cam_final.min()
        cam_final = cam_final / (cam_final.max() + 1e-8)
        
        return cam_final.cpu().numpy()
