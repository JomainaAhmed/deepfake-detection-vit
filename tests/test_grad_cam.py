import numpy as np
import torch

import grad_cam
import vision_transformer


def _small_finetune_vit():
    return vision_transformer.ViT(
        img_size=32,
        patch_size=8,
        num_transformer_layers=2,
        embedding_dim=32,
        mlp_size=64,
        num_heads=4,
        phase="finetuning",
        num_classes=2,
    )


def test_vit_gradcam_generates_nonzero_spatial_map_and_cleans_hooks():
    model = _small_finetune_vit()
    x = torch.randn(1, 3, 32, 32)

    with grad_cam.ViTGradCAM(model) as explainer:
        cam, logits = explainer.generate_cam_and_logits(x, target_class=0)
        assert logits.shape == (1, 2)
        assert explainer.gradients is not None
        # Spatial patch gradients (indices 0..15) must be non-zero on msa_block.layer_norm
        assert explainer.gradients[:, :-1, :].abs().sum().item() > 0.0
        assert cam.shape == (32, 32)
        assert cam.dtype == np.float32
        assert 0.0 <= cam.min() <= cam.max() <= 1.0

    assert explainer.fwd_hook is None
    assert explainer.bwd_hook is None
    assert len(model.transformer_encoder[-1].msa_block.layer_norm._forward_hooks) == 0
    assert len(model.transformer_encoder[-1].msa_block.layer_norm._backward_hooks) == 0


def test_vit_gradcam_batch_support():
    model = _small_finetune_vit()
    x = torch.randn(3, 3, 32, 32)

    with grad_cam.ViTGradCAM(model) as explainer:
        cam = explainer.generate_cam(x, target_class=1)

    assert cam.shape == (3, 32, 32)
    assert np.all(cam >= 0.0) and np.all(cam <= 1.0)


def test_attention_rollout_generates_normalized_map():
    model = _small_finetune_vit()
    x = torch.randn(1, 3, 32, 32)

    explainer = grad_cam.ViTAttentionRollout(model)
    cam, logits = explainer.generate_cam_and_logits(x, target_class=0)

    assert logits.shape == (1, 2)
    assert cam.shape == (32, 32)
    assert 0.0 <= cam.min() <= cam.max() <= 1.0
    assert cam.max() > 0.0
