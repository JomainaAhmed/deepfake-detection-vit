import pytest
import torch

import vision_transformer


def test_vit_pretraining_forward_and_gradients():
    model = vision_transformer.ViT(
        img_size=32,
        patch_size=8,
        num_transformer_layers=2,
        num_decoder_layers=1,
        embedding_dim=32,
        mlp_size=64,
        num_heads=4,
        phase="pretraining",
        mask_ratio=0.75,
        norm_pix=False,
    )
    x = torch.randn(2, 3, 32, 32)
    pred, loss, mask = model(x)

    assert pred.shape == (2, 16, 3 * 8 * 8)
    assert mask.shape == (2, 16)
    assert torch.all((mask == 0) | (mask == 1))
    assert mask.sum(dim=1).tolist() == [12.0, 12.0]
    assert torch.isfinite(loss)

    loss.backward()
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_vit_pretraining_conv_head_and_norm_pix():
    model = vision_transformer.ViT(
        img_size=32,
        patch_size=8,
        num_transformer_layers=2,
        num_decoder_layers=1,
        embedding_dim=32,
        mlp_size=64,
        num_heads=4,
        phase="pretraining",
        projection_head_mode="conv",
        norm_pix=True,
    )
    x = torch.randn(2, 3, 32, 32)
    pred, loss, _ = model(x)
    assert pred.shape == (2, 16, 3 * 8 * 8)
    assert torch.isfinite(loss)


def test_vit_finetuning_forward_and_phase_clean_params():
    model = vision_transformer.ViT(
        img_size=32,
        patch_size=8,
        num_transformer_layers=2,
        embedding_dim=32,
        mlp_size=64,
        num_heads=4,
        phase="finetuning",
        num_classes=2,
    )
    assert model.mask_token is None
    assert model.projection_head is None
    assert model.transformer_decoder is None

    x = torch.randn(2, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (2, 2)

    logits.sum().backward()
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_random_masking_and_restore_invariant():
    model = vision_transformer.ViT(
        img_size=32,
        patch_size=8,
        num_transformer_layers=1,
        num_decoder_layers=1,
        embedding_dim=16,
        mlp_size=32,
        num_heads=2,
        phase="pretraining",
        mask_ratio=0.5,
    )
    tokens = torch.arange(2 * 16 * 16, dtype=torch.float32).reshape(2, 16, 16)
    kept, mask, ids_restore = model.random_masking(tokens)
    restored = model.restore_mask(kept, model.mask_token, ids_restore)

    assert kept.shape == (2, 8, 16)
    assert restored.shape == (2, 16, 16)
    unmasked_positions = mask == 0
    assert torch.allclose(restored[unmasked_positions], tokens[unmasked_positions])


def test_legacy_state_dict_compat_strips_unused_keys():
    model = vision_transformer.ViT(
        img_size=32,
        patch_size=8,
        num_transformer_layers=1,
        embedding_dim=16,
        mlp_size=32,
        num_heads=2,
        phase="finetuning",
        num_classes=2,
    )
    legacy_sd = dict(model.state_dict())
    legacy_sd["mask_token"] = torch.zeros(1, 1, 16)
    model.load_state_dict_compat(legacy_sd, strict=True)


def test_invalid_hyperparameters_raise():
    with pytest.raises(ValueError, match="divisible by patch_size"):
        vision_transformer.ViT(img_size=30, patch_size=8)

    with pytest.raises(ValueError, match="divisible by num_heads"):
        vision_transformer.ViT(img_size=32, patch_size=8, embedding_dim=30, num_heads=4)

    with pytest.raises(ValueError, match="mask_ratio"):
        vision_transformer.ViT(img_size=32, patch_size=8, embedding_dim=32, num_heads=4, mask_ratio=1.0)
