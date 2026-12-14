import os
import sys
import pytest
import torch

import checkpointing
import evaluate
import fine_tuning
import vision_transformer


def _small_vit(phase: str):
    return vision_transformer.ViT(
        img_size=32,
        patch_size=8,
        num_transformer_layers=4,
        num_decoder_layers=1,
        embedding_dim=32,
        mlp_size=64,
        num_heads=4,
        phase=phase,
        num_classes=2,
    )


def test_freeze_early_blocks_and_eval_mode():
    model = _small_vit("finetuning")
    fine_tuning._freeze_early_blocks(model, unfreezed_layers=2)
    fine_tuning._set_training_mode(model, unfreezed_layers=2)

    for idx, block in enumerate(model.transformer_encoder):
        expected_trainable = idx >= 2
        assert all(p.requires_grad is expected_trainable for p in block.parameters())
        assert block.training is expected_trainable

    assert model.classifier_head.training is True


def test_load_pretrained_weights_adapts_pos_embed(tmp_path):
    pretrain_model = _small_vit("pretraining")
    bundle_path = str(tmp_path / "pretrained.pth")
    checkpointing.save_model_bundle(bundle_path, pretrain_model)

    finetune_model = _small_vit("finetuning")
    fine_tuning._load_pretrained_weights(finetune_model, bundle_path, device="cpu")

    # 16 patches (4x4) in pretraining -> 17 tokens (16 patches + CLS) in finetuning
    assert finetune_model.patch_and_embed.position_embed.shape == (1, 17, 32)
    assert torch.allclose(
        finetune_model.patch_and_embed.position_embed[:, :16, :],
        pretrain_model.patch_and_embed.position_embed,
    )
    assert torch.allclose(
        finetune_model.transformer_encoder[0].state_dict()["msa_block.layer_norm.weight"],
        pretrain_model.transformer_encoder[0].state_dict()["msa_block.layer_norm.weight"],
    )


def test_load_pretrained_weights_raises_when_encoder_missing(tmp_path):
    bad_path = str(tmp_path / "bad_pretrained.pth")
    torch.save({"unrelated_key": torch.zeros(1)}, bad_path)

    finetune_model = _small_vit("finetuning")
    with pytest.raises(RuntimeError, match="Encoder weights failed to load"):
        fine_tuning._load_pretrained_weights(finetune_model, bad_path, device="cpu")


def test_finetuning_main_raises_when_pretrained_missing(tmp_path, monkeypatch):
    for split in ("Train", "Validation", "Test"):
        for cls in ("FAKE", "REAL"):
            folder = tmp_path / "finetuning" / split / cls
            os.makedirs(folder, exist_ok=True)
            from PIL import Image

            Image.new("RGB", (32, 32)).save(folder / "vid1_001.png")

    missing_weights = str(tmp_path / "does_not_exist.pth")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fine_tuning.py",
            "--data_dir",
            str(tmp_path),
            "--pretrained_path",
            missing_weights,
            "--epochs",
            "1",
            "--batch_size",
            "1",
            "--num_workers",
            "0",
        ],
    )
    with pytest.raises(FileNotFoundError, match="Pretrained weights not found"):
        fine_tuning.main()


def test_parse_args_scratch_unfreezes_all_layers(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["fine_tuning.py", "--init_mode", "scratch"])
    cfg = fine_tuning.parse_args(fine_tuning.Config())
    assert cfg.init_mode == "scratch"
    assert cfg.unfreezed_transformer_layers == cfg.num_transformer_layers


def test_evaluate_builds_custom_vit_from_saved_config():
    model = evaluate._build_eval_model(
        {
            "img_size": 32,
            "patch_size": 8,
            "num_transformer_layers": 2,
            "embedding_dim": 32,
            "mlp_size": 64,
            "num_heads": 4,
            "num_classes": 2,
        },
        num_classes=2,
        args=type("Args", (), {"img_size": 224, "patch_size": 16, "embedding_dim": 896, "mlp_size": 3072, "num_heads": 14, "num_layers": 12})(),
    )
    assert isinstance(model, vision_transformer.ViT)
    assert model(torch.randn(1, 3, 32, 32)).shape == (1, 2)
