import os
import PIL.Image
import pytest
import torch

import checkpointing
import dataloaders
import infer
import train_utils
import vision_transformer
import visualization


def _create_dummy_image(path: str, size=(40, 30), color=(120, 80, 200)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PIL.Image.new("RGB", size, color=color).save(path)


def test_checkpoint_round_trip(tmp_path):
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
    groups = train_utils.build_adamw_param_groups(model, weight_decay=0.05)
    optimizer = torch.optim.AdamW(groups, lr=1e-3)
    scheduler = train_utils.build_cosine_warmup_scheduler(optimizer, total_steps=10, warmup_steps=2)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    x = torch.randn(2, 3, 32, 32)
    loss = model(x).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()

    ckpt_dir = str(tmp_path / "checkpoints")
    ckpt_path = checkpointing.save_checkpoint(
        model,
        optimizer,
        scaler,
        epoch=3,
        save_dir=ckpt_dir,
        filename="ckpt_epoch_3.pth",
        loss=0.42,
        accuracy=0.85,
        step=12,
        scheduler=scheduler,
        best_metric=0.40,
        history={"losses": [0.5, 0.42], "steps": [1, 2]},
        class_to_idx={"FAKE": 0, "REAL": 1},
    )

    reloaded = vision_transformer.ViT(
        img_size=32,
        patch_size=8,
        num_transformer_layers=2,
        embedding_dim=32,
        mlp_size=64,
        num_heads=4,
        phase="finetuning",
        num_classes=2,
    )
    opt2 = torch.optim.AdamW(train_utils.build_adamw_param_groups(reloaded, 0.05), lr=1e-3)
    sched2 = train_utils.build_cosine_warmup_scheduler(opt2, total_steps=10, warmup_steps=2)
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)

    epoch, step, loaded_loss, meta = checkpointing.load_checkpoint_with_state(
        reloaded, opt2, scaler2, ckpt_path, map_location="cpu", scheduler=sched2
    )
    assert epoch == 3
    assert step == 12
    assert loaded_loss == pytest.approx(0.42)
    assert meta["best_metric"] == pytest.approx(0.40)
    assert meta["class_to_idx"] == {"FAKE": 0, "REAL": 1}
    assert meta["history"] == {"losses": [0.5, 0.42], "steps": [1, 2]}
    for k, v in model.state_dict().items():
        assert torch.allclose(v, reloaded.state_dict()[k])


def test_model_bundle_and_legacy_state_dict_loading(tmp_path):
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
    bundle_path = str(tmp_path / "bundle.pt")
    checkpointing.save_model_bundle(bundle_path, model, class_to_idx={"FAKE": 0, "REAL": 1})
    sd, cfg, mapping = checkpointing.load_model_bundle(bundle_path, map_location="cpu")
    assert cfg["img_size"] == 32
    assert mapping == {"FAKE": 0, "REAL": 1}
    assert "classifier_head.1.weight" in sd

    raw_path = str(tmp_path / "raw.pt")
    torch.save(model.state_dict(), raw_path)
    sd_raw, cfg_raw, map_raw = checkpointing.load_model_bundle(raw_path, map_location="cpu")
    assert cfg_raw is None
    assert map_raw is None
    assert set(sd_raw.keys()) == set(model.state_dict().keys())


def test_dataloaders_finetuning_and_preprocessing_alignment(tmp_path):
    for split in ("Train", "Validation", "Test"):
        for cls in ("FAKE", "REAL"):
            _create_dummy_image(str(tmp_path / "finetuning" / split / cls / "img1.png"))

    train_loader, val_loader, test_loader = dataloaders.get_dataloader(
        phase="finetuning",
        data_dir=str(tmp_path),
        batch_size=2,
        num_workers=0,
        img_size=32,
        seed=42,
    )
    assert train_loader.dataset.class_to_idx == {"FAKE": 0, "REAL": 1}
    assert len(val_loader.dataset) == 2
    assert len(test_loader.dataset) == 2

    val_tensor, _ = val_loader.dataset[0]
    infer_tensor, _ = infer.preprocess_img(
        str(tmp_path / "finetuning" / "Validation" / "FAKE" / "img1.png"), img_size=32
    )
    assert torch.allclose(val_tensor, infer_tensor.squeeze(0))


def test_dataloaders_rejects_mismatched_class_mapping(tmp_path):
    _create_dummy_image(str(tmp_path / "finetuning" / "Train" / "FAKE" / "a.png"))
    _create_dummy_image(str(tmp_path / "finetuning" / "Train" / "REAL" / "b.png"))
    _create_dummy_image(str(tmp_path / "finetuning" / "Validation" / "OTHER" / "a.png"))
    _create_dummy_image(str(tmp_path / "finetuning" / "Validation" / "REAL" / "b.png"))
    _create_dummy_image(str(tmp_path / "finetuning" / "Test" / "FAKE" / "a.png"))
    _create_dummy_image(str(tmp_path / "finetuning" / "Test" / "REAL" / "b.png"))

    with pytest.raises(ValueError, match="does not match"):
        dataloaders.get_dataloader(phase="finetuning", data_dir=str(tmp_path), num_workers=0)


def test_mim_visualizer_creates_outputs(tmp_path):
    vis = visualization.MIMVisualizer(save_dir=str(tmp_path / "vis"))
    orig = torch.randn(1, 3, 32, 32)
    recon = torch.randn(1, 16, 3 * 8 * 8)
    mask = torch.randint(0, 2, (1, 16)).float()

    recon_path = vis.visualize_patch_reconstruction(
        orig, recon, mask, step=10, loss_value=0.123, patch_size=8, norm_pix=True
    )
    loss_path = vis.plot_loss_curve([0.5, 0.25], [1, 2], step=10)
    assert os.path.exists(recon_path)
    assert os.path.exists(loss_path)


def test_infer_predict_and_save_end_to_end(tmp_path):
    img_path = str(tmp_path / "sample.png")
    _create_dummy_image(img_path, size=(48, 48))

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
    out_dir = str(tmp_path / "results")
    pred, conf, probs, cam, out_path = infer.predict_and_save(
        model, img_path, device="cpu", output_dir=out_dir, img_size=32
    )
    assert pred in ("FAKE", "REAL")
    assert 0.0 <= conf <= 1.0
    assert probs.shape == (1, 2)
    assert cam.shape == (32, 32)
    assert os.path.exists(out_path)


def test_find_latest_checkpoint(tmp_path):
    (tmp_path / "checkpoint_finetuning_epoch_2_last_4.pth").write_text("")
    (tmp_path / "checkpoint_finetuning_epoch_10_last_4.pth").write_text("")
    latest = train_utils.find_latest_checkpoint(str(tmp_path), "checkpoint_finetuning")
    assert latest.endswith("checkpoint_finetuning_epoch_10_last_4.pth")
