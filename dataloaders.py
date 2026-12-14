import os
import random
from typing import Callable, Optional, Tuple
import numpy as np
import PIL.Image
import torch
import torchvision


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def build_pretrain_transform(img_size: int = 224) -> torchvision.transforms.Compose:
    resize_size = int(round(img_size * 256 / 224))
    return torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(resize_size),
            torchvision.transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
            ),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def build_finetune_train_transform(img_size: int = 224) -> torchvision.transforms.Compose:
    resize_size = int(round(img_size * 256 / 224))
    return torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(resize_size),
            torchvision.transforms.RandomCrop(img_size),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            ),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def build_eval_transform(img_size: int = 224) -> torchvision.transforms.Compose:
    """Aspect-ratio-preserving Resize + CenterCrop shared by validation, test, and inference."""
    resize_size = int(round(img_size * 256 / 224))
    return torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(resize_size),
            torchvision.transforms.CenterCrop(img_size),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


pretrain_transform = build_pretrain_transform(224)
finetune_train_transform = build_finetune_train_transform(224)
finetune_eval_transform = build_eval_transform(224)


class FlatImageDataset(torch.utils.data.Dataset):
    """Dataset for a flat directory of unlabeled images (used when pretraining without subfolders)."""

    def __init__(self, root: str, transform: Optional[Callable] = None):
        self.root = root
        self.transform = transform
        self.image_paths = sorted(
            os.path.join(dirpath, fname)
            for dirpath, _, filenames in os.walk(root)
            for fname in filenames
            if fname.lower().endswith(IMAGE_EXTENSIONS)
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in '{root}'.")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with PIL.Image.open(self.image_paths[idx]) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            rgb_img = self.transform(rgb_img)
        return rgb_img, 0


def _seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _has_class_subfolders(directory: str) -> bool:
    if not os.path.isdir(directory):
        return False
    return any(
        os.path.isdir(os.path.join(directory, entry)) and not entry.startswith(".")
        for entry in os.listdir(directory)
    )


def _load_pretrain_dataset(pretrain_dir: str, transform: torchvision.transforms.Compose):
    if not os.path.exists(pretrain_dir):
        raise FileNotFoundError(
            f"Pretraining dataset directory not found: '{pretrain_dir}'. "
            f"Please place CelebA or custom images in '{pretrain_dir}'."
        )

    celeba_marker = os.path.join(pretrain_dir, "celeba")
    if os.path.isdir(celeba_marker):
        return torchvision.datasets.CelebA(
            root=pretrain_dir,
            split="train",
            transform=transform,
            download=False,
        )

    if _has_class_subfolders(pretrain_dir):
        try:
            return torchvision.datasets.ImageFolder(pretrain_dir, transform=transform)
        except FileNotFoundError:
            pass

    return FlatImageDataset(pretrain_dir, transform=transform)


def get_dataloader(
    phase: str = "pretraining",
    data_dir: str = "data",
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
    prefetch_factor: Optional[int] = 2,
    persistent_workers: bool = True,
    img_size: int = 224,
    seed: Optional[int] = None,
    drop_last_train: bool = False,
):
    """Create PyTorch DataLoaders for pretraining or fine-tuning."""
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory if torch.cuda.is_available() else False,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor if prefetch_factor is not None else 2
        loader_kwargs["persistent_workers"] = persistent_workers
    else:
        loader_kwargs["persistent_workers"] = False

    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
        loader_kwargs["worker_init_fn"] = _seed_worker
        loader_kwargs["generator"] = generator

    if phase == "pretraining":
        pretrain_dir = os.path.join(data_dir, "pretraining")
        transform = build_pretrain_transform(img_size)
        pretrain_dataset = _load_pretrain_dataset(pretrain_dir, transform)
        return torch.utils.data.DataLoader(
            pretrain_dataset,
            shuffle=True,
            drop_last=drop_last_train,
            **loader_kwargs,
        )

    if phase == "finetuning":
        train_dir = os.path.join(data_dir, "finetuning", "Train")
        val_dir = os.path.join(data_dir, "finetuning", "Validation")
        test_dir = os.path.join(data_dir, "finetuning", "Test")

        for split_name, split_dir in [("Training", train_dir), ("Validation", val_dir), ("Test", test_dir)]:
            if not os.path.exists(split_dir):
                raise FileNotFoundError(f"{split_name} dataset directory not found: '{split_dir}'")

        train_dataset = torchvision.datasets.ImageFolder(
            train_dir, transform=build_finetune_train_transform(img_size)
        )
        eval_tf = build_eval_transform(img_size)
        val_dataset = torchvision.datasets.ImageFolder(val_dir, transform=eval_tf)
        test_dataset = torchvision.datasets.ImageFolder(test_dir, transform=eval_tf)

        if val_dataset.class_to_idx != train_dataset.class_to_idx:
            raise ValueError(
                f"Validation class_to_idx {val_dataset.class_to_idx} does not match "
                f"Training class_to_idx {train_dataset.class_to_idx}."
            )
        if test_dataset.class_to_idx != train_dataset.class_to_idx:
            raise ValueError(
                f"Test class_to_idx {test_dataset.class_to_idx} does not match "
                f"Training class_to_idx {train_dataset.class_to_idx}."
            )

        train_loader = torch.utils.data.DataLoader(
            train_dataset, shuffle=True, drop_last=drop_last_train, **loader_kwargs
        )
        val_loader = torch.utils.data.DataLoader(val_dataset, shuffle=False, **loader_kwargs)
        test_loader = torch.utils.data.DataLoader(test_dataset, shuffle=False, **loader_kwargs)

        return train_loader, val_loader, test_loader

    raise ValueError(f"Invalid phase '{phase}'. Expected 'pretraining' or 'finetuning'.")
