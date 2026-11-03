import os
import torch
import torchvision

pretrain_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((256, 256)),
    torchvision.transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

finetune_train_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((256, 256)),
    torchvision.transforms.RandomCrop(224),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

finetune_eval_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((256, 256)),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def get_dataloader(phase="pretraining",
                   data_dir="data",
                   batch_size=16,
                   num_workers=4,
                   pin_memory=True,
                   prefetch_factor=2,
                   persistent_workers=True):
    
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory if torch.cuda.is_available() else False,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
        loader_kwargs["persistent_workers"] = persistent_workers
    else:
        loader_kwargs["persistent_workers"] = False

    if phase == "pretraining":
        pretrain_dir = os.path.join(data_dir, "pretraining")
        try:
            pretrain_dataset = torchvision.datasets.CelebA(root=pretrain_dir,
                                                           split='train',
                                                           transform=pretrain_transform,
                                                           download=False)
        except Exception:
            # Fallback to standard ImageFolder if data/pretraining is organized by folders
            if os.path.exists(pretrain_dir):
                pretrain_dataset = torchvision.datasets.ImageFolder(pretrain_dir, transform=pretrain_transform)
            else:
                raise FileNotFoundError(
                    f"Pretraining dataset not found in '{pretrain_dir}'. "
                    f"Please place CelebA or custom images in '{pretrain_dir}'."
                )
        
        return torch.utils.data.DataLoader(pretrain_dataset,
                                           shuffle=True,
                                           **loader_kwargs)
        
    elif phase == "finetuning":
        train_dir = os.path.join(data_dir, "finetuning", "Train")
        val_dir = os.path.join(data_dir, "finetuning", "Validation")
        test_dir = os.path.join(data_dir, "finetuning", "Test")

        if not os.path.exists(train_dir):
            raise FileNotFoundError(f"Training dataset directory not found: '{train_dir}'")
        if not os.path.exists(val_dir):
            raise FileNotFoundError(f"Validation dataset directory not found: '{val_dir}'")
        if not os.path.exists(test_dir):
            raise FileNotFoundError(f"Test dataset directory not found: '{test_dir}'")

        train_dataset = torchvision.datasets.ImageFolder(train_dir, transform=finetune_train_transform)
        val_dataset = torchvision.datasets.ImageFolder(val_dir, transform=finetune_eval_transform)
        test_dataset = torchvision.datasets.ImageFolder(test_dir, transform=finetune_eval_transform)
        
        train_loader = torch.utils.data.DataLoader(train_dataset,
                                                   shuffle=True,
                                                   **loader_kwargs)
        
        val_loader = torch.utils.data.DataLoader(val_dataset,
                                                 shuffle=False,
                                                 **loader_kwargs)
        
        test_loader = torch.utils.data.DataLoader(test_dataset,
                                                  shuffle=False,
                                                  **loader_kwargs)
        
        return train_loader, val_loader, test_loader
    else:
        raise ValueError(f"Invalid phase '{phase}'. Expected 'pretraining' or 'finetuning'.")
