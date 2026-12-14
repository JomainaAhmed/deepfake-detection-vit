from typing import List, Optional, Tuple
import torch


class PatchAndEmbed(torch.nn.Module):
    """Split an image into non-overlapping patches and add positional embeddings."""

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        embedding_dim: int = 768,
        batch_size: Optional[int] = None,
        img_size: int = 224,
        phase: str = "pretraining",
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})."
            )
        if phase not in ("pretraining", "finetuning"):
            raise ValueError("phase can only be 'finetuning' or 'pretraining'")

        self.phase = phase
        self.patch_size = patch_size
        self.img_size = img_size
        num_patches = (img_size // patch_size) ** 2
        total_tokens = num_patches + 1 if phase == "finetuning" else num_patches

        self.patches_spatial = torch.nn.Conv2d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
        )

        if phase == "finetuning":
            self.class_embed = torch.nn.Parameter(torch.zeros(1, 1, embedding_dim))
            torch.nn.init.trunc_normal_(self.class_embed, std=0.02)
        else:
            self.class_embed = None

        self.position_embed = torch.nn.Parameter(torch.zeros(1, total_tokens, embedding_dim))
        torch.nn.init.trunc_normal_(self.position_embed, std=0.02)

        self.flatten = torch.nn.Flatten(start_dim=2, end_dim=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_spatial = self.patches_spatial(x)
        x_spatial = self.flatten(x_spatial).permute(0, 2, 1)

        if self.phase == "finetuning":
            class_token = self.class_embed.expand(x_spatial.shape[0], -1, -1)
            x_tokens = torch.cat((x_spatial, class_token), dim=1)
        else:
            x_tokens = x_spatial

        return x_tokens + self.position_embed


class MultiheadSelfAttention(torch.nn.Module):
    """Pre-LayerNorm multi-head self-attention block."""

    def __init__(
        self,
        embedding_dim: int = 768,
        num_heads: int = 12,
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=embedding_dim)
        self.multihead_attn = torch.nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]] | torch.Tensor:
        x_norm = self.layer_norm(x)
        attn_output, attn_weights = self.multihead_attn(
            query=x_norm,
            key=x_norm,
            value=x_norm,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        if return_attention:
            return attn_output, attn_weights
        return attn_output


class MLPBlock(torch.nn.Module):
    """Pre-LayerNorm feed-forward network block."""

    def __init__(
        self,
        embedding_dim: int = 768,
        mlp_size: int = 3072,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=embedding_dim)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(in_features=embedding_dim, out_features=mlp_size),
            torch.nn.GELU(),
            torch.nn.Linear(in_features=mlp_size, out_features=embedding_dim),
            torch.nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.layer_norm(x))


class MIMHead(torch.nn.Module):
    """Decoder projection head reconstructing pixel patches from token embeddings."""

    def __init__(
        self,
        embedding_dim: int = 768,
        patch_size: int = 16,
        in_channels: int = 3,
        mode: str = "linear",
    ):
        super().__init__()
        self.mode = mode
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.target_dim = in_channels * patch_size**2

        if mode == "linear":
            self.proj = torch.nn.Linear(in_features=embedding_dim, out_features=self.target_dim)
        elif mode == "conv":
            if patch_size % 4 != 0:
                raise ValueError(f"patch_size ({patch_size}) must be divisible by 4 for 'conv' mode.")
            hidden = embedding_dim // 2
            self.token_to_feat = torch.nn.Linear(
                in_features=embedding_dim, out_features=hidden * (patch_size // 4) ** 2
            )
            self.decoder = torch.nn.Sequential(
                torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                torch.nn.Conv2d(in_channels=hidden, out_channels=hidden // 2, kernel_size=3, padding=1),
                torch.nn.GELU(),
                torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                torch.nn.Conv2d(in_channels=hidden // 2, out_channels=in_channels, kernel_size=3, padding=1),
            )
        else:
            raise ValueError("mode can only be either 'linear' or 'conv'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        if self.mode == "linear":
            return self.proj(x)

        feat = self.token_to_feat(x)
        s = self.patch_size // 4
        hidden = feat.shape[-1] // (s * s)
        feat = feat.view(B * N, hidden, s, s)
        out = self.decoder(feat)
        return out.view(B, N, -1)


class TransformerEncoder(torch.nn.Module):
    """Standard Pre-LN Transformer block with residual connections."""

    def __init__(
        self,
        embedding_dim: int = 768,
        mlp_size: int = 3072,
        mlp_dropout: float = 0.1,
        attn_dropout: float = 0.0,
        num_heads: int = 12,
    ):
        super().__init__()
        self.msa_block = MultiheadSelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
        )
        self.mlp_block = MLPBlock(
            embedding_dim=embedding_dim,
            mlp_size=mlp_size,
            dropout=mlp_dropout,
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if return_attention:
            attn_out, attn_weights = self.msa_block(x, return_attention=True)
            x = attn_out + x
            x = self.mlp_block(x) + x
            return x, attn_weights

        x = self.msa_block(x) + x
        x = self.mlp_block(x) + x
        return x


class ViT(torch.nn.Module):
    """Vision Transformer supporting MIM pretraining and supervised fine-tuning."""

    _LEGACY_PRETRAIN_UNUSED = ("patch_and_embed.class_embed", "classifier_head.")
    _LEGACY_FINETUNE_UNUSED = ("mask_token",)

    def __init__(
        self,
        batch_size: Optional[int] = None,
        img_size: int = 224,
        in_channels: int = 3,
        patch_size: int = 16,
        num_transformer_layers: int = 12,
        num_decoder_layers: int = 2,
        embedding_dim: int = 768,
        mlp_size: int = 3072,
        num_heads: int = 12,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.1,
        embedding_dropout: float = 0.1,
        phase: str = "pretraining",
        projection_head_mode: str = "linear",
        mask_ratio: float = 0.75,
        num_classes: int = 2,
        norm_pix: bool = False,
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})."
            )
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})."
            )
        if not (0.0 <= mask_ratio < 1.0):
            raise ValueError(f"mask_ratio must be in [0.0, 1.0), got {mask_ratio}.")
        if phase not in ("pretraining", "finetuning"):
            raise ValueError("phase can only be 'finetuning' or 'pretraining'")

        self.mask_ratio = mask_ratio
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_transformer_layers = num_transformer_layers
        self.num_decoder_layers = num_decoder_layers
        self.embedding_dim = embedding_dim
        self.mlp_size = mlp_size
        self.num_heads = num_heads
        self.phase = phase
        self.projection_head_mode = projection_head_mode
        self.num_classes = num_classes
        self.norm_pix = norm_pix

        num_patches = (img_size // patch_size) ** 2

        self.patch_and_embed = PatchAndEmbed(
            in_channels=in_channels,
            patch_size=patch_size,
            embedding_dim=embedding_dim,
            batch_size=batch_size,
            img_size=img_size,
            phase=phase,
        )
        self.embedding_dropout = torch.nn.Dropout(p=embedding_dropout)

        self.transformer_encoder = torch.nn.ModuleList(
            [
                TransformerEncoder(
                    embedding_dim=embedding_dim,
                    mlp_size=mlp_size,
                    mlp_dropout=mlp_dropout,
                    attn_dropout=attn_dropout,
                    num_heads=num_heads,
                )
                for _ in range(num_transformer_layers)
            ]
        )

        if phase == "pretraining":
            self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, embedding_dim))
            torch.nn.init.trunc_normal_(self.mask_token, std=0.02)

            self.decoder_pos_embed = torch.nn.Parameter(torch.zeros(1, num_patches, embedding_dim))
            torch.nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)

            self.transformer_decoder = torch.nn.ModuleList(
                [
                    TransformerEncoder(
                        embedding_dim=embedding_dim,
                        mlp_size=mlp_size,
                        mlp_dropout=mlp_dropout,
                        attn_dropout=attn_dropout,
                        num_heads=num_heads,
                    )
                    for _ in range(num_decoder_layers)
                ]
            )
            self.projection_head = MIMHead(
                embedding_dim=embedding_dim,
                patch_size=patch_size,
                in_channels=in_channels,
                mode=projection_head_mode,
            )
            self.classifier_head = None
        else:
            self.mask_token = None
            self.decoder_pos_embed = None
            self.transformer_decoder = None
            self.projection_head = None
            self.classifier_head = torch.nn.Sequential(
                torch.nn.LayerNorm(embedding_dim),
                torch.nn.Linear(in_features=embedding_dim, out_features=num_classes),
            )

    def get_config(self) -> dict:
        """Return architecture hyperparameters for checkpoint serialization."""
        return {
            "img_size": self.img_size,
            "in_channels": self.in_channels,
            "patch_size": self.patch_size,
            "num_transformer_layers": self.num_transformer_layers,
            "num_decoder_layers": self.num_decoder_layers,
            "embedding_dim": self.embedding_dim,
            "mlp_size": self.mlp_size,
            "num_heads": self.num_heads,
            "phase": self.phase,
            "projection_head_mode": self.projection_head_mode,
            "mask_ratio": self.mask_ratio,
            "num_classes": self.num_classes,
            "norm_pix": self.norm_pix,
        }

    def load_state_dict_compat(self, state_dict: dict, strict: bool = True):
        """Load state_dict while stripping legacy unused phase-specific keys if present."""
        unused_prefixes = (
            self._LEGACY_PRETRAIN_UNUSED if self.phase == "pretraining" else self._LEGACY_FINETUNE_UNUSED
        )
        cleaned = {
            k: v
            for k, v in state_dict.items()
            if not any(k == prefix or k.startswith(prefix) for prefix in unused_prefixes)
        }
        return self.load_state_dict(cleaned, strict=strict)

    def extract_patches(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        if H % self.patch_size != 0 or W % self.patch_size != 0:
            raise ValueError(
                f"Input spatial size ({H}, {W}) must be divisible by patch_size ({self.patch_size})."
            )
        N = (H // self.patch_size) * (W // self.patch_size)

        spatial_patches = x.unfold(2, self.patch_size, self.patch_size).unfold(
            3, self.patch_size, self.patch_size
        )
        spatial_patches = spatial_patches.contiguous().view(B, C, N, self.patch_size, self.patch_size)
        spatial_patches = spatial_patches.permute(0, 2, 1, 3, 4)
        return spatial_patches.reshape(B, N, -1)

    def random_masking(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, D = x.shape
        len_keep = max(1, int(round(N * (1.0 - self.mask_ratio))))
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

        mask = torch.ones([B, N], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    def restore_mask(
        self, x_encoded: torch.Tensor, mask_token: torch.Tensor, ids_restore: torch.Tensor
    ) -> torch.Tensor:
        B, N = ids_restore.shape
        D = x_encoded.shape[2]
        len_keep = x_encoded.shape[1]

        mask_tokens = mask_token.expand(B, N - len_keep, -1)
        x_combined = torch.cat([x_encoded, mask_tokens], dim=1)
        return torch.gather(x_combined, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, D))

    def compute_loss(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        B, N, _ = pred.shape
        if self.norm_pix:
            target = target.view(B, N, -1)
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True, unbiased=False)
            target = (target - mean) / (var + 1e-6).sqrt()

        loss = ((pred - target) ** 2).mean(dim=-1)
        return (loss * mask.float()).sum() / (mask.sum() + 1e-5)

    def forward_with_attentions(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run fine-tuning forward pass and return logits alongside per-block attention maps."""
        if self.phase != "finetuning":
            raise ValueError("forward_with_attentions is only supported in 'finetuning' phase.")

        x = self.patch_and_embed(x)
        x = self.embedding_dropout(x)
        attentions: List[torch.Tensor] = []
        for block in self.transformer_encoder:
            x, attn = block(x, return_attention=True)
            attentions.append(attn)

        class_token = x[:, -1]
        logits = self.classifier_head(class_token)
        return logits, attentions

    def forward(self, x: torch.Tensor):
        if self.phase == "pretraining":
            patches = self.extract_patches(x)
            x = self.patch_and_embed(x)
            x = self.embedding_dropout(x)
            x_masked, mask, ids_restore = self.random_masking(x)
            for block in self.transformer_encoder:
                x_masked = block(x_masked)
            x_full = self.restore_mask(x_masked, self.mask_token, ids_restore)
            x_full = x_full + self.decoder_pos_embed
            for block in self.transformer_decoder:
                x_full = block(x_full)
            pred = self.projection_head(x_full)
            loss = self.compute_loss(pred, patches, mask)
            return pred, loss, mask

        if self.phase == "finetuning":
            x = self.patch_and_embed(x)
            x = self.embedding_dropout(x)
            for block in self.transformer_encoder:
                x = block(x)
            class_token = x[:, -1]
            return self.classifier_head(class_token)

        raise ValueError("wrong value for phase")
