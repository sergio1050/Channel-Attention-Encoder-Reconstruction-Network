import torch
import torch.nn as nn
import torchvision.models as models

from .attention import ChannelAttention


class CAERNet(nn.Module):
    def __init__(self, num_classes: int = 4, latent_dim: int = 512, dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        weights = models.Inception_V3_Weights.DEFAULT if pretrained else None
        backbone = models.inception_v3(weights=weights, aux_logits=False)
        self.backbone = backbone

        feat_dim = 2048
        self.channel_attention = ChannelAttention(feat_dim)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.encoder = nn.Sequential(
            nn.Linear(feat_dim, latent_dim),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, feat_dim),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(latent_dim, num_classes),
        )

        self._hook_feats = None
        self.backbone.Mixed_7c.register_forward_hook(self._capture_mixed_7c)

    def _capture_mixed_7c(self, module, inputs, output):
        self._hook_feats = output

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        b = self.backbone
        x = b.Conv2d_1a_3x3(x)
        x = b.Conv2d_2a_3x3(x)
        x = b.Conv2d_2b_3x3(x)
        x = b.maxpool1(x)
        x = b.Conv2d_3b_1x1(x)
        x = b.Conv2d_4a_3x3(x)
        x = b.maxpool2(x)
        x = b.Mixed_5b(x)
        x = b.Mixed_5c(x)
        x = b.Mixed_5d(x)
        x = b.Mixed_6a(x)
        x = b.Mixed_6b(x)
        x = b.Mixed_6c(x)
        x = b.Mixed_6d(x)
        x = b.Mixed_6e(x)
        x = b.Mixed_7a(x)
        x = b.Mixed_7b(x)
        x = b.Mixed_7c(x)
        return x

    def forward(self, x: torch.Tensor):
        feats = self._extract_features(x)
        refined = self.channel_attention(feats)
        pooled = self.pool(refined).flatten(1)          # (B, 2048)
        latent = self.encoder(pooled)                   # (B, 512)
        reconstructed = self.decoder(latent)            # (B, 2048)
        logits = self.classifier(latent)                # (B, num_classes)
        return logits, pooled, reconstructed
