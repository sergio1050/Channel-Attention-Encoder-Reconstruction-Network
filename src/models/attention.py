import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        max_pool = torch.nn.functional.adaptive_max_pool2d(x, 1)
        attn = self.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool))
        return x * attn
