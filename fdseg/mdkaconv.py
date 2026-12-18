"""Multi-Directional Kernel Aggregation Convolution. See THIRD_PARTY.md."""
import torch
from torch import nn
import torch.nn.functional as F


class MDKAConv(nn.Module):
    """Combine six kernels before applying a single spatial convolution."""

    def __init__(self, channels):
        super().__init__()
        self.diagonal_filter = nn.Conv2d(channels, channels, 3)
        self.horizontal_filter = nn.Conv1d(channels, channels, 3)
        self.vertical_filter = nn.Conv1d(channels, channels, 3)
        self.angular_filter = nn.Conv2d(channels, channels, 3)
        self.central_filter = nn.Conv2d(channels, channels, 3)
        self.plain_filter = nn.Conv2d(channels, channels, 3)

    def forward(self, x):
        d = self.diagonal_filter.weight.flatten(2)
        diagonal = d.clone()
        diagonal[..., [0, 4, 8]] = (
            d[..., [0, 4, 8]] - d[..., [3, 1, 2]] - d[..., [6, 7, 5]]
        )

        h = self.horizontal_filter.weight
        v = self.vertical_filter.weight
        horizontal = torch.stack((h, torch.zeros_like(h), -h), dim=-1)
        vertical = torch.stack((v, torch.zeros_like(v), -v), dim=-2)

        a = self.angular_filter.weight.flatten(2)
        angular = a - a[..., [3, 0, 1, 6, 4, 2, 7, 8, 5]]

        c = self.central_filter.weight.flatten(2)
        central = c.clone()
        central[..., 4] = c[..., 4] - c.sum(dim=-1)

        weight = self.plain_filter.weight + horizontal + vertical
        weight = weight + (diagonal + angular + central).reshape_as(weight)
        bias = (self.plain_filter.bias + self.diagonal_filter.bias + self.horizontal_filter.bias
                + self.vertical_filter.bias + self.angular_filter.bias + self.central_filter.bias)
        return F.conv2d(x, weight, bias, padding=1)
