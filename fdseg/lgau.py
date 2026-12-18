"""Low-Level-Guided Adaptive Upsampling. See THIRD_PARTY.md."""
from torch import nn
import torch.nn.functional as F


class LGAU(nn.Module):
    def __init__(self, low_channels, guide_channels):
        super().__init__()
        hidden = (low_channels + guide_channels) // 16
        self.context_proj = nn.Conv2d(low_channels, hidden, 1)
        self.detail_proj = nn.Conv2d(guide_channels, hidden, 1)
        self.weight_predictor = nn.Conv2d(hidden, 9, 3, padding=1)

    def forward(self, x, guide):
        h, w = x.shape[-2:]
        size = (2 * h, 2 * w)

        def resize_to(t, shape):
            return F.interpolate(t, size=shape, mode='bilinear', align_corners=False)

        # Share the neighborhood predictor across both projected features.
        logits = resize_to(self.weight_predictor(self.context_proj(x)), size)
        logits = logits + resize_to(self.weight_predictor(self.detail_proj(guide)), size)
        weights = logits.softmax(dim=1)

        # Reassemble context from nine shifted views with zero padding.
        padded = F.pad(x, (1, 1, 1, 1))
        out = x.new_zeros(x.size(0), x.size(1), *size)
        for index in range(9):
            dy, dx = divmod(index, 3)
            patch = padded[:, :, dy:dy + h, dx:dx + w]
            patch = F.interpolate(patch, scale_factor=2, mode='nearest')
            out = out + patch * weights[:, index:index + 1]

        if out.shape[-2:] != guide.shape[-2:]:
            return resize_to(out, guide.shape[-2:])
        return out
