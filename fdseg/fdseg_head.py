"""FDSeg decoder with multi-order context aggregation."""
import torch
from torch import nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmseg.models.decode_heads.sep_aspp_head import DepthwiseSeparableASPPHead
from mmseg.registry import MODELS

from .lgau import LGAU
from .mdkaconv import MDKAConv


def boundary_target(labels, ignore_index):
    """Mark both sides of valid four-connected class transitions."""
    valid = labels != ignore_index
    edge = torch.zeros_like(valid)
    dx = ((labels[..., 1:] != labels[..., :-1])
          & valid[..., 1:] & valid[..., :-1])
    dy = ((labels[..., 1:, :] != labels[..., :-1, :])
          & valid[..., 1:, :] & valid[..., :-1, :])
    edge[..., 1:] |= dx
    edge[..., :-1] |= dx
    edge[..., 1:, :] |= dy
    edge[..., :-1, :] |= dy
    return edge, valid


class MOCA(nn.Module):
    """Multi-Order Context Aggregation."""

    def __init__(self, in_channels, channels, norm_cfg):
        super().__init__()
        if channels % 16:
            raise ValueError('channels must be divisible by 16')
        self.projection = ConvModule(
            in_channels, channels, 1, norm_cfg=norm_cfg, act_cfg=dict(type='ReLU'))
        unit = channels // 16
        width = 5 * unit
        self.splits = (width, width, width, unit)
        self.atrous_paths = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(width, width, 3, padding=rate, dilation=rate,
                          groups=width, bias=False),
                nn.BatchNorm2d(width, eps=1e-5),
                nn.ReLU(),
                nn.Conv2d(width, width, 1, bias=False),
                nn.BatchNorm2d(width, eps=1e-5),
                nn.ReLU(),
            ) for rate in (6, 12, 18)
        ])
        self.pooling_path = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Conv2d(unit, unit, 1, bias=False),
            nn.BatchNorm2d(unit, eps=1e-5),
            nn.LeakyReLU(),
        )
        self.fusion = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        x = self.projection(x)
        parts = x.split(self.splits, dim=1)
        outputs = [branch(part) for branch, part in zip(self.atrous_paths, parts[:3])]
        # Upsample from 7x7 to 49x49 before matching the convolution branches.
        pooled = F.interpolate(self.pooling_path(parts[3]), scale_factor=7,
                               mode='bilinear', align_corners=True)
        pooled = F.interpolate(pooled, size=x.shape[-2:],
                               mode='bilinear', align_corners=False)
        return self.fusion(torch.cat([*outputs, pooled], dim=1))


@MODELS.register_module()
class FDSegHead(DepthwiseSeparableASPPHead):
    def __init__(self, c1_channels, fixed_alpha=None, boundary_weight=0.1, **kwargs):
        super().__init__(c1_channels=c1_channels, **kwargs)
        self.lgau = LGAU(self.channels, c1_channels)
        self.bsde_kernel = MDKAConv(c1_channels)
        self.bsde_scale = nn.Parameter(torch.zeros(()))
        self.boundary_weight = boundary_weight
        self.bsde_boundary = nn.Sequential(
            nn.Conv2d(c1_channels, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        # Keep the learnable coefficient unless a fixed value is set.
        if fixed_alpha is not None:
            del self.bsde_scale
            self.register_buffer('bsde_scale', torch.tensor(float(fixed_alpha)))

        del self.image_pool, self.aspp_modules, self.bottleneck
        self.moca = MOCA(self.in_channels, self.channels, self.norm_cfg)

    def decode(self, inputs):
        high = self.moca(self._transform_inputs(inputs))
        low = self.c1_bottleneck(inputs[0])
        high = self.lgau(high, low)
        low_detail = low + self.bsde_scale * self.bsde_kernel(low)
        fused = self.sep_bottleneck(torch.cat([high, low_detail], dim=1))
        return self.cls_seg(fused), low_detail

    def forward(self, inputs):
        return self.decode(inputs)[0]

    def loss(self, inputs, batch_data_samples, train_cfg):
        logits, low_detail = self.decode(inputs)
        losses = self.loss_by_feat(logits, batch_data_samples)
        labels = torch.stack([s.gt_sem_seg.data for s in batch_data_samples])
        edge, valid = boundary_target(labels, self.ignore_index)
        edge_logits = F.interpolate(
            self.bsde_boundary(low_detail).float(), size=labels.shape[-2:],
            mode='bilinear', align_corners=self.align_corners)
        pixel_loss = F.binary_cross_entropy_with_logits(
            edge_logits, edge.float(), reduction='none')

        # Average over nonempty groups only, excluding ignored pixels.
        negative = valid & ~edge
        n_pos = edge.sum(dtype=torch.float32)
        n_neg = negative.sum(dtype=torch.float32)
        pos_loss = (pixel_loss * edge).sum() / n_pos.clamp_min(1)
        neg_loss = (pixel_loss * negative).sum() / n_neg.clamp_min(1)
        groups = (n_pos > 0).float() + (n_neg > 0).float()
        losses['loss_boundary'] = (
            self.boundary_weight * (pos_loss + neg_loss) / groups.clamp_min(1))
        return losses

