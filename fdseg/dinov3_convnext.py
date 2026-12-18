"""MMSeg adapter for official DINOv3 ConvNeXt-Tiny backbone checkpoints.

Architecture reference: facebookresearch/dinov3, dinov3/models/convnext.py.
Official model/weights terms: https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
This compatibility implementation targets Python 3.8 and torch 1.10.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from mmengine.model import BaseModule
from mmengine.logging import MMLogger
from mmseg.registry import MODELS


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DinoConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, channels * 4)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(channels * 4, channels)
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))

    def forward(self, x):
        branch = self.norm(self.dwconv(x).permute(0, 2, 3, 1))
        branch = self.pwconv2(self.act(self.pwconv1(branch))) * self.gamma
        return x + branch.permute(0, 3, 1, 2)


@MODELS.register_module()
class GlassDINOv3ConvNeXtTiny(BaseModule):
    def __init__(self, checkpoint):
        super().__init__(init_cfg=None)
        self.checkpoint = checkpoint
        dims = (96, 192, 384, 768)
        depths = (3, 3, 9, 3)
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3, dims[0], 4, stride=4),
                          ChannelNorm(dims[0], eps=1e-6))])
        for cin, cout in zip(dims[:-1], dims[1:]):
            self.downsample_layers.append(nn.Sequential(
                ChannelNorm(cin, eps=1e-6), nn.Conv2d(cin, cout, 2, stride=2)))
        self.stages = nn.ModuleList([
            nn.Sequential(*[DinoConvBlock(c) for _ in range(n)])
            for c, n in zip(dims, depths)])
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)

    def init_weights(self):
        if self._is_init:
            return
        path = Path(self.checkpoint)
        if not path.is_file():
            raise FileNotFoundError(
                'Download the official DINOv3 ConvNeXt-Tiny LVD1689M .pth '
                'checkpoint first, then set model.backbone.checkpoint: ' + str(path))
        state = torch.load(str(path), map_location='cpu')
        if 'state_dict' in state:
            state = state['state_dict']
        state = {(k[7:] if k.startswith('module.') else k): v
                 for k, v in state.items()}
        # The official model registers the final norm under two names.
        for suffix in ('weight', 'bias'):
            alias, canonical = 'norms.3.' + suffix, 'norm.' + suffix
            if alias in state:
                if canonical in state and not torch.equal(state[alias], state[canonical]):
                    raise RuntimeError('Conflicting final normalization aliases')
                state[canonical] = state.pop(alias)
        self.load_state_dict(state, strict=True)
        self._is_init = True
        MMLogger.get_current_instance().info(
            'DINOv3 ConvNeXt-Tiny: strict backbone checkpoint load OK')

    def forward(self, x):
        outputs = []
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = stage(downsample(x))
            outputs.append(x)
        # Preserve the native stride of 32 and resize only the final output for MOCA.
        high = self.norm(outputs[-1].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        outputs[-1] = F.interpolate(high, size=outputs[1].shape[-2:],
                                    mode='bilinear', align_corners=False)
        return tuple(outputs)

