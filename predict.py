"""Predict one indexed mask with a trusted full FDSeg checkpoint."""
import argparse
from pathlib import Path

import torch
from PIL import Image
from mmengine.config import Config
from mmseg.apis import inference_model
from mmseg.registry import MODELS
from mmseg.utils import register_all_modules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('checkpoint')
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.png' or args.output.exists():
        parser.error('Choose a new .png output path.')
    register_all_modules()
    cfg = Config.fromfile('configs/fdseg/fdseg_glass_320x320.py')
    model = MODELS.build(cfg.model)
    state = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(state.get('state_dict', state), strict=True)
    model.cfg = cfg
    model.dataset_meta = dict(cfg.metainfo)
    model.to(args.device).eval()
    with torch.no_grad():
        pred = inference_model(model, args.image)
    mask = pred.pred_sem_seg.data[0].cpu().numpy().astype('uint8')
    image = Image.fromarray(mask, mode='P')
    image.putpalette([v for color in cfg.metainfo.palette for v in color] + [0] * 756)
    with args.output.open('xb') as stream:
        image.save(stream, format='PNG')


if __name__ == '__main__':
    main()
