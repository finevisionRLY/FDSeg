import argparse
from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


def main():
    parser = argparse.ArgumentParser(description='Run FDSeg on glass connectors.')
    parser.add_argument('mode', choices=['train', 'test'])
    parser.add_argument('--checkpoint', help='Trained segmentation checkpoint for testing')
    parser.add_argument('--config', default='configs/fdseg/fdseg_glass_320x320.py')
    args = parser.parse_args()
    if (args.mode == 'test') != bool(args.checkpoint):
        parser.error('--checkpoint is required for test and omitted for train')
    register_all_modules()
    cfg = Config.fromfile(args.config)
    if args.mode == 'test':
        cfg.load_from = args.checkpoint
    runner = Runner.from_cfg(cfg)
    if args.mode == 'train':
        dataset = runner.train_dataloader.dataset
        if len(dataset) != 8000:
            raise RuntimeError(f'Expected 8000 training pairs, got {len(dataset)}')
        print('Training pairs:', len(dataset))
        runner.train()
    else:
        runner.test()


if __name__ == '__main__':
    main()
