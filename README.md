# FDSeg | Glass connector segmentation

Research snapshot for MMSegmentation. Configuration parsing was checked with
MMEngine 0.10.7 without model imports. Model execution and benchmark scores
have not yet been verified. The reported Python version is 3.8.20. Core versions are in requirements.txt. Reported hardware and runtime: NVIDIA GeForce RTX 3080 Ti, CUDA 11.3, cuDNN 8.2.0.

## Inputs

Use a compatible PyTorch, MMCV, MMEngine and MMSegmentation installation.
Run commands from the repository root. The supplied runtime retains fork
and NCCL settings. For native Windows use spawn for multiprocessing and
a supported backend such as gloo for distributed training.

Place the official DINOv3 ConvNeXt-Tiny checkpoint at
checkpoints/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth.
Use only trusted checkpoint files. Use converted FDSeg weights with this version of the decoder.

## Dataset layout for the 8,000-pair recipe

Place the splits under data/glass_connector/. Each split has images/ and
labels/ subdirectories. Use lowercase extensions and match each image to a
PNG mask with the same relative path and stem. Every stem must be unique
within its split, including across image formats.

| Split | Images | Masks |
| --- | --- | --- |
| train | 800 original JPGs and 7,200 augmented PNGs | 8,000 |
| val | 100 JPGs | 100 |
| test | 100 JPGs | 100 |

Prepare nine offline variants per training image after splitting. Use
clockwise and counterclockwise 90-degree rotations, horizontal and vertical
flips, lower and higher brightness, gamma correction (1.5), increased
saturation and Gaussian noise. Apply geometric transforms to both images
and masks. Keep mask IDs unchanged for photometric transforms and noise.
Use class IDs 0 (background), 1 (crack), 2 (bubble), 3 (MMB) and 255 (ignore).

Run `python check_labels.py` before training. The configuration concatenates
the JPG and PNG datasets before shuffled sampling. The training entry point
checks that MMSegmentation has indexed 8,000 pairs before optimization.
Online transforms include random resizing, cropping, flipping and photometric
distortion. Evaluate on the original validation and test splits using
320 x 320 sliding windows with stride 213 after resizing to fit 640 x 480.

### Single-image prediction

    python predict.py example.jpg fdseg_glass_320x320.pth mask.png

Use a full FDSeg checkpoint with the renamed decoder keys. The output
is an indexed PNG with the class IDs above. No labels are needed.


## Single-device commands

    python run.py train
    python run.py test --checkpoint fdseg_glass_320x320.pth

Replace fdseg_glass_320x320.pth with the actual checkpoint selected by validation
mIoU. The backbone initialization file and trained model checkpoint are distinct.
The test command runs sliding-window evaluation. No benchmark timing or
offline augmentation script is included.

See THIRD_PARTY.md for implementation credits.

## Entry points

run.py is a simplified single-device wrapper for the standard MMEngine runner.
For the full CLI use the original MMSegmentation v1.2.2 tools/train.py and
tools/test.py with this repository on PYTHONPATH. The glass config does not
define a TTA pipeline or a visualization hook. Use standard sliding-window
testing without --tta, --show or --show-dir.

- https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/tools/train.py
- https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/tools/test.py
