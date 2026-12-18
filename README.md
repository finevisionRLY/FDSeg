# FDSeg

**Pixel-Level Segmentation of End-Face Defects in Micro-Precision Glass-Sealed Connectors**

FDSeg segments cracks, bubbles and marginal missing blocks (MMB) on glass-sealed connector end faces. A DINOv3-pretrained ConvNeXt-Tiny encoder provides multiscale features. The decoder combines deep context with fine spatial detail to delineate narrow cracks and irregular defect boundaries.

## Architecture

| Module | Role |
| --- | --- |
| [MOCA](fdseg/fdseg_head.py) | Aggregates context at multiple scales using dilated depthwise convolutions and pooling. |
| [LGAU](fdseg/lgau.py) | Uses shallow features to guide adaptive upsampling of deep features. |
| [BSDE](fdseg/fdseg_head.py) | Refines local detail with [MDKAConv](fdseg/mdkaconv.py) and applies auxiliary boundary supervision during training. |

## Environment

- Python 3.8.20, PyTorch 1.10.2, torchvision 0.11.3
- CUDA 11.3, cuDNN 8.2.0, NVIDIA GeForce RTX 3080 Ti
- MMCV 2.0.0, MMEngine 0.10.7, MMSegmentation 1.2.2

Install compatible PyTorch and MMCV builds for your CUDA runtime. See [requirements.txt](requirements.txt) for package versions. Run the commands below from the repository root.

## Data preparation

Split the 1,000 original images before augmentation. The [training configuration](configs/fdseg/fdseg_glass_320x320.py) expects the following image-mask pairs.

| Split | Original images | After augmentation |
| --- | ---: | ---: |
| Training | 800 | 8,000 |
| Validation | 100 | 100 |
| Test | 100 | 100 |

Keep each training image and generate nine variants using two rotations, two flips, two brightness adjustments, gamma correction, saturation enhancement and Gaussian noise. Apply each geometric transformation to the corresponding mask as well. Preserve the original validation and test sets.

Place each split under `data/glass_connector/` in `train/`, `val/` or `test/`. Each split contains `images/` and `labels/` directories. Match each image and mask by filename stem. See the [dataset configuration](configs/_base_/datasets/micro_glass_connector_seg.py) for input conventions.

| Label | Background | Crack | Bubble | MMB | Ignore |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID | 0 | 1 | 2 | 3 | 255 |

## Training

Place the DINOv3 ConvNeXt-Tiny initialization weights at
`checkpoints/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth`.

```bash
python check_labels.py
python run.py train
```

The training schedule uses AdamW for 80,000 iterations with a batch size of 2. Validation runs every 8,000 iterations. Select the checkpoint with the highest validation mIoU.

## Evaluation and prediction

Replace the checkpoint path below with your selected FDSeg weights. Evaluation uses 320 × 320 sliding windows with a stride of 213 pixels along each axis.

```bash
python run.py test --checkpoint fdseg_glass_320x320.pth
python predict.py example.jpg fdseg_glass_320x320.pth mask.png
```

The prediction mask stores one class ID per pixel.
