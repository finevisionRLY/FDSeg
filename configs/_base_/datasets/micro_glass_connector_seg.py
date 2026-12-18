# Glass connector segmentation
dataset_type = 'BaseSegDataset'
data_root = 'data/glass_connector'
crop_size = (320, 320)

metainfo = dict(
    classes=('background', 'crack', 'bubble', 'MMB'),
    palette=[[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]],
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(640, 480), ratio_range=(0.5, 2.0),
         keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 480), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type=dataset_type, img_suffix='.jpg', seg_map_suffix='.png',
                data_root=data_root,
                metainfo=metainfo,
                data_prefix=dict(img_path='train/images', seg_map_path='train/labels'),
                pipeline=train_pipeline,
            ),
            dict(
                type=dataset_type, img_suffix='.png', seg_map_suffix='.png',
                data_root=data_root,
                metainfo=metainfo,
                data_prefix=dict(img_path='train/images', seg_map_path='train/labels'),
                pipeline=train_pipeline,
            ),
        ],
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type, img_suffix='.jpg', seg_map_suffix='.png',
        data_root=data_root,
        metainfo=metainfo,
        data_prefix=dict(img_path='val/images', seg_map_path='val/labels'),
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type, img_suffix='.jpg', seg_map_suffix='.png',
        data_root=data_root,
        metainfo=metainfo,
        data_prefix=dict(img_path='test/images', seg_map_path='test/labels'),
        pipeline=test_pipeline,
    ),
)

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
