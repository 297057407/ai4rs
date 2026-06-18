# # dataset settings
# dataset_type = 'mmdet.CocoDataset'
# data_root = 'data/ssdd/'
# backend_args = None

# train_pipeline = [
#     dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
#     dict(
#         type='mmdet.LoadAnnotations',
#         with_bbox=True,
#         with_mask=True,
#         poly2mask=False),
#     dict(type='ConvertMask2BoxType', box_type='rbox'),
#     dict(type='mmdet.Resize', scale=(512, 512), keep_ratio=True),
#     dict(
#         type='mmdet.RandomFlip',
#         prob=0.75,
#         direction=['horizontal', 'vertical', 'diagonal']),
#     dict(type='mmdet.PackDetInputs')
# ]
# val_pipeline = [
#     dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
#     dict(type='mmdet.Resize', scale=(512, 512), keep_ratio=True),
#     # avoid bboxes being resized
#     dict(
#         type='mmdet.LoadAnnotations',
#         with_bbox=True,
#         with_mask=True,
#         poly2mask=False),
#     dict(type='ConvertMask2BoxType', box_type='qbox'),
#     dict(
#         type='mmdet.PackDetInputs',
#         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
#                    'scale_factor', 'instances'))
# ]
# test_pipeline = [
#     dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
#     dict(type='mmdet.Resize', scale=(512, 512), keep_ratio=True),
#     dict(
#         type='mmdet.PackDetInputs',
#         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
#                    'scale_factor'))
# ]

# metainfo = dict(classes=('ship', ))

# train_dataloader = dict(
#     batch_size=2,
#     num_workers=2,
#     persistent_workers=True,
#     sampler=dict(type='DefaultSampler', shuffle=True),
#     batch_sampler=None,
#     dataset=dict(
#         type=dataset_type,
#         metainfo=metainfo,
#         data_root=data_root,
#         ann_file='train/train.json',
#         data_prefix=dict(img='train/images/'),
#         filter_cfg=dict(filter_empty_gt=True),
#         pipeline=train_pipeline,
#         backend_args=backend_args))
# val_dataloader = dict(
#     batch_size=1,
#     num_workers=2,
#     persistent_workers=True,
#     drop_last=False,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type=dataset_type,
#         metainfo=metainfo,
#         data_root=data_root,
#         ann_file='test/all/test.json',
#         data_prefix=dict(img='test/all/images/'),
#         test_mode=True,
#         pipeline=val_pipeline,
#         backend_args=backend_args))
# test_dataloader = val_dataloader

# val_evaluator = dict(type='RotatedCocoMetric', metric='bbox')

# test_evaluator = val_evaluator


# # dataset settings
# dataset_type = 'mmdet.CocoDataset'
# data_root = 'data/ssdd/'
# backend_args = None

# train_pipeline = [
#     dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
#     dict(
#         type='mmdet.LoadAnnotations',
#         with_bbox=True,
#         with_mask=True,
#         poly2mask=False),
#     dict(type='ConvertMask2BoxType', box_type='rbox'),
#     dict(type='mmdet.Resize', scale=(512, 512), keep_ratio=True),
#     dict(
#         type='mmdet.RandomFlip',
#         prob=0.75,
#         direction=['horizontal', 'vertical', 'diagonal']),
#     dict(type='mmdet.PackDetInputs')
# ]
# val_pipeline = [
#     dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
#     dict(type='mmdet.Resize', scale=(512, 512), keep_ratio=True),
#     # avoid bboxes being resized
#     dict(
#         type='mmdet.LoadAnnotations',
#         with_bbox=True,
#         with_mask=True,
#         poly2mask=False),
#     dict(type='ConvertMask2BoxType', box_type='qbox'),
#     dict(
#         type='mmdet.PackDetInputs',
#         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
#                    'scale_factor', 'instances'))
# ]
# test_pipeline = [
#     dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
#     dict(type='mmdet.Resize', scale=(512, 512), keep_ratio=True),
#     dict(
#         type='mmdet.PackDetInputs',
#         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
#                    'scale_factor'))
# ]

# metainfo = dict(classes=('ship', ))

# train_dataloader = dict(
#     batch_size=2,
#     num_workers=2,
#     persistent_workers=True,
#     sampler=dict(type='DefaultSampler', shuffle=True),
#     batch_sampler=None,
#     dataset=dict(
#         type=dataset_type,
#         metainfo=metainfo,
#         data_root=data_root,
#         ann_file='train/train.json',
#         data_prefix=dict(img='train/images/'),
#         filter_cfg=dict(filter_empty_gt=True),
#         pipeline=train_pipeline,
#         backend_args=backend_args))
# val_dataloader = dict(
#     batch_size=1,
#     num_workers=2,
#     persistent_workers=True,
#     drop_last=False,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type=dataset_type,
#         metainfo=metainfo,
#         data_root=data_root,
#         ann_file='test/all/test.json',
#         data_prefix=dict(img='test/all/images/'),
#         test_mode=True,
#         pipeline=val_pipeline,
#         backend_args=backend_args))
# test_dataloader = val_dataloader

# val_evaluator = dict(type='RotatedCocoMetric', metric='bbox')

# test_evaluator = val_evaluator
# dataset settings
dataset_type = 'DOTADataset'
data_root = '/root/shared-nvme/ssdd/'
backend_args = None

metainfo = dict(
    classes=('ship',),
    palette=[(220, 20, 60)]
)

train_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),

    # DOTA txt: x1 y1 x2 y2 x3 y3 x4 y4 class difficulty
    # 读入四点框 qbox
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),

    # Oriented R-CNN 训练使用旋转框 rbox
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),

    dict(type='mmdet.Resize', scale=(512, 512), keep_ratio=True),
    dict(
        type='mmdet.RandomFlip',
        prob=0.75,
        direction=['horizontal', 'vertical', 'diagonal']),
    dict(type='mmdet.PackDetInputs')
]

val_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
    dict(type='mmdet.Resize', scale=(512, 512), keep_ratio=True),

    # 验证/测试时也加载 GT，方便 DOTAMetric 计算 mAP
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),

    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

# 如果 test 集有标注并要计算 mAP，test_pipeline 直接使用 val_pipeline
test_pipeline = val_pipeline

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=None,
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='train/annfiles/',
        data_prefix=dict(img_path='train/images/'),
        img_suffix='jpg',
        diff_thr=100,
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='test/annfiles/',
        data_prefix=dict(img_path='test/images/'),
        img_suffix='jpg',
        diff_thr=100,
        test_mode=True,
        pipeline=val_pipeline))

test_dataloader = val_dataloader

val_evaluator = dict(type='DOTAMetric', metric='mAP',
                     iou_thrs=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
test_evaluator = val_evaluator