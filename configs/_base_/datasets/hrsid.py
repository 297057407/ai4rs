# # dataset settings
# dataset_type = 'mmdet.CocoDataset'
# data_root = 'data/HRSID_JPG/'
# backend_args = None

# train_pipeline = [
#     dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
#     dict(
#         type='mmdet.LoadAnnotations',
#         with_bbox=True,
#         with_mask=True,
#         poly2mask=False),
#     dict(type='ConvertMask2BoxType', box_type='rbox'),
#     dict(type='mmdet.Resize', scale=(800, 800), keep_ratio=True),
#     dict(type='mmdet.FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
#     dict(
#         type='mmdet.RandomFlip',
#         prob=0.75,
#         direction=['horizontal', 'vertical', 'diagonal']),
#     dict(type='mmdet.PackDetInputs')
# ]
# val_pipeline = [
#     dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
#     dict(type='mmdet.Resize', scale=(800, 800), keep_ratio=True),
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
#     dict(type='mmdet.Resize', scale=(800, 800), keep_ratio=True),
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
#         ann_file='annotations/train2017.json',
#         data_prefix=dict(img='JPEGImages/'),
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
#         ann_file='annotations/test2017.json',
#         data_prefix=dict(img='JPEGImages/'),
#         test_mode=True,
#         pipeline=val_pipeline,
#         backend_args=backend_args))
# test_dataloader = val_dataloader

# val_evaluator = dict(type='RotatedCocoMetric', metric='bbox')

# test_evaluator = val_evaluator

# dataset settings
dataset_type = 'DOTADataset'
data_root = '/root/shared-nvme/hrsid/'
backend_args = None

# 你的类别只有 ship
metainfo = dict(
    classes=('ship',),
    palette=[(220, 20, 60)]
)

# 你的图片如果是 .jpg，必须显式指定 img_suffix='jpg'
# 如果实际是 .png，就改成 img_suffix='png'
img_suffix = 'png'

train_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),

    # 读取 DOTA 格式四点框：
    # x1 y1 x2 y2 x3 y3 x4 y4 class difficult
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),

    # Oriented R-CNN 训练通常使用 rbox: cx, cy, w, h, angle
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),

    dict(type='mmdet.Resize', scale=(800, 800), keep_ratio=True),

    dict(
        type='mmdet.RandomFlip',
        prob=0.75,
        direction=['horizontal', 'vertical', 'diagonal']
    ),

    dict(type='mmdet.PackDetInputs')
]

val_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),

    dict(type='mmdet.Resize', scale=(800, 800), keep_ratio=True),

    # 验证集也读取 qbox，然后转 rbox
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),

    dict(
        type='mmdet.PackDetInputs',
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor'
        )
    )
]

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

        # 这里是训练集 txt 标注文件夹
        # 每张图对应一个同名 txt，例如:
        # JPEGImages/000001.jpg
        # annotations/train/000001.txt
        ann_file='trainsplit/labelTxt',

        # 这里是图片文件夹
        data_prefix=dict(img_path='trainsplit/images'),

        img_suffix=img_suffix,
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=train_pipeline,
    )
)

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

        # 这里是测试/验证集 txt 标注文件夹
        ann_file='testsplit/all/labelTxt_bak',

        data_prefix=dict(img_path='testsplit/all/images_bak'),

        img_suffix=img_suffix,
        test_mode=True,
        pipeline=val_pipeline,
    )
)

test_dataloader = val_dataloader

val_evaluator = dict(type='DOTAMetric', metric='mAP',
                     iou_thrs=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
test_evaluator = val_evaluator