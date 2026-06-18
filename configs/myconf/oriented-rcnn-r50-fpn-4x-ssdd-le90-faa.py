_base_ = [
    '../_base_/datasets/ssdd.py',
    '../_base_/schedules/schedule_4x.py',
    '../_base_/default_runtime.py'
]

# 如果你已经在 __init__.py 里注册并确认能导入，这段可以保留，也可以删掉。
# 保留它的好处是避免出现 "FAAHead is not in the registry" 或
# "FAAFusionFPN is not in the registry"。
custom_imports = dict(
    imports=[
        'mmrotate.models.necks.faafusion',
        'mmrotate.models.roi_heads.bbox_heads.faa_head'
    ],
    allow_failed_imports=False
)

angle_version = 'le90'

# 官方 FAA 配置中使用了 find_unused_parameters=True。
# 单卡训练一般影响不大，多卡 DDP 时建议保留。
find_unused_parameters = True

model = dict(
    type='mmdet.FasterRCNN',
    data_preprocessor=dict(
        type='mmdet.DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32,
        boxtype2tensor=False),

    backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),

    # 原 baseline:
    # neck=dict(
    #     type='mmdet.FPN',
    #     in_channels=[256, 512, 1024, 2048],
    #     out_channels=256,
    #     num_outs=5),
    #
    # 改为 FAAFusionFPN
    neck=dict(
        type='FAAFusionFPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=5,

        # 对 ResNet50 的 C2,C3,C4,C5 四层特征来说，FPN 自顶向下有 3 次融合：
        # P5 -> P4: add
        # P4 -> P3: add
        # P3 -> P2: faa
        # 也就是只在最高分辨率的低层融合处使用 FAAFusion。
        fusion_modes=['add', 'add', 'faa'],

        start_level=0,
        end_level=-1,

        # 为了和你原始 mmdet.FPN baseline 尽量保持一致，这里用 False。
        # 如果你想完全跟官方 FAA DOTA 配置一致，可以改成 add_extra_convs='on_input'。
        add_extra_convs=False,

        # m 是局部窗口大小；c_mid 是降维后的中间通道数。
        # 如果显存或速度压力大，可以先改成 dict(m=5, c_mid=32)。
        fam_cfg=dict(m=7, c_mid=64)),

    rpn_head=dict(
        type='OrientedRPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='mmdet.AnchorGenerator',
            scales=[8],
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64],
            use_box_type=True),
        bbox_coder=dict(
            type='MidpointOffsetCoder',
            angle_version=angle_version,
            target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
        loss_cls=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=True,
            loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.SmoothL1Loss',
            beta=0.1111111111111111,
            loss_weight=1.0)),

    roi_head=dict(
        type='mmdet.StandardRoIHead',
        bbox_roi_extractor=dict(
            type='RotatedSingleRoIExtractor',
            roi_layer=dict(
                type='RoIAlignRotated',
                out_size=7,
                sample_num=2,
                clockwise=True),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32]),

        # 原 baseline:
        # bbox_head=dict(type='mmdet.Shared2FCBBoxHead', ...)
        #
        # 改为 FAAHead
        bbox_head=dict(
            type='FAAHead',
            predict_box_type='rbox',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,

            # SSDD 是单类 ship 检测
            num_classes=1,

            reg_predictor_cfg=dict(type='mmdet.Linear'),
            cls_predictor_cfg=dict(type='mmdet.Linear'),

            bbox_coder=dict(
                type='DeltaXYWHTRBBoxCoder',
                angle_version=angle_version,
                norm_factor=None,
                edge_swap=True,
                proj_xy=True,
                target_means=(.0, .0, .0, .0, .0),
                target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),

            reg_class_agnostic=True,

            loss_cls=dict(
                type='mmdet.CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=1.0),
            loss_bbox=dict(
                type='mmdet.SmoothL1Loss',
                beta=1.0,
                loss_weight=1.0))),

    train_cfg=dict(
        rpn=dict(
            assigner=dict(
                type='mmdet.MaxIoUAssigner',
                pos_iou_thr=0.7,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                match_low_quality=True,
                ignore_iof_thr=-1,
                iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
            sampler=dict(
                type='mmdet.RandomSampler',
                num=256,
                pos_fraction=0.5,
                neg_pos_ub=-1,
                add_gt_as_proposals=False),
            allowed_border=0,
            pos_weight=-1,
            debug=False),

        rpn_proposal=dict(
            nms_pre=2000,
            max_per_img=2000,
            nms=dict(type='nms', iou_threshold=0.8),
            min_bbox_size=0),

        rcnn=dict(
            assigner=dict(
                type='mmdet.MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=False,
                iou_calculator=dict(type='RBboxOverlaps2D'),
                ignore_iof_thr=-1),
            sampler=dict(
                type='mmdet.RandomSampler',
                num=512,
                pos_fraction=0.25,
                neg_pos_ub=-1,
                add_gt_as_proposals=True),
            pos_weight=-1,
            debug=False)),

    test_cfg=dict(
        rpn=dict(
            nms_pre=2000,
            max_per_img=2000,
            nms=dict(type='nms', iou_threshold=0.8),
            min_bbox_size=0),

        rcnn=dict(
            nms_pre=2000,
            min_bbox_size=0,
            score_thr=0.05,
            nms=dict(type='nms_rotated', iou_threshold=0.1),
            max_per_img=2000)))

optim_wrapper = dict(
    optimizer=dict(lr=0.005)
)