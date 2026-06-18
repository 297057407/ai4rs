_base_ = [
    '../_base_/datasets/ssdd.py',
    '../_base_/schedules/schedule_6x.py',
    '../_base_/default_runtime.py'
]

# Oriented R-CNN + SARA for SSDD.
#
# SARA = Scattering-Axis Re-Alignment RoI Head.
# The scattering main axis is still estimated from HBOX proposal crops with the
# previously validated algorithm. The head then builds a second rotated RoI using
# the scattering axis and extracts a second RoI feature from FPN. The original
# proposal-angle feature and the scattering-axis-aligned feature are fused by a
# conservative quality-gated residual.
#
# Required code placement:
#   1. Put sara_standard_roi_head.py at:
#      mmdet/models/roi_heads/sara_standard_roi_head.py
#   2. Make sure your detector forwards imgs=batch_inputs to roi_head.loss,
#      roi_head.predict and roi_head.forward, as in your current edited code.

custom_imports = dict(
    imports=['mmdet.models.roi_heads.sara_standard_roi_head'],
    allow_failed_imports=False)

angle_version = 'le90'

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
    neck=dict(
        type='mmdet.FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=5),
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
            type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.SmoothL1Loss',
            beta=0.1111111111111111,
            loss_weight=1.0)),
    roi_head=dict(
        type='mmdet.SARAStandardRoIHead',

        # SARA core. Keep the axis estimator in the HBOX crop domain because
        # that is the domain where your current axis-estimation accuracy was
        # evaluated.
        sara_enable=True,
        sara_train_pos_only=True,
        sara_crop_size=32,
        sara_percentile=80.0,
        sara_inner_ratio=0.85,
        sara_center_sigma=0.35,
        sara_robust_iters=1,
        sara_robust_k=2.5,
        sara_chunk_size=512,
        sara_detach_axis=True,

        # Critical coordinate-alignment controls.
        # If the HBOX crop is resized to a square before axis estimation, keep
        # this True so the crop-coordinate angle is converted back to image
        # coordinates before RotatedRoIAlign.
        sara_hbox_axis_to_image=True,
        # Keep 1.0 if debug visualization shows the axis RoI long edge follows
        # the scattering axis. Use -1.0 only if the direction is mirrored by the
        # clockwise/counter-clockwise convention.
        sara_theta_sign=1.0,
        sara_theta_offset=0.0,
        sara_force_long_edge=True,
        sara_roi_scale=1.05,

        # Conservative residual feature fusion:
        #   F_out = F_p + gamma * gate(q) * (F_s - F_p)
        # sigmoid(-4) ~= 0.018, so training starts almost exactly from baseline.
        sara_gamma_init=-4.0,
        sara_gamma_max=1.0,
        sara_q_power=1.0,
        sara_use_q_sigmoid=True,
        sara_q_thr=0.35,
        sara_q_temp=0.10,

        # Optional monitoring. Disable after confirming the module is active.
        sara_log=True,
        sara_log_interval=50,
        sara_log_file='work_dirs/sara_ssdd/sara_log.csv',
        sara_log_rank0_only=True,

        # Invert DetDataPreprocessor normalization before estimating axes from
        # image crops. Keep synchronized with data_preprocessor mean/std.
        sara_img_mean=[123.675, 116.28, 103.53],
        sara_img_std=[58.395, 57.12, 57.375],

        bbox_roi_extractor=dict(
            type='RotatedSingleRoIExtractor',
            roi_layer=dict(
                type='RoIAlignRotated',
                out_size=7,
                sample_num=2,
                clockwise=True),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32]),
        bbox_head=dict(
            # Use the official Shared2FC head. SARA is now implemented at the
            # RoIHead/RoIAlign stage, so the bbox head does not need axis MLP,
            # angle loss, or image-crop logic.
            type='mmdet.Shared2FCBBoxHead',
            predict_box_type='rbox',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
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
                type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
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

optim_wrapper = dict(optimizer=dict(lr=0.005))
