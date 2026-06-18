

# #########embeding 
# _base_ = [
#     '../_base_/datasets/ssdd.py',
#     '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# # Oriented R-CNN + Scattering-Axis Prior Regression Head for SSDD.
# #
# # Version 1 idea:
# #   Do not use the previous weak residual feature alignment:
# #       F_out = F + gamma * q * Align(F, theta)
# #   Instead, estimate theta/q from proposal crops during forward and inject
# #   the quality-aware axis prior directly into bbox regression:
# #       axis_prior = [q*cos(2*theta), q*sin(2*theta), q]
# #       x_reg = x_reg + gamma_axis * MLP(axis_prior)
# #
# # Required code changes remain the same:
# # 1. mmdet/models/detectors/two_stage.py forwards imgs=batch_inputs to roi_head.
# # 2. mmdet/models/roi_heads/standard_roi_head.py forwards imgs/rois/saa_mask to bbox_head.
# # 3. Put the provided head file at:
# #    mmdet/models/roi_heads/bbox_heads/saa_bbox_head.py
# #
# # If SAAHead has already been imported in
# # mmdet/models/roi_heads/bbox_heads/__init__.py, custom_imports can be removed.
# custom_imports = dict(
#     imports=['mmdet.models.roi_heads.bbox_heads.saa_bbox_head'],
#     allow_failed_imports=False)

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             # SAAHead here is the Version-1 axis-prior regression head.
#             # It keeps Shared2FCBBoxHead structure, estimates proposal-level
#             # SAR scattering axes, and injects [q*cos2theta, q*sin2theta, q]
#             # into the bbox regression branch before fc_reg.
#             type='mmdet.SAAHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,

#             # Proposal-crop scattering-axis estimation parameters.
#             with_saa=True,
#             saa_crop_size=32,
#             saa_percentile=80.0,
#             saa_inner_ratio=0.85,
#             saa_center_sigma=0.35,
#             saa_robust_iters=1,
#             saa_robust_k=2.5,
#             saa_chunk_size=512,
#             saa_detach_axis=True,

#             # Version-1 core: quality-aware axis prior regression.
#             # The prior is [q*cos(2theta), q*sin(2theta), q].
#             # zero_init=True means training starts exactly from the original
#             # regressor, then learns how much to use the axis prior.
#             saa_axis_prior_hidden_channels=128,
#             saa_axis_prior_init_scale=1.0,
#             saa_axis_prior_zero_init=True,

#             # Monitor whether the axis-prior branch is really being used.
#             # gamma_axis is the learnable scale. The log also records the actual
#             # injected feature norm and delta/reg ratio, which are more useful
#             # than gamma_axis alone for judging whether the module takes effect.
#             saa_gamma_log=True,
#             saa_gamma_log_interval=50,
#             saa_gamma_log_file='work_dirs/saa_axis_prior_v1_gamma_log.csv',
#             saa_gamma_log_rank0_only=True,

#             # Optional crop-axis debug visualization. Keep False for normal
#             # training. Turn it on only for checking proposal crop axes.
#             saa_debug_vis=False,
#             saa_debug_dir='work_dirs/saa_axis_prior_v1_debug',
#             saa_debug_interval=200,
#             saa_debug_max_rois=8,
#             saa_debug_min_q=0.10,
#             saa_debug_max_saved=100,
#             saa_debug_line_width=2,
#             saa_debug_crop_scale=6,

#             # Invert DetDataPreprocessor normalization before estimating the
#             # scattering axis from image crops. Keep synchronized with mean/std.
#             saa_img_mean=[123.675, 116.28, 103.53],
#             saa_img_std=[58.395, 57.12, 57.375],

#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))




##############embeding+loss
# _base_ = [
#     '../_base_/datasets/ssdd.py',
#     '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# # Oriented R-CNN + SAA V2 for SSDD: Axis Prior Regression + Axis Consistency Loss.
# #
# # Version 2 idea:
# #   Keep V1 axis-prior regression:
# #       axis_prior = [q*cos(2*theta), q*sin(2*theta), q]
# #       x_reg = x_reg + gamma_axis * MLP(axis_prior)
# #   Add a quality-aware scattering-axis angle consistency loss on positive RoIs:
# #       L_axis = lambda * q^p * [1 - cos(2 * (angle_pred - theta))]
# #   The loss is used only when the proposal crop has a reliable axis, q >= thr.
# #
# # Required code changes remain the same:
# # 1. mmdet/models/detectors/two_stage.py forwards imgs=batch_inputs to roi_head.
# # 2. mmdet/models/roi_heads/standard_roi_head.py forwards imgs/rois/saa_mask to bbox_head.
# # 3. Put the provided head file at:
# #    mmdet/models/roi_heads/bbox_heads/saa_bbox_head.py
# #
# # If SAAHead has already been imported in
# # mmdet/models/roi_heads/bbox_heads/__init__.py, custom_imports can be removed.
# custom_imports = dict(
#     imports=['mmdet.models.roi_heads.bbox_heads.saa_bbox_head'],
#     allow_failed_imports=False)

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             # SAAHead here is the Version-2 axis-prior regression + axis-consistency head.
#             # It keeps Shared2FCBBoxHead structure, estimates proposal-level
#             # SAR scattering axes, and injects [q*cos2theta, q*sin2theta, q]
#             # into the bbox regression branch before fc_reg.
#             type='mmdet.SAAHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,

#             # Proposal-crop scattering-axis estimation parameters.
#             with_saa=True,
#             saa_crop_size=32,
#             saa_percentile=80.0,
#             saa_inner_ratio=0.85,
#             saa_center_sigma=0.35,
#             saa_robust_iters=1,
#             saa_robust_k=2.5,
#             saa_chunk_size=512,
#             saa_detach_axis=True,

#             # V1 component kept in V2: quality-aware axis prior regression.
#             # The prior is [q*cos(2theta), q*sin(2theta), q].
#             # zero_init=True means training starts exactly from the original
#             # regressor, then learns how much to use the axis prior.
#             saa_axis_prior_hidden_channels=128,
#             saa_axis_prior_init_scale=1.0,
#             saa_axis_prior_zero_init=True,

#             # Version-2 core: q-weighted scattering-axis angle consistency loss.
#             # This explicitly guides decoded rotated-box angle prediction toward
#             # the reliable SAR scattering main axis, while low-q axes are ignored.
#             saa_axis_loss=True,
#             saa_axis_loss_weight=0.05,
#             # saa_axis_loss_q_thr=0.30,
#             saa_axis_loss_q_thr=0.50,
#             saa_axis_loss_q_power=1.0,
#             saa_axis_loss_log=True,
#             saa_axis_loss_log_interval=50,
#             saa_axis_loss_log_file='work_dirs/saa_axis_prior_v2_axis_loss_log2.csv',
#             saa_axis_loss_log_rank0_only=True,

#             # Monitor whether the axis-prior branch is really being used.
#             # gamma_axis is the learnable scale. The log also records the actual
#             # injected feature norm and delta/reg ratio, which are more useful
#             # than gamma_axis alone for judging whether the module takes effect.
#             saa_gamma_log=True,
#             saa_gamma_log_interval=50,
#             saa_gamma_log_file='work_dirs/saa_axis_prior_v2_gamma_log2.csv',
#             saa_gamma_log_rank0_only=True,

#             # Optional crop-axis debug visualization. Keep False for normal
#             # training. Turn it on only for checking proposal crop axes.
#             saa_debug_vis=False,
#             saa_debug_dir='work_dirs/saa_axis_prior_v2_debug',
#             saa_debug_interval=200,
#             saa_debug_max_rois=8,
#             saa_debug_min_q=0.10,
#             saa_debug_max_saved=100,
#             saa_debug_line_width=2,
#             saa_debug_crop_scale=6,

#             # Invert DetDataPreprocessor normalization before estimating the
#             # scattering axis from image crops. Keep synchronized with mean/std.
#             saa_img_mean=[123.675, 116.28, 103.53],
#             saa_img_std=[58.395, 57.12, 57.375],

#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))



######################只引导角度
# _base_ = [
#     '../_base_/datasets/ssdd.py',
#     '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# Oriented R-CNN + Simple Scattering-Axis Angle Correction Head for SSDD.
#
# V3-simple idea:
#   Do not use the previous weak residual feature alignment:
#       F_out = F + gamma * q * Align(F, theta)
#   Instead, estimate theta/q from proposal crops during forward and inject
#   the quality-aware axis angle directly into bbox regression:
#       axis_prior = [q*cos(2*theta), q*sin(2*theta), q]
#       bbox_pred[..., 4::5] += gamma_angle * MLP(axis_prior)
#
# Required code changes remain the same:
# 1. mmdet/models/detectors/two_stage.py forwards imgs=batch_inputs to roi_head.
# 2. mmdet/models/roi_heads/standard_roi_head.py forwards imgs/rois/saa_mask to bbox_head.
# 3. Put the provided head file at:
#    mmdet/models/roi_heads/bbox_heads/saa_bbox_head.py
#
# If SAAHead has already been imported in
# mmdet/models/roi_heads/bbox_heads/__init__.py, custom_imports can be removed.
# custom_imports = dict(
#     imports=['mmdet.models.roi_heads.bbox_heads.saa_bbox_head'],
#     allow_failed_imports=False)

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             # SAAHead here is the V3-simple axis-angle correction head.
#             # It keeps Shared2FCBBoxHead structure, estimates proposal-level
#             # SAR scattering axes, and adds MLP([q*cos2theta, q*sin2theta, q])
#             # only to bbox_pred's angle component after fc_reg.
#             type='mmdet.SAAHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,

#             # Proposal-crop scattering-axis estimation parameters.
#             with_saa=True,
#             saa_crop_size=32,
#             saa_percentile=80.0,
#             saa_inner_ratio=0.85,
#             saa_center_sigma=0.35,
#             saa_robust_iters=1,
#             saa_robust_k=2.5,
#             saa_chunk_size=512,
#             saa_detach_axis=True,

#             # V3-simple core: quality-aware scattering-axis angle correction.
#             # The prior is [q*cos(2theta), q*sin(2theta), q].
#             # The MLP outputs one scalar and adds it only to bbox_pred angle
#             # column, so dx/dy/dw/dh are not directly disturbed.
#             saa_axis_angle_hidden_channels=128,
#             saa_axis_angle_init_scale=1.0,
#             saa_axis_angle_zero_init=True,

#             # Monitor whether the angle-only correction branch is really being used.
#             # Important columns in the csv:
#             # gamma_angle, q_mean_pos, valid_ratio,
#             # angle_delta_encoded_abs_mean, angle_delta_decoded_deg_mean,
#             # bbox_angle_base_abs_mean, bbox_angle_final_abs_mean,
#             # delta_angle_ratio.
#             saa_angle_log=True,
#             saa_angle_log_interval=50,
#             saa_angle_log_file='work_dirs/saa_axis_angle_simple_v3_log.csv',
#             saa_angle_log_rank0_only=True,

#             # Optional crop-axis debug visualization. Keep False for normal
#             # training. Turn it on only for checking proposal crop axes.
#             saa_debug_vis=False,
#             saa_debug_dir='work_dirs/saa_axis_angle_simple_v3_debug',
#             saa_debug_interval=200,
#             saa_debug_max_rois=8,
#             saa_debug_min_q=0.10,
#             saa_debug_max_saved=100,
#             saa_debug_line_width=2,
#             saa_debug_crop_scale=6,

#             # Invert DetDataPreprocessor normalization before estimating the
#             # scattering axis from image crops. Keep synchronized with mean/std.
#             saa_img_mean=[123.675, 116.28, 103.53],
#             saa_img_std=[58.395, 57.12, 57.375],

#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))



################高斯注意力
# _base_ = [
#     '../_base_/datasets/ssdd.py',
#     '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# # Oriented R-CNN + SAA bounded elliptical Gaussian-attention shared head for SSDD.
# #
# # Version idea:
# #   Estimate proposal-level SAR scattering axis from model-forward proposal crops.
# #   Build an elliptical Gaussian attention map in the image coordinate system and
# #   sample it to each 7x7 RoI feature grid. Fuse it before Shared2FC:
# #       A_axis(p) = exp(-0.5*((d_parallel/sigma_parallel)^2 +
# #                             (d_perp/sigma_perp)^2))
# #       gamma_attn = gamma_max * sigmoid(raw_gamma)
# #       F_out = F + gamma_attn * q * A_axis * F
# #   Since this is before Shared2FC, the enhanced feature is used by both
# #   classification and rotated bbox regression. No hard angle loss is used.
# #
# # Required code changes remain the same:
# # 1. mmdet/models/detectors/two_stage.py forwards imgs=batch_inputs to roi_head.
# # 2. mmdet/models/roi_heads/standard_roi_head.py forwards imgs/rois/saa_mask to bbox_head.
# # 3. Put the provided head file at:
# #    mmdet/models/roi_heads/bbox_heads/saa_bbox_head.py
# #
# # If SAAHead has already been imported in
# # mmdet/models/roi_heads/bbox_heads/__init__.py, custom_imports can be removed.
# custom_imports = dict(
#     imports=['mmdet.models.roi_heads.bbox_heads.saa_bbox_head'],
#     allow_failed_imports=False)

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             # SAAHead here is the shared Gaussian-axis-attention head.
#             # It estimates proposal-level SAR scattering axes, builds a
#             # q-weighted bounded elliptical Gaussian attention map on the 7x7 RoI
#             # feature grid, and fuses it before Shared2FC.
#             type='mmdet.SAAHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,

#             # Proposal-crop scattering-axis estimation parameters.
#             with_saa=True,
#             saa_crop_size=32,
#             saa_percentile=80.0,
#             saa_inner_ratio=0.85,
#             saa_center_sigma=0.35,
#             saa_robust_iters=1,
#             saa_robust_k=2.5,
#             saa_chunk_size=512,
#             saa_detach_axis=True,

#             # Shared SAA Gaussian Attention core.
#             # Attention is built in image coordinates and sampled to 7x7 RoI
#             # features, then fused before Shared2FC:
#             #   F_out = F + gamma_attn * q * A_axis * F
#             saa_gaussian_attn=True,
#             # Bounded gamma prevents the shared attention from growing too strong.
#             # The previous unbounded shared attention reached gamma > 1 and harmed mAP.
#             # Here gamma_attn = gamma_max * sigmoid(raw_gamma).
#             saa_gaussian_attn_init_gamma=0.03,
#             saa_gaussian_gamma_max=0.20,
#             # Elliptical Gaussian: long axis follows the estimated scattering axis,
#             # while the short axis controls perpendicular bandwidth.
#             saa_gaussian_sigma_perp_ratio=0.25,
#             saa_gaussian_sigma_parallel_ratio=0.60,
#             saa_gaussian_min_sigma=1.0,

#             # Log module activity. Main useful columns:
#             # gamma_attn, gamma_raw, gamma_max, q_mean_pos, valid_ratio, attn_mean,
#             # eff_scale_mean, delta_feat_ratio.
#             saa_attn_log=True,
#             saa_attn_log_interval=50,
#             saa_attn_log_file='work_dirs/saa_gaussian_attention_ellipse_bounded_log.csv',
#             saa_attn_log_rank0_only=True,

#             # Save sparse correct-coordinate visualizations:
#             # hbox crop, RoI-aligned crop, aligned attention heatmap, and overlay. This is intentionally sparse to limit I/O.
#             saa_debug_vis=True,
#             saa_debug_dir='work_dirs/saa_gaussian_attention_ellipse_bounded_vis',
#             saa_debug_interval=500,
#             saa_debug_max_rois=4,
#             saa_debug_min_q=0.30,
#             saa_debug_max_saved=40,
#             saa_debug_line_width=2,
#             saa_debug_crop_scale=6,

#             # Invert DetDataPreprocessor normalization before estimating the
#             # scattering axis from image crops. Keep synchronized with mean/std.
#             saa_img_mean=[123.675, 116.28, 103.53],
#             saa_img_std=[58.395, 57.12, 57.375],

#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))

# # Recommended output directory for this experiment.
# # This version keeps shared attention but constrains its strength; if mAP still
# # drops, the next safer ablation is reg-only two-path attention.
# work_dir = 'work_dirs/oriented_rcnn_saa_gaussian_attention_ellipse_bounded_ssdd'




#############旋转框估计主轴
# _base_ = [
#     '../_base_/datasets/ssdd.py',
#     '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# Oriented R-CNN + SAA V1-RotatedMask for SSDD.
#
# This version keeps the current best V1 mechanism unchanged:
#       axis_prior = [q*cos(2*theta), q*sin(2*theta), q]
#       x_reg = x_reg + gamma_axis * MLP(axis_prior)
#
# The only algorithmic change is the source of theta/q:
#   old V1: estimate theta/q on the whole proposal hbox crop.
#   this version: still sample the hbox crop for stable image coordinates,
#                 but multiply the axis weight map by the rotated proposal mask
#                 when RoIs are [batch,cx,cy,w,h,angle].
# This aims to suppress harbor/background pixels while preserving the V1 soft
# scattering-axis prior regression.
#
# Required code changes remain the same:
# 1. mmdet/models/detectors/two_stage.py forwards imgs=batch_inputs to roi_head.
# 2. mmdet/models/roi_heads/standard_roi_head.py forwards imgs/rois/saa_mask to bbox_head.
# 3. Put the provided head file at:
#    mmdet/models/roi_heads/bbox_heads/saa_bbox_head.py
#
# If SAAHead has already been imported in
# mmdet/models/roi_heads/bbox_heads/__init__.py, custom_imports can be removed.


# custom_imports = dict(
#     imports=['mmdet.models.roi_heads.bbox_heads.saa_bbox_head'],
#     allow_failed_imports=False)

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             # SAAHead here is the Version-1 axis-prior regression head.
#             # It keeps Shared2FCBBoxHead structure, estimates proposal-level
#             # SAR scattering axes, and injects [q*cos2theta, q*sin2theta, q]
#             # into the bbox regression branch before fc_reg.
#             type='mmdet.SAAHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,

#             # Proposal-crop scattering-axis estimation parameters.
#             with_saa=True,
#             saa_crop_size=32,
#             saa_percentile=80.0,
#             saa_inner_ratio=0.85,
#             saa_center_sigma=0.35,
#             saa_robust_iters=1,
#             saa_robust_k=2.5,
#             saa_chunk_size=512,
#             saa_detach_axis=True,

#             # New in this version: rotated/masked proposal crop for axis estimation.
#             # The image patch is sampled on the enclosing hbox, but the second-
#             # moment weight map is multiplied by the rotated proposal mask.
#             # If rois are hboxes instead of rboxes, this automatically falls back
#             # to the original V1 hbox crop, and rbox_ratio in the log will be 0.
#             saa_use_rotated_mask=True,
#             saa_rotated_mask_soft=True,
#             saa_rotated_mask_softness=1.0,

#             # Log whether rotated masking is effective compared with old hbox axes.
#             saa_mask_log=True,
#             saa_mask_log_interval=50,
#             saa_mask_log_file='work_dirs/saa_axis_prior_v1_rotated_mask_crop_log.csv',
#             saa_mask_log_rank0_only=True,

#             # Version-1 core: quality-aware axis prior regression.
#             # The prior is [q*cos(2theta), q*sin(2theta), q].
#             # zero_init=True means training starts exactly from the original
#             # regressor, then learns how much to use the axis prior.
#             saa_axis_prior_hidden_channels=128,
#             saa_axis_prior_init_scale=1.0,
#             saa_axis_prior_zero_init=True,

#             # Monitor whether the axis-prior branch is really being used.
#             # gamma_axis is the learnable scale. The log also records the actual
#             # injected feature norm and delta/reg ratio, which are more useful
#             # than gamma_axis alone for judging whether the module takes effect.
#             saa_gamma_log=True,
#             saa_gamma_log_interval=50,
#             saa_gamma_log_file='work_dirs/saa_axis_prior_v1_rotated_mask_gamma_log.csv',
#             saa_gamma_log_rank0_only=True,

#             # Optional crop-axis debug visualization. Keep False for normal
#             # training. Turn it on only for checking proposal crop axes.
#             saa_debug_vis=False,
#             saa_debug_dir='work_dirs/saa_axis_prior_v1_rotated_mask_debug',
#             saa_debug_interval=200,
#             saa_debug_max_rois=8,
#             saa_debug_min_q=0.10,
#             saa_debug_max_saved=100,
#             saa_debug_line_width=2,
#             saa_debug_crop_scale=6,

#             # Invert DetDataPreprocessor normalization before estimating the
#             # scattering axis from image crops. Keep synchronized with mean/std.
#             saa_img_mean=[123.675, 116.28, 103.53],
#             saa_img_std=[58.395, 57.12, 57.375],

#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))




######验证v1
# _base_ = [
#     '../_base_/datasets/ssdd.py',
#     '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# # Oriented R-CNN + SARA-STABLE for SSDD.
# #
# # SARA-STABLE = regression-only, reference-consistent Scattering-Axis Re-Alignment RoI Head.
# # The scattering main axis is still estimated from HBOX proposal crops with the
# # previously validated algorithm. The head then builds a second rotated RoI using
# # the scattering axis and extracts a second RoI feature from FPN. The original
# # proposal-angle feature and the scattering-axis-aligned feature are fused by a
# # conservative quality-gated residual.
# #
# # Required code placement:
# #   1. Put sara_standard_roi_head.py at:
# #      mmdet/models/roi_heads/sara_standard_roi_head.py
# #   2. Make sure your detector forwards imgs=batch_inputs to roi_head.loss,
# #      roi_head.predict and roi_head.forward, as in your current edited code.

# custom_imports = dict(
#     imports=['mmdet.models.roi_heads.sara_standard_roi_head'],
#     allow_failed_imports=False)

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.SARAStableRoIHead',

#         # SARA core. Keep the axis estimator in the HBOX crop domain because
#         # that is the domain where your current axis-estimation accuracy was
#         # evaluated.
#         sara_enable=True,
#         sara_train_pos_only=True,
#         sara_crop_size=32,
#         sara_percentile=80.0,
#         sara_inner_ratio=0.85,
#         sara_center_sigma=0.35,
#         sara_robust_iters=1,
#         sara_robust_k=2.5,
#         sara_chunk_size=512,
#         sara_detach_axis=True,

#         # Critical coordinate-alignment controls.
#         # If the HBOX crop is resized to a square before axis estimation, keep
#         # this True so the crop-coordinate angle is converted back to image
#         # coordinates before RotatedRoIAlign.
#         sara_hbox_axis_to_image=True,
#         # Keep 1.0 if debug visualization shows the axis RoI long edge follows
#         # the scattering axis. Use -1.0 only if the direction is mirrored by the
#         # clockwise/counter-clockwise convention.
#         sara_theta_sign=1.0,
#         sara_theta_offset=0.0,
#         sara_force_long_edge=True,
#         sara_roi_scale=1.00,

#         # Stable SARA v2 switches.  Only regression uses the scattering-axis
#         # reference; classification stays on original proposal features.
#         # The bbox target/decoding reference is also replaced by the same
#         # scattering-axis RoI for selected high-quality samples.
#         sara_stable_enable=True,
#         sara_consistent_reference=True,
#         sara_ref_q_thr=0.65,
#         sara_ref_min_aspect=1.20,
#         sara_ref_max_angle_delta=1.0471975512,  # 60 deg
#         sara_ref_train_pos_only=True,
#         sara_ref_test_enable=True,
#         sara_reg_feature_mode='switch',
#         sara_reg_blend_gamma_init=-2.0,
#         sara_reg_blend_gamma_max=0.50,
#         sara_stable_log=True,
#         sara_stable_log_interval=50,
#         sara_stable_log_file='work_dirs/sara_stable_ssdd/sara_stable_log.csv',

#         # Conservative residual feature fusion:
#         #   F_out = F_p + gamma * gate(q) * (F_s - F_p)
#         # sigmoid(-4) ~= 0.018, so training starts almost exactly from baseline.
#         sara_gamma_init=-4.0,
#         sara_gamma_max=1.0,
#         sara_q_power=1.0,
#         sara_use_q_sigmoid=True,
#         sara_q_thr=0.65,
#         sara_q_temp=0.08,

#         # Optional monitoring. Disable after confirming the module is active.
#         sara_log=False,
#         sara_log_interval=50,
#         sara_log_file='work_dirs/sara_stable_ssdd/sara_log.csv',
#         sara_log_rank0_only=True,

#         # Invert DetDataPreprocessor normalization before estimating axes from
#         # image crops. Keep synchronized with data_preprocessor mean/std.
#         sara_img_mean=[123.675, 116.28, 103.53],
#         sara_img_std=[58.395, 57.12, 57.375],

#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             # Use the official Shared2FC head. SARA is now implemented at the
#             # RoIHead/RoIAlign stage, so the bbox head does not need axis MLP,
#             # angle loss, or image-crop logic.
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))


###################特征对其
# _base_ = [
#     '../_base_/datasets/ssdd.py', '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss',
#             use_sigmoid=True,
#             loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',

#         # ------------------------------------------------------------------
#         # SAG-RoIAlign
#         # ------------------------------------------------------------------
#         # Scattering-Axis Guided Rotated RoI Alignment.
#         #
#         # It keeps the original Oriented R-CNN training/testing pipeline:
#         #   - no sampler change
#         #   - no assigner change
#         #   - no bbox_head change
#         #   - no loss change
#         #   - no NMS change
#         #
#         # It only changes the RoI feature extraction stage:
#         #   Fr = RotRoIAlign(X, roi(theta_r))
#         #   Fs = RotRoIAlign(X, roi(theta_a))
#         #   Fo = Conv1x1(Concat[Fr, Fs])
#         # ------------------------------------------------------------------
#         sag_cfg=dict(
#             enabled=True,

#             # The detector uses le90.
#             angle_version=angle_version,

#             # inner090_pct80_center035_robust1
#             inner_ratio=0.90,
#             percentile=80.0,
#             center_sigma=0.35,
#             robust_iters=1,
#             robust_k=2.5,

#             # theta_a = wrap_le90(theta_r + alpha * clip(delta, +-theta_max))
#             alpha=1.0,
#             theta_max_deg=30.0,

#             # For RoIAlignRotated(clockwise=True), angle_sign=1.0 is the
#             # default choice. If visualization shows the corrected RoI rotates
#             # in the opposite direction, try angle_sign=-1.0.
#             angle_sign=-1.0,

#             # 0 means every valid estimated axis is used.
#             # Try 0.02 or 0.05 if noisy low-rho RoIs hurt performance.
#             min_rho=0.0,

#             # -1 means processing all RoIs.
#             # If training/validation is too slow, try 512 or 1000.
#             max_axis_rois=-1,


#             crop_chunk_size=64,
#             # Same as data_preprocessor. Used to approximately de-normalize
#             # imgs before estimating SAR scattering response.
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],
#             eps=1e-6,

#             # Monitoring.
#             monitor_cfg=dict(
#                 log_stats=True,

#                 # Save a few visualization crops during training.
#                 vis_enabled=True,
#                 vis_dir='./work_dirs/ssdd_sag_roialign/sag_vis',

#                 # Do not save too frequently.
#                 vis_interval=500,
#                 vis_start_iter=0,
#                 vis_max_per_iter=4,

#                 # Only visualize relatively reliable axes.
#                 vis_min_rho=0.02,

#                 # Usually training visualization is enough.
#                 vis_train_only=True)),
#         # ------------------------------------------------------------------

#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss',
#                 beta=1.0,
#                 loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))



# _base_ = [
#     '../_base_/datasets/ssdd.py', '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss',
#             use_sigmoid=True,
#             loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',

#         # ---------------------------------------------------------------
#         # SAG-RoIAlign with long-axis-aware angle correction
#         # ---------------------------------------------------------------
#         sag_cfg=dict(
#             enabled=True,
#             angle_version=angle_version,

#             # inner090_pct80_center035_robust1
#             inner_ratio=0.90,
#             percentile=80.0,
#             center_sigma=0.35,
#             robust_iters=1,
#             robust_k=2.5,

#             # theta_long_a =
#             #   wrap_le90(theta_r_long + alpha * clip(theta_s - theta_r_long))
#             # then convert theta_long_a back to bbox theta convention.
#             alpha=1.0,
#             theta_max_deg=30.0,

#             # Keep 1.0. angle_sign=-1.0 already caused large performance drop.
#             angle_sign=1.0,

#             # 0 means every valid estimated axis is used.
#             # After confirming visualization, try 0.02 or 0.05 if needed.
#             min_rho=0.0,

#             # -1 means process all RoIs.
#             max_axis_rois=-1,

#             # Batch size for original-pixel crop estimation.
#             # This is not crop size.
#             crop_chunk_size=64,

#             # Same as data_preprocessor.
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],
#             eps=1e-6,

#             # Visualization and logging.
#             monitor_cfg=dict(
#                 log_stats=True,
#                 vis_enabled=True,
#                 vis_dir='./work_dirs/ssdd_sag_roialign_longaxis/sag_vis_debug',
#                 vis_interval=50,
#                 vis_start_iter=0,
#                 vis_max_per_iter=8,
#                 vis_min_rho=0.0,
#                 vis_train_only=True)),
#         # ---------------------------------------------------------------

#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss',
#                 beta=1.0,
#                 loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))

#########################双视角 略微有效
# _base_ = [
#     '../_base_/datasets/ssdd.py', '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss',
#             use_sigmoid=True,
#             loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',

#         # ---------------------------------------------------------------
#         # Dual-view Consistency SAG-RoIAlign
#         # ---------------------------------------------------------------
#         # HBox-view axis: keeps complete crop context but may include clutter.
#         # Proposal-view axis: soft proposal-guided axis, focuses on candidate
#         # object while tolerating proposal offset.
#         # Only when the two axes are close, theta_prop is used for RoIAlign.
#         sag_cfg=dict(
#             enabled=True,
#             angle_version=angle_version,

#             # inner090_pct80_center035_robust1
#             inner_ratio=0.90,
#             percentile=80.0,
#             center_sigma=0.35,
#             robust_iters=1,
#             robust_k=2.5,

#             # Dual-view reliability check.
#             consistency_enabled=True,
#             consistency_thr_deg=15.0,
#             proposal_prior='soft',
#             proposal_expand_long=1.30,
#             proposal_expand_short=1.60,

#             # theta_long_a =
#             #   wrap_le90(theta_r_long + alpha * clip(theta_s - theta_r_long))
#             # where theta_s is theta_prop after HBox/proposal consistency check.
#             alpha=1.0,
#             theta_max_deg=30.0,

#             # Keep 1.0. angle_sign=-1.0 already caused large performance drop.
#             angle_sign=1.0,

#             # 0 means every valid and consistent estimated axis is used.
#             min_rho=0.0,

#             # -1 means process all RoIs.
#             max_axis_rois=-1,

#             # Batch size for original-pixel crop estimation.
#             # This is not crop size.
#             crop_chunk_size=64,

#             # Same as data_preprocessor.
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],
#             eps=1e-6,

#             # Visualization and logging.
#             monitor_cfg=dict(
#                 log_stats=True,
#                 vis_enabled=True,
#                 vis_dir='./work_dirs/ssdd_dualview_sag_roialign/sag_vis_debug',
#                 # Save much fewer images: about once every two epochs.
#                 vis_interval=100,
#                 vis_start_iter=0,
#                 vis_max_per_iter=3,
#                 # Randomly sample from valid RoIs instead of always taking the
#                 # first/highest-quality looking examples.
#                 vis_random=True,
#                 vis_min_rho=0.0,
#                 vis_train_only=True)),
#         # ---------------------------------------------------------------

#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss',
#                 beta=1.0,
#                 loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))



####新创新v1
# _base_ = [
#     '../_base_/datasets/ssdd.py',
#     '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss',
#             use_sigmoid=True,
#             loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',

#         # ---------------------------------------------------------------
#         # SPG: Proposal-guided Scattering Prior for SAR rotated detection
#         # ---------------------------------------------------------------
#         # Kept physics path:
#         #   proposal rbox + gray pixels -> log1p response -> narrow proposal
#         #   soft prior -> high-response activation -> weighted second moment
#         #   -> theta_s, rho, eta, delta_s.
#         # Removed old SAG path:
#         #   no HBox axis, no dual-view consistency, no robust refinement,
#         #   no axis_rois, no second RoIAlign, no center Gaussian.
#         spg_cfg=dict(
#             enabled=True,
#             angle_version=angle_version,

#             # Prior vector:
#             # [sin(2d), cos(2d), rho, eta, log(aspect),
#             #  rho*sin(2d), rho*cos(2d), valid]
#             prior_dim=8,

#             # Same as data_preprocessor for de-normalization.
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],
#             eps=1e-6,

#             # Narrow proposal soft window. It assumes late proposals are good;
#             # therefore it avoids the old wide background-tolerant setting.
#             proposal_expand_long=1.10,
#             proposal_expand_short=1.20,

#             # High-response activation. mean_std avoids per-RoI sorting and is
#             # usually faster/stabler than percentile on many proposals.
#             activation='mean_std',
#             activation_std_scale=0.5,
#             percentile=80.0,
#             min_act_pixels=3,

#             # Efficiency. During training process all sampled RoIs so both
#             # images in a batch receive valid physics priors. During testing,
#             # only the first K score-sorted proposals are processed.
#             crop_chunk_size=64,
#             train_max_prior_rois=-1,
#             test_max_prior_rois=512,

#             # Safe but active use of physics prior. gate_last_init_std avoids
#             # a dead zero gate while gamma_init keeps the initial perturbation
#             # close to baseline.
#             use_feature_modulation=True,
#             gamma_init=0.5,
#             gate_last_init_std=1e-3,
#             prior_hidden_channels=64,

#             # Train the quality head, but do not use it for inference score
#             # calibration yet. Enable quality_score_power=0.25 only after
#             # q_pos_mean is clearly higher than q_neg_mean in logs.
#             use_quality_head=True,
#             quality_hidden_channels=256,
#             quality_loss_weight=0.10,
#             quality_neg_weight=0.05,
#             quality_score_power=0.0,

#             # Log only diagnostic scalars; these keys are not optimized.
#             log_stats=True),
#         # ---------------------------------------------------------------

#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(0.0, 0.0, 0.0, 0.0, 0.0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss',
#                 beta=1.0,
#                 loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(
#     type='OptimWrapper',
#     optimizer=dict(type='SGD', lr=0.005, momentum=0.9, weight_decay=0.0001),
#     clip_grad=dict(max_norm=35, norm_type=2))


#####新创新v2
# _base_ = [
#     '../_base_/datasets/ssdd.py',
#     '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# # SPG-V3: regression-only scattering prior + confidence-gated angle residual.
# # Copy spg_standard_roi_head_v3.py to mmdet/models/roi_heads/standard_roi_head.py
# # or register/import it before using this config.

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss',
#             use_sigmoid=True,
#             loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',

#         # ---------------------------------------------------------------
#         # SPG: Proposal-guided Scattering Prior for SAR rotated detection
#         # ---------------------------------------------------------------
#         # Kept physics path:
#         #   proposal rbox + gray pixels -> log1p response -> narrow proposal
#         #   soft prior -> high-response activation -> weighted second moment
#         #   -> theta_s, rho, eta, delta_s.
#         # Removed old SAG path:
#         #   no HBox axis, no dual-view consistency, no robust refinement,
#         #   no axis_rois, no second RoIAlign, no center Gaussian.
#         spg_cfg=dict(
#             enabled=True,
#             angle_version=angle_version,

#             # Prior vector:
#             # [sin(2d), cos(2d), rho, eta, log(aspect),
#             #  rho*sin(2d), rho*cos(2d), valid]
#             prior_dim=8,

#             # Same as data_preprocessor for de-normalization.
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],
#             eps=1e-6,

#             # Narrow proposal soft window. It assumes late proposals are good;
#             # therefore it avoids the old wide background-tolerant setting.
#             proposal_expand_long=1.10,
#             proposal_expand_short=1.20,

#             # High-response activation. mean_std avoids per-RoI sorting and is
#             # usually faster/stabler than percentile on many proposals.
#             activation='mean_std',
#             activation_std_scale=0.5,
#             percentile=80.0,
#             min_act_pixels=3,

#             # Efficiency. During training process all sampled RoIs so both
#             # images in a batch receive valid physics priors. During testing,
#             # only the first K score-sorted proposals are processed.
#             crop_chunk_size=64,
#             train_max_prior_rois=-1,
#             # Prefer mAP over speed in V3. If validation becomes too slow, set
#             # this back to 512.
#             test_max_prior_rois=1024,

#             # V3 key design: localization-oriented SPG. Classification keeps
#             # the original RoI feature; regression receives SPG-modulated
#             # features. This avoids using SAR scattering priors to perturb class
#             # ranking, while still letting them improve box localization.
#             branch_mode='reg_only',
#             use_feature_modulation=True,
#             gamma_init=0.5,
#             gate_last_init_std=1e-3,
#             prior_hidden_channels=64,

#             # V3 adds a tiny confidence-gated angle residual to bbox_pred. It is
#             # not old SAG: no second RoIAlign and no hard angle replacement. The
#             # residual is learned through bbox regression and is limited to a
#             # small range to avoid over-correcting noisy scattering axes.
#             use_angle_residual=True,
#             angle_residual_max_deg=8.0,
#             angle_alpha_init=0.20,
#             angle_hidden_channels=128,
#             angle_head_last_init_std=1e-4,
#             angle_residual_reg_weight=0.005,

#             # Quality head is now proven to separate q_pos/q_neg, so enable a
#             # mild score calibration. Keep it weaker than 0.25 by default because
#             # q=0.25 improved AP75/AP80 but hurt AP90 in the previous test.
#             use_quality_head=True,
#             quality_hidden_channels=256,
#             quality_loss_weight=0.10,
#             quality_neg_weight=0.05,
#             quality_score_power=0.15,

#             # Log only diagnostic scalars; these keys are not optimized.
#             log_stats=True),
#         # ---------------------------------------------------------------

#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(0.0, 0.0, 0.0, 0.0, 0.0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss',
#                 beta=1.0,
#                 loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(
#     type='OptimWrapper',
#     optimizer=dict(type='SGD', lr=0.005, momentum=0.9, weight_decay=0.0001),
#     clip_grad=dict(max_norm=35, norm_type=2))



#############单纯角度修正
# _base_ = [
#     '../_base_/datasets/ssdd.py', '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# # Optimized LQSA-RAlign notes:
# # 1) The scattering axis is still estimated from original image pixels.
# # 2) This optimized version uses image-level integral moment maps instead of
# #    per-RoI crop/padding/sort, so it avoids the main training bottleneck.
# # 3) rho < 0.5 is treated as low quality and does not modify proposal angle.
# # 4) The learnable gate only uses minimal descriptors: rho and |dtheta|/theta_max.
# # 5) Only one Rotated RoIAlign is used; bbox head/loss/predict stay unchanged.
# # 6) The scattering axis is a visual long-axis direction. MMRotate rbox theta
# #    commonly denotes the w-side direction, so bbox_angle_is_long_axis is set
# #    to False by default. This converts proposal theta -> long-axis theta for
# #    residual correction, then converts back to bbox theta before RAlign.

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         sag_cfg=dict(
#             enabled=True,
#             angle_version=angle_version,

#             # Optimized original-pixel axis estimator. It does NOT resize RoIs,
#             # and does NOT materialize per-RoI crops. It builds full-image
#             # integral moment maps over high-response SAR pixels.
#             axis_estimator='integral',
#             integral_percentile=80.0,
#             integral_min_active=3,

#             # Angle-convention adapter. The blue scattering axis is a visual
#             # long-axis direction, while MMRotate rotated boxes commonly store
#             # theta as the w-side direction. Keeping this False avoids the
#             # 90-degree residual error where a correct green box is incorrectly
#             # rotated into a red box.
#             bbox_angle_is_long_axis=False,

#             # The scattering axis is expected to be target long-axis direction.
#             # If visualized blue axis is perpendicular to the target long axis,
#             # try 90.0 or -90.0.
#             axis_angle_offset_deg=0.0,

#             # For RoIAlignRotated(clockwise=True), angle_sign=1.0 is usually
#             # correct. If red corrected boxes rotate in the opposite direction,
#             # set angle_sign=-1.0.
#             angle_sign=1.0,

#             # Original-pixel response processing. In integral mode, percentile
#             # is image-level; inner_ratio shrinks each proposal HBox before
#             # integral query to reduce background contamination.
#             percentile=80.0,
#             inner_ratio=0.90,

#             # Legacy crop-path parameters kept only for ablation when
#             # axis_estimator='crop'. They are ignored in integral mode.
#             center_sigma=0.35,
#             robust_iters=1,
#             robust_k=2.5,
#             crop_chunk_size=64,

#             # Residual proposal angle calibration.
#             alpha=0.7,
#             theta_max_deg=30.0,

#             # Minimum rho threshold requested by you.
#             # rho < 0.5 => no angle correction.
#             min_rho=0.5,

#             # -1 means all sampled/trial RoIs. Since integral mode is much
#             # faster, start with all RoIs. If still slow, try 512 or 256.
#             max_axis_rois=-1,

#             # Must match data_preprocessor so SAR response is estimated from
#             # de-normalized original pixels. For true 1-channel SAR, replace
#             # these with your actual mean/std, e.g. img_mean=[0.0], img_std=[1.0].
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],

#             # Minimal learnable gate. Input descriptors are only:
#             # [rho, abs(dtheta_clip) / theta_max].
#             gate_cfg=dict(
#                 enabled=True,
#                 hidden_channels=16,
#                 # sigmoid(2.0) ~= 0.88, so high-rho axes are sufficiently used
#                 # at the beginning instead of being over-suppressed.
#                 init_bias=2.0,
#                 gate_floor=0.0,
#                 detach_stats=True),

#             # Training monitoring and sparse visualization.
#             monitor_cfg=dict(
#                 log_stats=True,
#                 vis_enabled=True,
#                 vis_dir='./work_dirs/lqsa_integral_vis2',
#                 vis_interval=100,
#                 vis_max_per_iter=4,
#                 vis_min_rho=0.5,
#                 vis_start_iter=0,
#                 vis_train_only=True)),
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))


# ##############监督
# _base_ = [
#     '../_base_/datasets/ssdd.py', '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# # Optimized LQSA-RAlign notes:
# # 1) The scattering axis is still estimated from original image pixels.
# # 2) This optimized version uses image-level integral moment maps instead of
# #    per-RoI crop/padding/sort, so it avoids the main training bottleneck.
# # 3) rho < 0.5 is treated as low quality and does not modify proposal angle.
# # 4) The learnable gate only uses minimal descriptors: rho and |dtheta|/theta_max.
# # 5) During training, positive RoIs supervise q with a geometry target q*.
# # 6) Only one Rotated RoIAlign is used; bbox head/loss/predict stay unchanged.
# # 6) The scattering axis is a visual long-axis direction. MMRotate rbox theta
# #    commonly denotes the w-side direction, so bbox_angle_is_long_axis is set
# #    to False by default. This converts proposal theta -> long-axis theta for
# #    residual correction, then converts back to bbox theta before RAlign.

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         sag_cfg=dict(
#             enabled=True,
#             angle_version=angle_version,

#             # Optimized original-pixel axis estimator. It does NOT resize RoIs,
#             # and does NOT materialize per-RoI crops. It builds full-image
#             # integral moment maps over high-response SAR pixels.
#             axis_estimator='integral',
#             integral_percentile=80.0,
#             integral_min_active=3,

#             # Angle-convention adapter. The blue scattering axis is a visual
#             # long-axis direction, while MMRotate rotated boxes commonly store
#             # theta as the w-side direction. Keeping this False avoids the
#             # 90-degree residual error where a correct green box is incorrectly
#             # rotated into a red box.
#             bbox_angle_is_long_axis=False,

#             # The scattering axis is expected to be target long-axis direction.
#             # If visualized blue axis is perpendicular to the target long axis,
#             # try 90.0 or -90.0.
#             axis_angle_offset_deg=0.0,

#             # For RoIAlignRotated(clockwise=True), angle_sign=1.0 is usually
#             # correct. If red corrected boxes rotate in the opposite direction,
#             # set angle_sign=-1.0.
#             angle_sign=1.0,

#             # Original-pixel response processing. In integral mode, percentile
#             # is image-level; inner_ratio shrinks each proposal HBox before
#             # integral query to reduce background contamination.
#             percentile=80.0,
#             inner_ratio=0.90,

#             # Legacy crop-path parameters kept only for ablation when
#             # axis_estimator='crop'. They are ignored in integral mode.
#             center_sigma=0.35,
#             robust_iters=1,
#             robust_k=2.5,
#             crop_chunk_size=64,

#             # Residual proposal angle calibration.
#             alpha=0.7,
#             theta_max_deg=30.0,

#             # Minimum rho threshold requested by you.
#             # rho < 0.5 => no angle correction.
#             min_rho=0.5,

#             # -1 means all sampled/trial RoIs. Since integral mode is much
#             # faster, start with all RoIs. If still slow, try 512 or 256.
#             max_axis_rois=-1,

#             # Must match data_preprocessor so SAR response is estimated from
#             # de-normalized original pixels. For true 1-channel SAR, replace
#             # these with your actual mean/std, e.g. img_mean=[0.0], img_std=[1.0].
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],

#             # Minimal learnable gate. Input descriptors are only:
#             # [rho, abs(dtheta_clip) / theta_max].
#             gate_cfg=dict(
#                 enabled=True,
#                 hidden_channels=16,
#                 # Geometry-supervised q no longer needs a high constant start.
#                 # bias=0 gives q≈0.5, making early correction moderate.
#                 init_bias=0.0,
#                 gate_floor=0.0,
#                 detach_stats=True),

#             # Positive-sample-only geometry supervision for q.
#             # q* is the optimal residual-usage ratio moving proposal angle
#             # toward matched GT angle in visual long-axis space.
#             gate_loss_cfg=dict(
#                 enabled=True,
#                 loss_weight=0.05,
#                 tau_keep_deg=2.0,
#                 min_abs_delta_deg=0.1),

#             # Training monitoring and sparse visualization.
#             monitor_cfg=dict(
#                 log_stats=True,
#                 vis_enabled=True,
#                 vis_dir='./work_dirs/lqsa_gate_supervised_vis',
#                 vis_interval=500,
#                 vis_max_per_iter=4,
#                 vis_min_rho=0.5,
#                 vis_start_iter=0,
#                 vis_train_only=True)),
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))


################监督
# _base_ = [
#     '../_base_/datasets/ssdd.py', '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# # Optimized LQSA-RAlign notes:
# # 1) The scattering axis is still estimated from original image pixels.
# # 2) This optimized version uses image-level integral moment maps instead of
# #    per-RoI crop/padding/sort, so it avoids the main training bottleneck.
# # 3) rho < 0.5 is treated as low quality and does not modify proposal angle.
# # 4) The learnable gate only uses minimal descriptors: rho and |dtheta|/theta_max.
# # 5) During training, positive RoIs supervise q with a geometry target q*.
# # 6) Only one Rotated RoIAlign is used; bbox head/loss/predict stay unchanged.
# # 7) DEBUG: debug_cfg only prints angle-convention statistics. It does not
# #    change training or inference outputs.

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         sag_cfg=dict(
#             enabled=True,
#             angle_version=angle_version,

#             # Optimized original-pixel axis estimator. It does NOT resize RoIs,
#             # and does NOT materialize per-RoI crops. It builds full-image
#             # integral moment maps over high-response SAR pixels.
#             axis_estimator='integral',
#             integral_percentile=80.0,
#             integral_min_active=3,

#             # Keep your current setting for this verification run. The debug
#             # logs will show whether this False setting introduces many 90 deg
#             # conversions under le90.
#             bbox_angle_is_long_axis=False,

#             # The scattering axis is expected to be target long-axis direction.
#             # If visualized blue axis is perpendicular to the target long axis,
#             # try 90.0 or -90.0.
#             axis_angle_offset_deg=0.0,

#             # For RoIAlignRotated(clockwise=True), angle_sign=1.0 is usually
#             # correct. If red corrected boxes rotate in the opposite direction,
#             # set angle_sign=-1.0.
#             angle_sign=1.0,

#             # Original-pixel response processing. In integral mode, percentile
#             # is image-level; inner_ratio shrinks each proposal HBox before
#             # integral query to reduce background contamination.
#             percentile=80.0,
#             inner_ratio=0.90,

#             # Legacy crop-path parameters kept only for ablation when
#             # axis_estimator='crop'. They are ignored in integral mode.
#             center_sigma=0.35,
#             robust_iters=1,
#             robust_k=2.5,
#             crop_chunk_size=64,

#             # Residual proposal angle calibration.
#             alpha=0.7,
#             theta_max_deg=30.0,

#             # rho < 0.5 => no angle correction.
#             min_rho=0.5,

#             # -1 means all sampled/trial RoIs. Since integral mode is much
#             # faster, start with all RoIs. If still slow, try 512 or 256.
#             max_axis_rois=-1,

#             # Must match data_preprocessor so SAR response is estimated from
#             # de-normalized original pixels. For true 1-channel SAR, replace
#             # these with your actual mean/std, e.g. img_mean=[0.0], img_std=[1.0].
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],

#             # Minimal learnable gate. Input descriptors are only:
#             # [rho, abs(dtheta_clip) / theta_max].
#             gate_cfg=dict(
#                 enabled=True,
#                 hidden_channels=16,
#                 # Geometry-supervised q no longer needs a high constant start.
#                 # bias=0 gives q approx 0.5, making early correction moderate.
#                 init_bias=0.0,
#                 gate_floor=0.0,
#                 detach_stats=True),

#             # Positive-sample-only geometry supervision for q.
#             # q* is the optimal residual-usage ratio moving proposal angle
#             # toward matched GT angle in visual long-axis space.
#             gate_loss_cfg=dict(
#                 enabled=True,
#                 loss_weight=0.05,
#                 tau_keep_deg=2.0,
#                 min_abs_delta_deg=0.1),

#             # Debug only. This only prints statistics and does not modify any
#             # tensor used by training/inference.
#             debug_cfg=dict(
#                 angle_convention=True,
#                 max_print=20,
#                 dump_examples=8),

#             # Training monitoring and sparse visualization.
#             monitor_cfg=dict(
#                 log_stats=True,
#                 vis_enabled=True,
#                 vis_dir='./work_dirs/lqsa_gate_supervised_vis',
#                 vis_interval=500,
#                 vis_max_per_iter=4,
#                 vis_min_rho=0.5,
#                 vis_start_iter=0,
#                 vis_train_only=True)),
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))

#####监督 简化版
# _base_ = [
#     '../_base_/datasets/ssdd.py', '../_base_/schedules/schedule_6x.py',
#     '../_base_/default_runtime.py'
# ]

# angle_version = 'le90'

# model = dict(
#     type='mmdet.FasterRCNN',
#     data_preprocessor=dict(
#         type='mmdet.DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_size_divisor=32,
#         boxtype2tensor=False),
#     backbone=dict(
#         type='mmdet.ResNet',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         frozen_stages=1,
#         norm_cfg=dict(type='BN', requires_grad=True),
#         norm_eval=True,
#         style='pytorch',
#         init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
#     neck=dict(
#         type='mmdet.FPN',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=256,
#         num_outs=5),
#     rpn_head=dict(
#         type='OrientedRPNHead',
#         in_channels=256,
#         feat_channels=256,
#         anchor_generator=dict(
#             type='mmdet.AnchorGenerator',
#             scales=[8],
#             ratios=[0.5, 1.0, 2.0],
#             strides=[4, 8, 16, 32, 64],
#             use_box_type=True),
#         bbox_coder=dict(
#             type='MidpointOffsetCoder',
#             angle_version=angle_version,
#             target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#             target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
#         loss_cls=dict(
#             type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
#         loss_bbox=dict(
#             type='mmdet.SmoothL1Loss',
#             beta=0.1111111111111111,
#             loss_weight=1.0)),
#     roi_head=dict(
#         type='mmdet.StandardRoIHead',
#         sag_cfg=dict(
#             enabled=True,
#             angle_version=angle_version,

#             # Fast original-pixel scattering-axis estimator.
#             integral_percentile=80.0,
#             integral_min_active=3,
#             inner_ratio=0.90,

#             # In your debug run, high-quality RoIs were w>=h, so theta is
#             # effectively long-axis direction under le90. Keeping this False is
#             # equivalent for w>=h boxes and preserves your current behavior.
#             bbox_angle_is_long_axis=False,
#             axis_angle_offset_deg=0.0,
#             angle_sign=1.0,

#             # Residual angle calibration.
#             alpha=0.7,
#             theta_max_deg=30.0,
#             min_rho=0.5,
#             max_axis_rois=-1,

#             # Must match data_preprocessor.
#             img_mean=[123.675, 116.28, 103.53],
#             img_std=[58.395, 57.12, 57.375],

#             # Learnable gate input: [rho, abs(dtheta_clip) / theta_max].
#             gate_cfg=dict(
#                 enabled=True,
#                 hidden_channels=16,
#                 init_bias=0.0,
#                 gate_floor=0.0,
#                 detach_stats=True),

#             # Positive-RoI geometry supervision for q.
#             gate_loss_cfg=dict(
#                 enabled=True,
#                 loss_weight=0.05,
#                 tau_keep_deg=2.0,
#                 min_abs_delta_deg=0.1)),
#         bbox_roi_extractor=dict(
#             type='RotatedSingleRoIExtractor',
#             roi_layer=dict(
#                 type='RoIAlignRotated',
#                 out_size=7,
#                 sample_num=2,
#                 clockwise=True),
#             out_channels=256,
#             featmap_strides=[4, 8, 16, 32]),
#         bbox_head=dict(
#             type='mmdet.Shared2FCBBoxHead',
#             predict_box_type='rbox',
#             in_channels=256,
#             fc_out_channels=1024,
#             roi_feat_size=7,
#             num_classes=1,
#             reg_predictor_cfg=dict(type='mmdet.Linear'),
#             cls_predictor_cfg=dict(type='mmdet.Linear'),
#             bbox_coder=dict(
#                 type='DeltaXYWHTRBBoxCoder',
#                 angle_version=angle_version,
#                 norm_factor=None,
#                 edge_swap=True,
#                 proj_xy=True,
#                 target_means=(.0, .0, .0, .0, .0),
#                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
#             reg_class_agnostic=True,
#             loss_cls=dict(
#                 type='mmdet.CrossEntropyLoss',
#                 use_sigmoid=False,
#                 loss_weight=1.0),
#             loss_bbox=dict(
#                 type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0))),
#     train_cfg=dict(
#         rpn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.7,
#                 neg_iou_thr=0.3,
#                 min_pos_iou=0.3,
#                 match_low_quality=True,
#                 ignore_iof_thr=-1,
#                 iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=256,
#                 pos_fraction=0.5,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=False),
#             allowed_border=0,
#             pos_weight=-1,
#             debug=False),
#         rpn_proposal=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             assigner=dict(
#                 type='mmdet.MaxIoUAssigner',
#                 pos_iou_thr=0.5,
#                 neg_iou_thr=0.5,
#                 min_pos_iou=0.5,
#                 match_low_quality=False,
#                 iou_calculator=dict(type='RBboxOverlaps2D'),
#                 ignore_iof_thr=-1),
#             sampler=dict(
#                 type='mmdet.RandomSampler',
#                 num=512,
#                 pos_fraction=0.25,
#                 neg_pos_ub=-1,
#                 add_gt_as_proposals=True),
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         rpn=dict(
#             nms_pre=2000,
#             max_per_img=2000,
#             nms=dict(type='nms', iou_threshold=0.8),
#             min_bbox_size=0),
#         rcnn=dict(
#             nms_pre=2000,
#             min_bbox_size=0,
#             score_thr=0.05,
#             nms=dict(type='nms_rotated', iou_threshold=0.1),
#             max_per_img=2000)))

# optim_wrapper = dict(optimizer=dict(lr=0.005))


########可学习控
_base_ = [
    '../_base_/datasets/ssdd.py', '../_base_/schedules/schedule_6x.py',
    '../_base_/default_runtime.py'
]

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
        type='mmdet.StandardRoIHead',
        sag_cfg=dict(
            enabled=True,
            angle_version=angle_version,

            # Fast original-pixel scattering-axis estimator.
            integral_percentile=80.0,
            integral_min_active=3,
            inner_ratio=0.90,

            # In your debug run, high-quality RoIs were w>=h, so theta is
            # effectively long-axis direction under le90. Keeping this False is
            # equivalent for w>=h boxes and preserves your current behavior.
            bbox_angle_is_long_axis=False,
            axis_angle_offset_deg=0.0,
            angle_sign=1.0,

            # Residual angle calibration.
            alpha=0.7,
            theta_max_deg=30.0,
            min_rho=0.5,
            max_axis_rois=-1,

            # Must match data_preprocessor.
            img_mean=[123.675, 116.28, 103.53],
            img_std=[58.395, 57.12, 57.375],

            # Extra reliability filters. Set mild values first; tune by ablation.
            min_aspect_ratio=1.0,
            max_hbox_area_ratio=-1.0,
            min_visible_ratio=0.0,

            # Raw-patch contrastive gate. It crops two 1-channel SAR patches
            # from the original image: original proposal R0 and candidate
            # scattering-axis proposal Rc, then predicts q.
            gate_cfg=dict(
                enabled=True,
                type='patch_contrast',
                patch_size=32,
                patch_channels=16,
                hidden_channels=64,
                init_bias=-2.0,
                gate_floor=0.0,
                detach_stats=True),

            # Gate supervision:
            # positive model proposals use geometric q_target from matched GT;
            # negative model proposals are not corrected but use q_target=0.
            gate_loss_cfg=dict(
                enabled=True,
                # pos_loss_weight=0.05,
                pos_loss_weight=0.10,
                neg_enabled=True,
                # neg_loss_weight=0.01,
                neg_loss_weight=0.05,
                tau_keep_deg=2.0,
                min_abs_delta_deg=0.1),

            # These metrics are returned in the loss dict and also printed
            # periodically by the RoIHead.
            monitor_cfg=dict(
                enabled=True,
                interval=50,
                prefix='LQSA-PatchGate')),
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
                add_gt_as_proposals=False),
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
