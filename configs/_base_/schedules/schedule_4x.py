# training schedule for 4x (48 epochs)
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=48, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# learning rate
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0 / 3,
        by_epoch=False,
        begin=0,
        end=500), # Warmup 预热步数通常保持 500 iters 不变
    dict(
        type='MultiStepLR',
        begin=0,
        end=48, # 对应总时长 48
        by_epoch=True,
        milestones=[32, 44], # 在第 32 和 44 个 epoch 时学习率衰减
        gamma=0.1)
]

# optimizer
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2))