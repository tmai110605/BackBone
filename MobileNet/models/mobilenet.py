import torch.nn
import torch.nn.init

from .common import conv1x1_block, conv3x3_block, conv3x3_dw_block, conv5x5_dw_block, SEUnit, Classifier


class DepthwiseSeparableConvBlock(torch.nn.Module):
    """
    Depthwise-separable convolution (DSC) block internally used in MobileNetV1.
    Structure: Dw (3x3) -> Pw (1x1).
    Only has a single Pointwise layer (conv_pw), so channel-thresholded grouping
    is applied to conv_pw when in_channels >= group_threshold.
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 stride,
                 group_threshold=0,
                 group_count=2):
        super().__init__()
        self.use_res_skip = (in_channels == out_channels) and (stride == 1)
        self.conv_dw = conv3x3_dw_block(channels=in_channels, stride=stride)
        groups_pw = group_count if (
            group_threshold > 0
            and in_channels >= group_threshold
            and in_channels % group_count == 0
            and out_channels % group_count == 0
        ) else 1
        self.conv_pw = conv1x1_block(
            in_channels=in_channels,
            out_channels=out_channels,
            groups=groups_pw
        )

    def forward(self, x):
        if self.use_res_skip:
            residual = x
        x = self.conv_dw(x)
        x = self.conv_pw(x)
        if self.use_res_skip:
            x = x + residual
        return x


class LinearBottleneck(torch.nn.Module):
    """
    Linear bottleneck (Inverted Residual) block internally used in MobileNetV2 & MobileNetV3.
    Structure: conv1 (Pw1 expansion) -> conv2 (Dw 3x3/5x5) -> [SE] -> conv3 (Pw2 linear projection).
    Grouping (G=group_count) is ONLY applied to the first Pointwise layer (conv1 / Pw1)
    when channel threshold is met; conv3 (Pw2) stays G=1 for cross-channel feature fusion.
    """
    def __init__(self,
                 in_channels,
                 mid_channels,
                 out_channels,
                 stride,
                 activation="relu6",
                 kernel_size=3,
                 use_se=False,
                 group_threshold=0,
                 group_count=2,
                 th_mode="mid"):
        super().__init__()
        self.use_res_skip = (in_channels == out_channels) and (stride == 1)
        self.use_se = use_se

        ref_channels = mid_channels if th_mode == "mid" else in_channels
        groups_pw1 = group_count if (
            group_threshold > 0
            and ref_channels >= group_threshold
            and in_channels % group_count == 0
            and mid_channels % group_count == 0
        ) else 1

        self.conv1 = conv1x1_block(
            in_channels=in_channels,
            out_channels=mid_channels,
            groups=groups_pw1,
            activation=activation
        )
        if kernel_size == 3:
            self.conv2 = conv3x3_dw_block(channels=mid_channels, stride=stride, activation=activation)
        elif kernel_size == 5:
            self.conv2 = conv5x5_dw_block(channels=mid_channels, stride=stride, activation=activation)
        else:
            raise ValueError(f"Unsupported kernel_size: {kernel_size}")

        if self.use_se:
            self.se = SEUnit(
                channels=mid_channels,
                squeeze_factor=4,
                squeeze_activation="relu",
                excite_activation="hsigmoid"
            )

        # Pw2 stays standard 1x1 conv (groups=1) for cross-channel fusion
        self.conv3 = conv1x1_block(in_channels=mid_channels, out_channels=out_channels, groups=1, activation=None)

    def forward(self, x):
        if self.use_res_skip:
            residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        if self.use_se:
            x = self.se(x)
        x = self.conv3(x)
        if self.use_res_skip:
            x = x + residual
        return x


class MobileNetV1(torch.nn.Module):
    """
    Class for constructing MobileNetV1.
    """
    def __init__(self,
                 num_classes,
                 init_conv_channels,
                 init_conv_stride,
                 channels,
                 strides,
                 in_channels=3,
                 in_size=(224, 224),
                 use_data_batchnorm=True,
                 pool_types=None,
                 group_threshold=0,
                 group_count=2):
        super().__init__()
        self.use_data_batchnorm = use_data_batchnorm
        self.in_size = in_size

        self.backbone = torch.nn.Sequential()

        if self.use_data_batchnorm:
            self.backbone.add_module("data_bn", torch.nn.BatchNorm2d(num_features=in_channels))

        self.backbone.add_module("init_conv", conv3x3_block(in_channels=in_channels, out_channels=init_conv_channels, stride=init_conv_stride))

        in_channels = init_conv_channels
        for stage_id, stage_channels in enumerate(channels):
            stage = torch.nn.Sequential()
            for unit_id, unit_channels in enumerate(stage_channels):
                stride = strides[stage_id] if unit_id == 0 else 1
                stage.add_module(
                    "unit{}".format(unit_id + 1),
                    DepthwiseSeparableConvBlock(
                        in_channels=in_channels,
                        out_channels=unit_channels,
                        stride=stride,
                        group_threshold=group_threshold,
                        group_count=group_count
                    )
                )
                in_channels = unit_channels
            self.backbone.add_module("stage{}".format(stage_id + 1), stage)
        self.backbone.add_module("global_pool", torch.nn.AdaptiveAvgPool2d(output_size=1))

        self.classifier = Classifier(in_channels=in_channels, num_classes=num_classes)
        self.init_params()

    def init_params(self):
        for name, module in self.backbone.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                torch.nn.init.kaiming_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0)
        self.classifier.init_params()

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x


class MobileNetV2(torch.nn.Module):
    """
    Class for constructing MobileNetV2.
    """
    def __init__(self,
                 num_classes,
                 init_conv_channels,
                 init_conv_stride,
                 channels,
                 mid_channels,
                 final_conv_channels,
                 strides,
                 in_channels=3,
                 in_size=(224, 224),
                 use_data_batchnorm=True,
                 group_threshold=0,
                 group_count=2,
                 th_mode="mid"):
        super().__init__()
        self.use_data_batchnorm = use_data_batchnorm
        self.in_size = in_size

        self.backbone = torch.nn.Sequential()

        if self.use_data_batchnorm:
            self.backbone.add_module("data_bn", torch.nn.BatchNorm2d(num_features=in_channels))

        self.backbone.add_module("init_conv", conv3x3_block(in_channels=in_channels, out_channels=init_conv_channels, stride=init_conv_stride, activation="relu6"))

        in_channels = init_conv_channels
        for stage_id, stage_channels in enumerate(channels):
            stage = torch.nn.Sequential()
            for unit_id, unit_channels in enumerate(stage_channels):
                stride = strides[stage_id] if unit_id == 0 else 1
                mid_channel = mid_channels[stage_id][unit_id]
                stage.add_module(
                    "unit{}".format(unit_id + 1),
                    LinearBottleneck(
                        in_channels=in_channels,
                        mid_channels=mid_channel,
                        out_channels=unit_channels,
                        stride=stride,
                        use_se=False,
                        group_threshold=group_threshold,
                        group_count=group_count,
                        th_mode=th_mode
                    )
                )
                in_channels = unit_channels
            self.backbone.add_module("stage{}".format(stage_id + 1), stage)

        self.backbone.add_module("final_conv", conv1x1_block(in_channels=in_channels, out_channels=final_conv_channels, activation="relu6"))
        self.backbone.add_module("global_pool", torch.nn.AdaptiveAvgPool2d(output_size=1))

        self.classifier = Classifier(in_channels=final_conv_channels, num_classes=num_classes)
        self.init_params()

    def init_params(self):
        for name, module in self.backbone.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                torch.nn.init.kaiming_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0)
        self.classifier.init_params()

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x


class MobileNetV3(torch.nn.Module):
    """
    Class for constructing MobileNetV3.
    """
    def __init__(self,
                 num_classes,
                 init_conv_channels,
                 init_conv_stride,
                 final_conv_channels,
                 final_conv_se,
                 channels,
                 mid_channels,
                 strides,
                 se_units,
                 kernel_sizes,
                 activations,
                 dropout_rate=0.0,
                 in_channels=3,
                 in_size=(224, 224),
                 use_data_batchnorm=True,
                 pool_types=None,
                 group_threshold=0,
                 group_count=2,
                 th_mode="mid"):
        super().__init__()
        self.use_data_batchnorm = use_data_batchnorm
        self.in_size = in_size
        self.dropout_rate = dropout_rate

        self.backbone = torch.nn.Sequential()

        if self.use_data_batchnorm:
            self.backbone.add_module("data_bn", torch.nn.BatchNorm2d(num_features=in_channels))

        self.backbone.add_module("init_conv", conv3x3_block(in_channels=in_channels, out_channels=init_conv_channels, stride=init_conv_stride, activation="hswish"))

        in_channels = init_conv_channels
        for stage_id, stage_channels in enumerate(channels):
            stage = torch.nn.Sequential()
            for unit_id, unit_channels in enumerate(stage_channels):
                stride = strides[stage_id] if unit_id == 0 else 1
                mid_channel = mid_channels[stage_id][unit_id]
                use_se = se_units[stage_id][unit_id] == 1
                kernel_size = kernel_sizes[stage_id]
                activation = activations[stage_id]
                stage.add_module(
                    "unit{}".format(unit_id + 1),
                    LinearBottleneck(
                        in_channels=in_channels,
                        mid_channels=mid_channel,
                        out_channels=unit_channels,
                        stride=stride,
                        activation=activation,
                        kernel_size=kernel_size,
                        use_se=use_se,
                        group_threshold=group_threshold,
                        group_count=group_count,
                        th_mode=th_mode
                    )
                )
                in_channels = unit_channels
            self.backbone.add_module("stage{}".format(stage_id + 1), stage)

        self.backbone.add_module("final_conv1", conv1x1_block(in_channels=in_channels, out_channels=final_conv_channels[0], activation="hswish"))
        in_channels = final_conv_channels[0]
        if final_conv_se:
            self.backbone.add_module("final_se", SEUnit(channels=in_channels, squeeze_factor=4, squeeze_activation="relu", excite_activation="hsigmoid"))
        self.backbone.add_module("final_pool", torch.nn.AdaptiveAvgPool2d(output_size=1))
        if len(final_conv_channels) > 1:
            self.backbone.add_module("final_conv2", conv1x1_block(in_channels=in_channels, out_channels=final_conv_channels[1], activation="hswish", use_bn=False))
            in_channels = final_conv_channels[1]
        if self.dropout_rate != 0.0:
            self.backbone.add_module("final_dropout", torch.nn.Dropout(dropout_rate))

        self.classifier = Classifier(in_channels=in_channels, num_classes=num_classes)
        self.init_params()

    def init_params(self):
        for name, module in self.backbone.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                torch.nn.init.kaiming_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0)
        self.classifier.init_params()

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x


def build_mobilenet_v1(num_classes, width_multiplier=1.0, cifar=False, pool_types=None, group_threshold=0, group_count=2):
    init_conv_channels = 32
    channels = [[64], [128, 128], [256, 256], [512, 512, 512, 512, 512, 512], [1024, 1024]]

    if cifar:
        in_size = (32, 32)
        init_conv_stride = 1
        strides = [1, 1, 2, 2, 2]
    else:
        in_size = (224, 224)
        init_conv_stride = 2
        strides = [1, 2, 2, 2, 2]

    if width_multiplier != 1.0:
        channels = [[int(unit * width_multiplier) for unit in stage] for stage in channels]
        init_conv_channels = int(init_conv_channels * width_multiplier)

    return MobileNetV1(
        num_classes=num_classes,
        init_conv_channels=init_conv_channels,
        init_conv_stride=init_conv_stride,
        channels=channels,
        strides=strides,
        in_size=in_size,
        pool_types=pool_types,
        group_threshold=group_threshold,
        group_count=group_count
    )


def build_mobilenet_v2(num_classes, width_multiplier=1.0, cifar=False, pool_types=None, group_threshold=0, group_count=2, th_mode="mid"):
    init_conv_channels = 32
    channels = [[16], [24, 24], [32, 32, 32], [64, 64, 64, 64, 96, 96, 96], [160, 160, 160, 320]]
    mid_channels = [[32], [96, 144], [144, 192, 192], [192, 384, 384, 384, 384, 576, 576], [576, 960, 960, 960]]
    final_conv_channels = 1280

    if cifar:
        in_size = (32, 32)
        init_conv_stride = 1
        strides = [1, 1, 2, 2, 2]
    else:
        in_size = (224, 224)
        init_conv_stride = 2
        strides = [1, 2, 2, 2, 2]

    if width_multiplier != 1.0:
        init_conv_channels = int(init_conv_channels * width_multiplier)
        channels = [[int(unit * width_multiplier) for unit in stage] for stage in channels]
        mid_channels = [[int(unit * width_multiplier) for unit in stage] for stage in mid_channels]
        if width_multiplier > 1.0:
            final_conv_channels = int(final_conv_channels * width_multiplier)

    return MobileNetV2(
        num_classes=num_classes,
        init_conv_channels=init_conv_channels,
        init_conv_stride=init_conv_stride,
        channels=channels,
        mid_channels=mid_channels,
        strides=strides,
        final_conv_channels=final_conv_channels,
        in_size=in_size,
        group_threshold=group_threshold,
        group_count=group_count,
        th_mode=th_mode
    )


def build_mobilenet_v3(num_classes, version="large", width_multiplier=1.0, cifar=False, use_lightweight_head=True, pool_types=None, group_threshold=0, group_count=2, th_mode="mid"):
    in_size = (224, 224)
    init_conv_channels = 16
    init_conv_stride = 2
    dropout_rate = 0.0

    if version == "small":
        channels = [[16], [24, 24], [40, 40, 40, 48, 48], [96, 96, 96]]
        mid_channels = [[16], [72, 88], [96, 240, 240, 120, 144], [288, 576, 576]]
        strides = [2, 2, 2, 2]
        kernel_sizes = [3, 3, 5, 5]
        activations = ["relu", "relu", "hswish", "hswish"]
        se_units = [[1], [0, 0], [1, 1, 1, 1, 1], [1, 1, 1]]
        if use_lightweight_head:
            final_conv_channels = [576]
        else:
            final_conv_channels = [576, 1024]
        final_conv_se = True
    elif version == "large":
        channels = [[16], [24, 24], [40, 40, 40], [80, 80, 80, 80, 112, 112], [160, 160, 160]]
        mid_channels = [[16], [64, 72], [72, 120, 120], [240, 200, 184, 184, 480, 672], [672, 960, 960]]
        strides = [1, 2, 2, 2, 2]
        kernel_sizes = [3, 3, 5, 3, 5]
        activations = ["relu", "relu", "relu", "hswish", "hswish"]
        se_units = [[0], [0, 0], [1, 1, 1], [0, 0, 0, 0, 1, 1], [1, 1, 1]]
        if use_lightweight_head:
            final_conv_channels = [960]
        else:
            final_conv_channels = [960, 1280]
        final_conv_se = False
    else:
        raise NotImplementedError(f"Unsupported MobileNetV3 version: {version}")

    if cifar:
        in_size = (32, 32)
        init_conv_stride = 1
        strides = [1, 2, 2, 2] if version == "small" else [1, 1, 2, 2, 2]

    if width_multiplier != 1.0:
        channels = [[int(unit * width_multiplier) for unit in stage] for stage in channels]
        mid_channels = [[int(unit * width_multiplier) for unit in stage] for stage in mid_channels]
        init_conv_channels = int(init_conv_channels * width_multiplier)
        if width_multiplier > 1.0:
            final_conv_channels[0] = int(final_conv_channels[0] * width_multiplier)

    return MobileNetV3(
        num_classes=num_classes,
        init_conv_channels=init_conv_channels,
        init_conv_stride=init_conv_stride,
        final_conv_channels=final_conv_channels,
        final_conv_se=final_conv_se,
        channels=channels,
        mid_channels=mid_channels,
        strides=strides,
        se_units=se_units,
        kernel_sizes=kernel_sizes,
        activations=activations,
        dropout_rate=dropout_rate,
        in_size=in_size,
        pool_types=pool_types,
        group_threshold=group_threshold,
        group_count=group_count,
        th_mode=th_mode
    )


def build_MobileNet(num_classes, arch="v2", width_multiplier=1.0, cifar=False, group_threshold=192, group_count=2, th_mode="mid"):
    arch = arch.lower()
    if arch in ("v1", "mobilenetv1"):
        return build_mobilenet_v1(
            num_classes=num_classes,
            width_multiplier=width_multiplier,
            cifar=cifar,
            group_threshold=group_threshold,
            group_count=group_count
        )
    elif arch in ("v2", "mobilenetv2"):
        return build_mobilenet_v2(
            num_classes=num_classes,
            width_multiplier=width_multiplier,
            cifar=cifar,
            group_threshold=group_threshold,
            group_count=group_count,
            th_mode=th_mode
        )
    elif arch in ("v3", "v3_large", "mobilenetv3", "mobilenetv3_large"):
        return build_mobilenet_v3(
            num_classes=num_classes,
            version="large",
            width_multiplier=width_multiplier,
            cifar=cifar,
            group_threshold=group_threshold,
            group_count=group_count,
            th_mode=th_mode
        )
    elif arch in ("v3_small", "mobilenetv3_small"):
        return build_mobilenet_v3(
            num_classes=num_classes,
            version="small",
            width_multiplier=width_multiplier,
            cifar=cifar,
            group_threshold=group_threshold,
            group_count=group_count,
            th_mode=th_mode
        )
    else:
        raise ValueError(f"Unknown MobileNet architecture: {arch}")
