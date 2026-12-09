import torch
import torch.nn as nn
import torch.nn.functional as F


class ImprovedECAForSkip(nn.Module):
    def __init__(self, channels, k_size=3, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # 添加最大池化
        self.conv = nn.Conv1d(2, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)  # 2个通道
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 平均池化和最大池化
        avg_out = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        max_out = self.max_pool(x).squeeze(-1).transpose(-1, -2)

        # 拼接两个特征
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        y = self.sigmoid(y).transpose(-1, -2).unsqueeze(-1)
        return x * y.expand_as(x)


class ImprovedDSCNPair(nn.Module):
    def __init__(self, d_model, expansion=2):
        super().__init__()
        self.depthwise = nn.Conv2d(d_model, d_model, 5, padding=2, groups=d_model)
        self.pointwise1 = nn.Conv2d(d_model, d_model * expansion, 1)
        self.act = nn.GELU()
        self.pointwise2 = nn.Conv2d(d_model * expansion, d_model, 1)

    def forward(self, x):
        identity = x
        x = self.depthwise(x)
        x = self.pointwise1(x)
        x = self.act(x)
        x = self.pointwise2(x)
        return identity * torch.sigmoid(x)


class ImprovedDSA(nn.Module):
    def __init__(self, d_model, expansion=2):
        super().__init__()
        self.proj1 = nn.Conv2d(d_model, d_model * expansion, 1)
        self.act = nn.GELU()
        self.attn = ImprovedDSCNPair(d_model * expansion)
        self.proj2 = nn.Conv2d(d_model * expansion, d_model, 1)
        self.drop_path = nn.Dropout2d(0.1)  # 添加随机深度

    def forward(self, x):
        shortcut = x
        x = self.proj1(x)
        x = self.act(x)
        x = self.attn(x)
        x = self.proj2(x)
        x = self.drop_path(x)  # 应用随机深度
        return x + shortcut


class ImprovedLiteConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_dsa=True, drop_path_rate=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.use_dsa = use_dsa
        self.attn = ImprovedDSA(out_channels) if use_dsa else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.drop_path = nn.Dropout2d(drop_path_rate)  # 随机深度

        # 改进的下采样
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.attn(x)
        x = self.bn2(self.conv2(x))
        x = self.drop_path(x)  # 应用随机深度
        return self.relu(x + identity)


class ImprovedFinalConvRefine(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 更深的细化网络
        self.conv1 = nn.Conv2d(in_channels, in_channels // 2, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels // 2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels // 2, in_channels // 4, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(in_channels // 4)
        self.conv3 = nn.Conv2d(in_channels // 4, out_channels, 3, padding=1)
        self.dropout = nn.Dropout2d(0.1)  # 添加dropout

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.conv3(x)
        return x


class DSAConvDecoderOptimized(nn.Module):
    def __init__(self, encoder_channels=[96, 192, 384, 768], dims_decoder=[768, 384, 192, 96],
                 num_classes=9, use_dsa=True, skip_reduce=False, reduce_ratio=0.5,
                 use_deep_supervision=False, improved_version=True):
        super().__init__()
        self.use_dsa = use_dsa
        self.skip_reduce = skip_reduce
        self.reduce_ratio = reduce_ratio
        self.use_deep_supervision = use_deep_supervision
        self.improved_version = improved_version

        # 选择使用原始版本还是改进版本
        if improved_version:
            # 使用改进版本的组件
            ECA_class = ImprovedECAForSkip
            LiteConv_class = ImprovedLiteConvBlock
            FinalRefine_class = ImprovedFinalConvRefine
        else:
            # 使用原始版本的组件
            ECA_class = self.OriginalECAForSkip
            LiteConv_class = self.OriginalLiteConvBlock
            FinalRefine_class = self.OriginalFinalConvRefine

        # -------------------------------
        # Skip reduction / Identity
        # -------------------------------
        self.skip_reduction = nn.ModuleList()
        for i, c in enumerate(encoder_channels[:-1]):
            if skip_reduce:
                out_c = max(int(c * reduce_ratio), 1)
                self.skip_reduction.append(nn.Conv2d(c, out_c, 1, bias=False))
            else:
                self.skip_reduction.append(nn.Identity())

        # ECA attention for skip
        self.skip_attention = nn.ModuleList([
            ECA_class(c if not skip_reduce else max(int(c * reduce_ratio), 1))
            for i, c in enumerate(encoder_channels[:-1])
        ])

        # BN for skip
        self.skip_bn = nn.ModuleList([
            nn.BatchNorm2d(c if not skip_reduce else max(int(c * reduce_ratio), 1))
            for i, c in enumerate(encoder_channels[:-1])
        ])

        # -------------------------------
        # LiteConvBlock + skip adapter
        # -------------------------------
        self.up_blocks = nn.ModuleList()
        self.skip_adapters = nn.ModuleList()
        self.deep_supervision_heads = nn.ModuleList() if use_deep_supervision else None

        for i in range(3):
            skip_c = encoder_channels[-2 - i] if not skip_reduce else max(int(encoder_channels[-2 - i] * reduce_ratio),
                                                                          1)
            dec_c = dims_decoder[i]

            # Skip adapter
            if improved_version:
                self.skip_adapters.append(
                    nn.Sequential(
                        nn.Conv2d(skip_c, dec_c, 1, bias=False),
                        nn.BatchNorm2d(dec_c),
                        nn.ReLU(inplace=True)
                    )
                )
            else:
                self.skip_adapters.append(nn.Conv2d(skip_c, dec_c, 1, bias=False))

            # Conv block
            if improved_version:
                self.up_blocks.append(LiteConv_class(dec_c * 2, dims_decoder[i + 1], use_dsa, drop_path_rate=0.1))
            else:
                self.up_blocks.append(LiteConv_class(dec_c * 2, dims_decoder[i + 1], use_dsa))

            # Deep supervision heads
            if use_deep_supervision and improved_version:
                self.deep_supervision_heads.append(
                    nn.Sequential(
                        nn.Conv2d(dims_decoder[i + 1], num_classes, 1),
                        nn.Upsample(scale_factor=2 ** (3 - i), mode='bilinear', align_corners=True)
                    )
                )

        # -------------------------------
        # Final refine + upsample
        # -------------------------------
        if improved_version:
            self.final_refine = FinalRefine_class(dims_decoder[-1], dims_decoder[-1])
            self.final_upsample = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(dims_decoder[-1], dims_decoder[-1] // 2, 3, padding=1, bias=False),
                nn.BatchNorm2d(dims_decoder[-1] // 2),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(dims_decoder[-1] // 2, num_classes, 1)
            )
        else:
            self.final_refine = FinalRefine_class(dims_decoder[-1], dims_decoder[-1])
            self.final_upsample = nn.Sequential(
                nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
                nn.Conv2d(dims_decoder[-1], num_classes, 1)
            )

    def forward(self, x, skips):
        processed_skips = []
        deep_supervision_outputs = []

        for i, skip in enumerate(skips[:3]):
            skip = self.skip_reduction[i](skip)
            skip = self.skip_attention[i](skip)
            skip = self.skip_bn[i](skip)
            processed_skips.append(skip)

        for i, block in enumerate(self.up_blocks):
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
            skip_idx = len(processed_skips) - 1 - i
            skip = processed_skips[skip_idx]
            skip = self.skip_adapters[i](skip)

            # 改进的特征融合
            if self.improved_version:
                fusion_weight = torch.sigmoid(skip)  # 自适应权重
                skip = skip * fusion_weight + x * (1 - fusion_weight)

            # 融合
            x = torch.cat([x, skip], dim=1)
            x = block(x)

            # 深度监督输出
            if self.use_deep_supervision and self.improved_version and self.training:
                deep_out = self.deep_supervision_heads[i](x)
                deep_supervision_outputs.append(deep_out)

        x = self.final_refine(x)
        x = self.final_upsample(x)

        if self.use_deep_supervision and self.improved_version and self.training:
            return x, deep_supervision_outputs
        else:
            return x

    # 原始版本的组件定义（保持兼容性）
    class OriginalECAForSkip(nn.Module):
        def __init__(self, channels, k_size=3):
            super().__init__()
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
            y = self.conv(y)
            y = self.sigmoid(y).transpose(-1, -2).unsqueeze(-1)
            return x * y

    class OriginalDSCNPair(nn.Module):
        def __init__(self, d_model):
            super().__init__()
            self.depthwise = nn.Conv2d(d_model, d_model, 5, padding=2, groups=d_model)
            self.pointwise = nn.Conv2d(d_model, d_model, 1)

        def forward(self, x): return x * torch.sigmoid(self.pointwise(self.depthwise(x)))

    class OriginalDSA(nn.Module):
        def __init__(self, d_model):
            super().__init__()
            self.proj1 = nn.Conv2d(d_model, d_model, 1)
            self.act = nn.GELU()
            self.attn = self.OriginalDSCNPair(d_model)
            self.proj2 = nn.Conv2d(d_model, d_model, 1)

        def forward(self, x):
            shortcut = x
            x = self.proj1(x)
            x = self.act(x)
            x = self.attn(x)
            x = self.proj2(x)
            return x + shortcut

    class OriginalLiteConvBlock(nn.Module):
        def __init__(self, in_channels, out_channels, use_dsa=True):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)
            self.use_dsa = use_dsa
            self.attn = self.OriginalDSA(out_channels) if use_dsa else nn.Identity()
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.downsample = nn.Conv2d(in_channels, out_channels, 1,
                                        bias=False) if in_channels != out_channels else None

        def forward(self, x):
            identity = x
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.attn(x)
            x = self.bn2(self.conv2(x))
            if self.downsample is not None: identity = self.downsample(identity)
            return self.relu(x + identity)

    class OriginalFinalConvRefine(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, in_channels // 2, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(in_channels // 2)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(in_channels // 2, out_channels, 3, padding=1)

        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.conv2(x)
            return x