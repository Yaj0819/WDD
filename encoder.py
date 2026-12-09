# encoder.py - 增强版：高低频分别VSSM处理

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math
from torch.autograd import Function

try:
    import PyWavelets as pywt

    PYWT_AVAILABLE = True
except ImportError:
    PYWT_AVAILABLE = False


# ========== 基础模块 ==========

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


# ========== DWT/IDWT模块 ==========

class LightweightDWT_Function(Function):
    """轻量级小波变换"""

    @staticmethod
    def forward(ctx, x, w_ll, w_lh, w_hl, w_hh):
        x = x.contiguous()
        ctx.save_for_backward(w_ll, w_lh, w_hl, w_hh)
        ctx.shape = x.shape

        dim = x.shape[1]
        x_ll = F.conv2d(x, w_ll.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_lh = F.conv2d(x, w_lh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hl = F.conv2d(x, w_hl.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hh = F.conv2d(x, w_hh.expand(dim, -1, -1, -1), stride=2, groups=dim)

        x = torch.cat([x_ll, x_lh * 0.7, x_hl * 0.7, x_hh * 0.5], dim=1)
        return x

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            w_ll, w_lh, w_hl, w_hh = ctx.saved_tensors
            B, C, H, W = ctx.shape
            dx = dx.view(B, 4, -1, H // 2, W // 2)
            dx = dx.transpose(1, 2).reshape(B, -1, H // 2, W // 2)
            filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0).repeat(C, 1, 1, 1)
            dx = F.conv_transpose2d(dx, filters, stride=2, groups=C)
        return dx, None, None, None, None


class LightweightDWT_2D(nn.Module):
    def __init__(self, wave='haar'):
        super().__init__()
        if PYWT_AVAILABLE:
            w = pywt.Wavelet(wave)
            dec_hi = torch.Tensor(w.dec_hi[::-1])
            dec_lo = torch.Tensor(w.dec_lo[::-1])
        else:
            dec_lo = torch.tensor([0.5, 0.5])
            dec_hi = torch.tensor([-0.5, 0.5])

        w_ll = dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1)
        w_lh = dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1)
        w_hl = dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1)
        w_hh = dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)

        self.register_buffer('w_ll', w_ll.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_lh', w_lh.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_hl', w_hl.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_hh', w_hh.unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        return LightweightDWT_Function.apply(x, self.w_ll, self.w_lh, self.w_hl, self.w_hh)


class LightweightIDWT_2D(nn.Module):
    def __init__(self, wave='haar'):
        super().__init__()
        if PYWT_AVAILABLE:
            w = pywt.Wavelet(wave)
            rec_hi = torch.Tensor(w.rec_hi)
            rec_lo = torch.Tensor(w.rec_lo)
        else:
            rec_lo = torch.tensor([0.5, 0.5])
            rec_hi = torch.tensor([0.5, -0.5])

        w_ll = rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1)
        w_lh = rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1)
        w_hl = rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1)
        w_hh = rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)

        w_ll = w_ll.unsqueeze(0).unsqueeze(1)
        w_lh = w_lh.unsqueeze(0).unsqueeze(1)
        w_hl = w_hl.unsqueeze(0).unsqueeze(1)
        w_hh = w_hh.unsqueeze(0).unsqueeze(1)
        filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0)
        self.register_buffer('filters', filters)

    def forward(self, x):
        B, _, H, W = x.shape
        x = x.view(B, 4, -1, H, W).transpose(1, 2)
        C = x.shape[1]
        x = x.reshape(B, -1, H, W)
        filters = self.filters.repeat(C, 1, 1, 1)
        return F.conv_transpose2d(x, filters, stride=2, groups=C)


# ========== 导入VSSBlock ==========
try:
    from .ss2d import VSSBlock
except ImportError:
    # 如果无法导入，提供一个简化版VSSBlock
    class VSSBlock(nn.Module):
        """简化版VSSBlock，用于演示"""

        def __init__(self, hidden_dim, drop_path=0., norm_layer=nn.LayerNorm,
                     attn_drop_rate=0., d_state=16, d_conv=4, expand=2., **kwargs):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.norm = norm_layer(hidden_dim)
            self.conv1 = nn.Conv2d(hidden_dim, hidden_dim * expand, 1)
            self.conv2 = nn.Conv2d(hidden_dim * expand, hidden_dim, 1)
            self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        def forward(self, x):
            # x: [B, H, W, C]
            shortcut = x
            x = self.norm(x)
            x = x.permute(0, 3, 1, 2)  # [B, C, H, W]
            x = self.conv1(x)
            x = F.gelu(x)
            x = self.conv2(x)
            x = x.permute(0, 2, 3, 1)  # [B, H, W, C]
            return shortcut + self.drop_path(x)


# ========== 轻量级ResNet（可选保留） ==========

class LightweightWaveletResNet(nn.Module):
    """轻量级ResNet，作为VSSM的补充或替代"""

    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels // 2)
        self.dropout1 = nn.Dropout2d(0.1)
        self.conv2 = nn.Conv2d(in_channels // 2, in_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(in_channels)
        self.dropout2 = nn.Dropout2d(0.1)
        nn.utils.spectral_norm(self.conv1)
        nn.utils.spectral_norm(self.conv2)

    def forward(self, x):
        identity = x
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.dropout1(out)
        out = F.gelu(self.bn2(self.conv2(out)))
        out = self.dropout2(out)
        return identity + out * 0.5


# ========== EPA优化器（保持不变） ==========

class LightweightEPAOptimizer(nn.Module):
    def __init__(self, input_size, hidden_size, proj_size, num_heads=4, qkv_bias=False,
                 channel_attn_drop=0.1, spatial_attn_drop=0.1, num_organs=13):
        super().__init__()
        self.num_heads = min(4, num_heads)
        self.temperature = nn.Parameter(torch.ones(1, 1, 1))
        self.qkv_proj = nn.Linear(hidden_size, hidden_size * 2, bias=qkv_bias)
        self.proj = nn.Linear(input_size, proj_size)
        self.attn_drop = nn.Dropout(max(0.2, channel_attn_drop))
        self.attn_drop_2 = nn.Dropout(max(0.2, spatial_attn_drop))
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        self.organ_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 4, 1),
            nn.Sigmoid()
        )

        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, x):
        if x.dim() == 4:
            B, C, H, W = x.shape
            x_seq = x.flatten(2).transpose(1, 2)
        else:
            B, N, C = x.shape
            H = W = int(math.sqrt(N))
            x_seq = x

        qkv = self.qkv_proj(x_seq).reshape(B, -1, 2, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, v = qkv[0], qkv[1]

        q = F.normalize(q, dim=-1)
        k = F.normalize(v, dim=-1)

        attn_CA = (q @ k.transpose(-2, -1)) * self.temperature
        attn_CA = self.attn_drop(F.softmax(attn_CA, dim=-1))
        x_CA = (attn_CA @ v).permute(0, 3, 1, 2).reshape(B, -1, C)

        v_projected = self.proj(v.transpose(-2, -1))
        attn_SA = (q.permute(0, 1, 3, 2) @ v_projected) * self.temperature
        attn_SA = self.attn_drop_2(F.softmax(attn_SA, dim=-1))
        x_SA = (attn_SA @ v_projected.transpose(-2, -1)).permute(0, 3, 1, 2).reshape(B, -1, C)

        output = self.out_proj(x_CA + x_SA)
        output = output.transpose(1, 2).reshape(B, C, H, W)

        organ_weights = self.organ_attention(output)
        return output * (1 + organ_weights.view(B, 1, 1, 1) * 0.15)


# ========== 增强版：高低频分别VSSM处理的WaveletFusion ==========

class EnhancedAbdominalWaveletFusion(nn.Module):
    """
    增强版腹部小波融合：
    1. DWT分解为LL, LH, HL, HH
    2. 高频分支(LH+HL+HH)送入VSSM处理
    3. 低频分支(LL)送入VSSM处理
    4. IDWT重建
    5. 器官注意力增强
    """

    def __init__(self, in_channels, wave='haar', drop_path=0.1, d_state=16, expand=2.):
        super().__init__()
        print(f"🌊 Creating Enhanced Abdominal Wavelet Fusion with VSSM (channels={in_channels})")

        # 小波变换模块
        self.dwt = LightweightDWT_2D(wave)
        self.idwt = LightweightIDWT_2D(wave)

        # ========== 高频分支处理 ==========
        # 高频融合 (LH+HL+HH)
        self.high_fusion = nn.Conv2d(in_channels * 3, in_channels, kernel_size=1)

        # 高频VSSM处理 (输入输出都是in_channels)
        self.high_vssm = VSSBlock(
            hidden_dim=in_channels,
            drop_path=drop_path,
            norm_layer=nn.LayerNorm,
            attn_drop_rate=0.2,
            d_state=d_state,
            d_conv=4,
            expand=expand
        )

        # 高频恢复 (如果需要调整通道数)
        self.high_expand = nn.Conv2d(in_channels, in_channels * 3, kernel_size=1)

        # ========== 低频分支处理 ==========
        # 低频VSSM处理 (LL)
        self.low_vssm = VSSBlock(
            hidden_dim=in_channels,
            drop_path=drop_path,
            norm_layer=nn.LayerNorm,
            attn_drop_rate=0.2,
            d_state=d_state,
            d_conv=4,
            expand=expand
        )

        # 可选：多尺度特征融合
        self.fusion_conv = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)

        # ========== 器官注意力 ==========
        self.organ_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, max(8, in_channels // 4), 1),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Conv2d(max(8, in_channels // 4), 1, 1),
            nn.Sigmoid()
        )

        # 归一化
        self.norm = nn.LayerNorm(in_channels) if in_channels <= 512 else nn.BatchNorm2d(in_channels)

        print(f"   ✅ Enhanced Wavelet Fusion with VSSM initialized")
        print(f"      - High freq branch: {in_channels * 3}→{in_channels}→VSSM→{in_channels * 3}")
        print(f"      - Low freq branch: {in_channels}→VSSM→{in_channels}")

    def forward(self, x1, x2=None):
        """
        Args:
            x1: 输入特征 [B, C, H, W]
            x2: 可选的下采样特征（用于多尺度融合）
        Returns:
            增强后的特征 [B, C, H, W]
        """
        b, c, h, w = x1.shape

        # ========== 1. DWT分解 ==========
        x_dwt = self.dwt(x1)  # [B, 4C, H/2, W/2]

        # 分离四个分量
        ll, lh, hl, hh = x_dwt.split(c, 1)
        # ll: [B, C, H/2, W/2] - 低频
        # lh, hl, hh: [B, C, H/2, W/2] - 三个高频分量

        # ========== 2. 高频分支处理 ==========
        # 2.1 高频融合
        high_fused = torch.cat([
            lh * 0.8, # 水平高频
            hl * 0.8,  # 垂直高频
            hh * 0.6  # 对角高频（权重最低）
        ], dim=1)  # [B, 3C, H/2, W/2]

        # 2.2 降维到C通道
        high_compact = self.high_fusion(high_fused)  # [B, C, H/2, W/2]

        # 2.3 重排列为[B, H/2, W/2, C]送入VSSM
        high_compact_seq = high_compact.permute(0, 2, 3, 1).contiguous()  # [B, H/2, W/2, C]

        # 2.4 VSSM处理高频特征
        high_enhanced_seq = self.high_vssm(high_compact_seq)  # [B, H/2, W/2, C]

        # 2.5 转回[B, C, H/2, W/2]
        high_enhanced = high_enhanced_seq.permute(0, 3, 1, 2).contiguous()  # [B, C, H/2, W/2]

        # 2.6 恢复通道数到3C
        high_enhanced_expanded = self.high_expand(high_enhanced)  # [B, 3C, H/2, W/2]

        # ========== 3. 低频分支处理 ==========
        # 3.1 重排列LL为[B, H/2, W/2, C]
        ll_seq = ll.permute(0, 2, 3, 1).contiguous()  # [B, H/2, W/2, C]

        # 3.2 VSSM处理低频特征
        ll_enhanced_seq = self.low_vssm(ll_seq)  # [B, H/2, W/2, C]

        # 3.3 转回[B, C, H/2, W/2]
        ll_enhanced = ll_enhanced_seq.permute(0, 3, 1, 2).contiguous()  # [B, C, H/2, W/2]

        # 3.4 如果有多尺度特征x2，进行融合
        if x2 is not None:
            if ll_enhanced.shape[2] != x2.shape[2]:
                x2 = F.interpolate(x2, size=ll_enhanced.shape[2:], mode='bilinear', align_corners=True)

            # 融合低频增强特征和下采样特征
            ll_enhanced = torch.cat([ll_enhanced, x2], dim=1)  # [B, 2C, H/2, W/2]
            ll_enhanced = self.fusion_conv(ll_enhanced)  # [B, C, H/2, W/2]

        # ========== 4. 重建 ==========
        # 拼接低频和高频特征用于IDWT
        reconstruction = torch.cat([ll_enhanced, high_enhanced_expanded], dim=1)  # [B, 4C, H/2, W/2]

        # IDWT重建
        out_idwt = self.idwt(reconstruction)  # [B, C, H, W]

        # ========== 5. 归一化和注意力 ==========
        if isinstance(self.norm, nn.LayerNorm):
            out_idwt = rearrange(out_idwt, 'b c h w -> b h w c')
            out_idwt = self.norm(out_idwt)
            out_idwt = rearrange(out_idwt, 'b h w c -> b c h w')
        else:
            out_idwt = self.norm(out_idwt)

        # 器官注意力
        organ_att = self.organ_attention(out_idwt)  # [B, 1, 1, 1]

        return out_idwt * (1 + organ_att * 0.2)


# ========== 增强版VSSLayer（使用新的WaveletFusion） ==========

class EnhancedVSSLayer(nn.Module):
    """
    增强版VSSLayer：
    1. LayerNorm
    2. 增强版小波融合 (高低频分别VSSM处理)
    3. 可选的EPA优化器
    4. 残差连接
    """

    def __init__(self, hidden_dim=None, drop_path=0., norm_layer=nn.LayerNorm,
                 attn_drop_rate=0., d_state=16, d_conv=4, expand=2.,
                 wavelet_type='haar', organ_attention_scale=2.0,
                 boundary_enhance=1.5, organ_focus=0.5, num_organs=13,
                 use_epa=True, **kwargs):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.use_epa = use_epa

        print(f"🩺 Creating Enhanced VSSLayer (dim={hidden_dim}, use_epa={use_epa})")

        # ========== VSSM分支 ==========
        from .ss2d import VSSBlock
        self.vss_block = VSSBlock(
            hidden_dim=hidden_dim,
            drop_path=drop_path,
            norm_layer=norm_layer,
            attn_drop_rate=max(0.2, attn_drop_rate),
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            wavelet_type=wavelet_type,
            organ_attention_scale=organ_attention_scale * 0.7,
            boundary_enhance=boundary_enhance * 0.7,
            organ_focus=organ_focus * 0.7,
            num_organs=num_organs,
            **kwargs
        )

        # ========== 增强版小波分支（高低频分别VSSM处理） ==========
        self.wavelet_fusion = EnhancedAbdominalWaveletFusion(
            in_channels=hidden_dim,
            wave=wavelet_type,
            drop_path=drop_path,
            d_state=d_state,
            expand=expand
        )

        # ========== EPA优化器（可选） ==========
        if use_epa:
            input_size = max(16, hidden_dim // 16)
            proj_size = max(32, hidden_dim // 8)
            self.epa_optimizer = LightweightEPAOptimizer(
                input_size=input_size,
                hidden_size=hidden_dim,
                proj_size=proj_size,
                num_heads=min(4, hidden_dim // 32),
                qkv_bias=True,
                num_organs=num_organs
            )

        # ========== 特征融合 ==========
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Dropout2d(0.1)
        )

        self.branch_weight = nn.Parameter(torch.ones(2) * 0.5)
        self.residual_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.Dropout2d(0.1)
        )
        self.drop_path = DropPath(min(0.3, drop_path * 1.5)) if drop_path > 0. else nn.Identity()
        self.norm = nn.LayerNorm(hidden_dim)

        print(f"   ✅ Enhanced VSSLayer initialization complete")

    def forward(self, x):
        """
        输入: [B, H, W, C]
        输出: [B, H, W, C]
        """
        B, H, W, C = x.shape

        # ========== 1. LayerNorm ==========
        x_norm = self.norm(x)

        # ========== 2. VSSM主干 ==========
        vssm_output = self.vss_block(x_norm)  # [B, H, W, C]
        vssm_conv = rearrange(vssm_output, 'b h w c -> b c h w')  # [B, C, H, W]

        # ========== 3. 增强版小波融合 ==========
        x_conv = rearrange(x_norm, 'b h w c -> b c h w')
        x_low = F.avg_pool2d(x_conv, 2, stride=2) if H > 8 and W > 8 else None
        wavelet_output = self.wavelet_fusion(x_conv, x_low)  # [B, C, H, W]

        # ========== 4. 特征融合 ==========
        weights = F.softmax(self.branch_weight * 0.8, dim=0)
        fused_input = torch.cat([
            vssm_conv * weights[0],
            wavelet_output * weights[1]
        ], dim=1)  # [B, 2C, H, W]

        fused = self.feature_fusion(fused_input)  # [B, C, H, W]

        # ========== 5. 可选EPA优化器 ==========
        if self.use_epa:
            fused = self.epa_optimizer(fused)  # [B, C, H, W]

        # ========== 6. 残差连接 ==========
        residual = self.residual_conv(rearrange(x_norm, 'b h w c -> b c h w'))
        output_conv = residual + self.drop_path(fused) * 0.8
        output = rearrange(output_conv, 'b c h w -> b h w c')

        return output


# ========== 轻量级版本（不使用EPA） ==========

class LightweightVSSLayer(EnhancedVSSLayer):
    """轻量级版本，默认不使用EPA优化器"""

    def __init__(self, hidden_dim=None, drop_path=0., norm_layer=nn.LayerNorm,
                 attn_drop_rate=0., d_state=16, d_conv=4, expand=2.,
                 wavelet_type='haar', organ_attention_scale=2.0,
                 boundary_enhance=1.5, organ_focus=0.5, num_organs=13,
                 **kwargs):
        super().__init__(
            hidden_dim=hidden_dim,
            drop_path=drop_path,
            norm_layer=norm_layer,
            attn_drop_rate=attn_drop_rate,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            wavelet_type=wavelet_type,
            organ_attention_scale=organ_attention_scale,
            boundary_enhance=boundary_enhance,
            organ_focus=organ_focus,
            num_organs=num_organs,
            use_epa=False,
            **kwargs
        )


# ========== 适配器类 ==========

class LightweightAbdominalOrganSegmentationOptimizer(nn.Module):
    def __init__(self, hidden_dim, drop_path=0., d_state=16,
                 wavelet_type='haar', organ_attention_scale=2.0,
                 boundary_enhance=1.5, organ_focus=0.5, **kwargs):
        super().__init__()

        print(f"⚕️ Creating Lightweight AbdominalOrganSegmentationOptimizer")

        self.epa_optimizer = LightweightEPAOptimizer(
            input_size=hidden_dim // 16,
            hidden_size=hidden_dim,
            proj_size=hidden_dim // 8,
            num_heads=min(4, hidden_dim // 32),
            qkv_bias=True,
            num_organs=13
        )

        self.residual_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.Dropout2d(0.1)
        )
        self.drop_path = DropPath(min(0.3, drop_path * 1.5)) if drop_path > 0. else nn.Identity()
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        if x.dim() == 4 and x.shape[-1] == self.norm.weight.shape[0]:
            x_norm = self.norm(x)
            x_conv = rearrange(x_norm, 'b h w c -> b c h w')
        else:
            x_conv = x
            if x_conv.dim() == 3:
                x_conv = x_conv.unsqueeze(-1)

        residual = x_conv
        epa_output = self.epa_optimizer(x_conv)
        residual_conv = self.residual_conv(residual)
        output = residual_conv + self.drop_path(epa_output) * 0.8

        if x.dim() == 4 and x.shape[-1] == self.norm.weight.shape[0]:
            output = rearrange(output, 'b c h w -> b h w c')
        return output


# ========== 导出 ==========

# 默认使用增强版
VSSLayer = LightweightVSSLayer  # 轻量级版本（无EPA）
AbdominalWaveletFusion = EnhancedAbdominalWaveletFusion  # 增强版小波融合
EPAOptimizer = LightweightEPAOptimizer
AbdominalOrganSegmentationOptimizer = LightweightAbdominalOrganSegmentationOptimizer

__all__ = [
    'VSSLayer',
    'LightweightVSSLayer',
    'EnhancedVSSLayer',
    'AbdominalOrganSegmentationOptimizer',
    'LightweightAbdominalOrganSegmentationOptimizer',
    'AbdominalWaveletFusion',
    'EnhancedAbdominalWaveletFusion',
    'EPAOptimizer',
    'LightweightEPAOptimizer',
    'DropPath'
]