from collections import OrderedDict

import torch
import torch.nn as nn


# =====================
# Attention Gate (支持分层激活函数)
# =====================
class AttentionGate(nn.Module):
    """
    Additive Attention Gate

    当前设置（用于公平对比实验）:
        - 所有层统一使用 ReLU ✅（推荐用于 BCE / Dice）

    可选改进（已保留在注释中）:
        - 浅层 ReLU + 深层 GELU（用于 BCE+Dice 提升性能）
    """

    def __init__(self, F_g, F_l, F_int, layer_depth=4):
        super(AttentionGate, self).__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        # ===============================
        # ✅ 当前使用：全 ReLU（推荐用于对照实验）
        # ===============================
        self.activation = nn.ReLU(inplace=True)

        # ===============================
        # 🔥 可选：分层激活（ReLU + GELU）
        # 用于 BCE+Dice 实验（性能优化版本）
        # ===============================
        # if layer_depth == 1:
        #     self.activation = nn.ReLU(inplace=True)
        # else:
        #     self.activation = nn.GELU()

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        psi = self.activation(g1 + x1)
        psi = self.psi(psi)

        return x * psi


# =====================
# Attention U-Net (带分层Attention Gate)
# =====================
class AttentionUNet(nn.Module):
    """
    Attention U-Net with layer-adaptive activation in Attention Gates.

    配置:
        - Attention Gate #1 (最浅层, 靠近输出): ReLU
        - Attention Gate #2-4 (深层, 靠近瓶颈): GELU
    """

    def __init__(self, in_channels=3, out_channels=1, init_features=32):
        super(AttentionUNet, self).__init__()

        features = init_features

        # ==================== Encoder ====================
        self.encoder1 = AttentionUNet._block(in_channels, features, name="enc1")
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder2 = AttentionUNet._block(features, features * 2, name="enc2")
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder3 = AttentionUNet._block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder4 = AttentionUNet._block(features * 4, features * 8, name="enc4")
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # ==================== Bottleneck ====================
        self.bottleneck = AttentionUNet._block(features * 8, features * 16, name="bottleneck")

        # ==================== Decoder with Attention Gates ====================
        # Decoder 4 (最深, 靠近瓶颈) - GELU
        self.upconv4 = nn.ConvTranspose2d(
            features * 16, features * 8, kernel_size=2, stride=2
        )
        self.att4 = AttentionGate(features * 8, features * 8, features * 4, layer_depth=4)
        self.decoder4 = AttentionUNet._block((features * 8) * 2, features * 8, name="dec4")

        # Decoder 3 - GELU
        self.upconv3 = nn.ConvTranspose2d(
            features * 8, features * 4, kernel_size=2, stride=2
        )
        self.att3 = AttentionGate(features * 4, features * 4, features * 2, layer_depth=3)
        self.decoder3 = AttentionUNet._block((features * 4) * 2, features * 4, name="dec3")

        # Decoder 2 - GELU
        self.upconv2 = nn.ConvTranspose2d(
            features * 4, features * 2, kernel_size=2, stride=2
        )
        self.att2 = AttentionGate(features * 2, features * 2, features, layer_depth=2)
        self.decoder2 = AttentionUNet._block((features * 2) * 2, features * 2, name="dec2")

        # Decoder 1 (最浅, 靠近输出) - ReLU
        self.upconv1 = nn.ConvTranspose2d(
            features * 2, features, kernel_size=2, stride=2
        )
        self.att1 = AttentionGate(features, features, features // 2, layer_depth=1)
        self.decoder1 = AttentionUNet._block(features * 2, features, name="dec1")

        # ==================== Output ====================
        self.conv = nn.Conv2d(
            in_channels=features, out_channels=out_channels, kernel_size=1
        )

    def forward(self, x):
        # ==================== Encoder ====================
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        # ==================== Decoder with Attention ====================
        # Decoder 4
        dec4 = self.upconv4(bottleneck)
        if dec4.shape[2:] != enc4.shape[2:]:
            enc4 = self._crop(enc4, dec4)
        enc4 = self.att4(dec4, enc4)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        # Decoder 3
        dec3 = self.upconv3(dec4)
        if dec3.shape[2:] != enc3.shape[2:]:
            enc3 = self._crop(enc3, dec3)
        enc3 = self.att3(dec3, enc3)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        # Decoder 2
        dec2 = self.upconv2(dec3)
        if dec2.shape[2:] != enc2.shape[2:]:
            enc2 = self._crop(enc2, dec2)
        enc2 = self.att2(dec2, enc2)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        # Decoder 1
        dec1 = self.upconv1(dec2)
        if dec1.shape[2:] != enc1.shape[2:]:
            enc1 = self._crop(enc1, dec1)
        enc1 = self.att1(dec1, enc1)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        # ==================== Output ====================
        return torch.sigmoid(self.conv(dec1))

    @staticmethod
    def _crop(target, reference):
        """裁剪 target 到 reference 的尺寸"""
        _, _, h, w = reference.shape
        return target[:, :, :h, :w]

    @staticmethod
    def _block(in_channels, features, name):
        return nn.Sequential(
            OrderedDict(
                [
                    (
                        name + "conv1",
                        nn.Conv2d(
                            in_channels=in_channels,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm1", nn.BatchNorm2d(num_features=features)),
                    (name + "relu1", nn.ReLU(inplace=True)),
                    (
                        name + "conv2",
                        nn.Conv2d(
                            in_channels=features,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm2", nn.BatchNorm2d(num_features=features)),
                    (name + "relu2", nn.ReLU(inplace=True)),
                ]
            )
        )