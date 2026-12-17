import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Defensive alignment for odd input dimensions.
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base=16):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)
        self.down4 = Down(base * 8, base * 16)
        self.up1 = Up(base * 16, base * 8, base * 8)
        self.up2 = Up(base * 8, base * 4, base * 4)
        self.up3 = Up(base * 4, base * 2, base * 2)
        self.up4 = Up(base * 2, base, base)
        self.outc = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)



import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
)


class SeparableConv(nn.Module):
    """
    Depthwise Separable Convolution:
    Tách convolution thông thường thành:
    1. Depthwise convolution
    2. Pointwise convolution
    """

    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            # Mỗi channel có một kernel convolution riêng.
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            # Kết hợp thông tin giữa các channels.
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MobileUpBlock(nn.Module):
    """
    Upsampling + Skip Connection + Feature Refinement.
    """

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()

        self.reduce = nn.Sequential(
            nn.Conv2d(
                in_ch + skip_ch,
                out_ch,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        self.refine = nn.Sequential(
            SeparableConv(out_ch),
            SeparableConv(out_ch),
        )

    def forward(self, x, skip):
        # Đưa feature map lên cùng kích thước với skip.
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # Ghép feature map theo chiều channel.
        x = torch.cat([x, skip], dim=1)

        x = self.reduce(x)
        x = self.refine(x)

        return x


class MobileNetV3UNet(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        pretrained=True,
    ):
        super().__init__()

        if in_channels != 3:
            raise ValueError(
                "MobileNetV3 pretrained yêu cầu input RGB có 3 channels."
            )

        # Khởi tạo MobileNetV3-Small.
        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained
            else None
        )

        backbone = mobilenet_v3_small(weights=weights)
        self.encoder = backbone.features

        # Bottleneck: 576 channels -> 256 channels.
        self.bottleneck = nn.Sequential(
            nn.Conv2d(576, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Decoder.
        self.up1 = MobileUpBlock(256, 40, 128)
        self.up2 = MobileUpBlock(128, 24, 96)
        self.up3 = MobileUpBlock(96, 16, 64)
        self.up4 = MobileUpBlock(64, 16, 32)

        # Khôi phục kích thước về bằng input.
        self.final_up = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            SeparableConv(16),
        )

        self.outc = nn.Conv2d(
            16,
            out_channels,
            kernel_size=1,
        )

    def forward(self, x):
        input_size = x.shape[-2:]

        # Lấy các feature map từ MobileNetV3.
        features = {}

        for index, layer in enumerate(self.encoder):
            x = layer(x)

            if index in (0, 1, 3, 4, 12):
                features[index] = x

        # Bottleneck tại feature cuối cùng.
        x = self.bottleneck(features[12])

        # Decoder + Skip Connections.
        x = self.up1(x, features[4])  # 5 -> 10
        x = self.up2(x, features[3])  # 10 -> 20
        x = self.up3(x, features[1])  # 20 -> 40
        x = self.up4(x, features[0])  # 40 -> 80

        # 80 -> 160.
        x = F.interpolate(
            x,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        x = self.final_up(x)

        return self.outc(x)
