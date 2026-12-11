"""U-Net with an ImageNet-pretrained torchvision encoder (no extra packages: runs on stock Kaggle images).

Dead zones are small (median ~135 um^2, ~1 cell), so the decoder goes back to full resolution and gets an extra
shallow full-resolution branch from the input: object borders decide IoU >= 0.5 for objects of ~10-20 px.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ENCODERS = ("resnet18", "resnet34", "resnet50", "efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
            "efficientnet_b3", "efficientnet_b4")


def conv_bn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.a, self.b = conv_bn(cin, cout), conv_bn(cout, cout)

    def forward(self, x):
        return self.b(self.a(x))


def adapt_first_conv(conv, in_ch, rgb_first=False):
    """Pretrained RGB filters -> `in_ch` input channels. Default: mean over RGB, spread evenly (keeps activation
    scale). rgb_first (input = RGB composite + extra channels): the RGB filters stay on channels 0-2 and the extra
    channels start at zero, so at the start the network is exactly the pretrained one on the composite."""
    if in_ch == conv.in_channels:
        return conv
    new = nn.Conv2d(in_ch, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        if rgb_first and in_ch > conv.in_channels:
            new.weight.zero_()
            new.weight[:, :conv.in_channels].copy_(conv.weight)
        else:
            new.weight.copy_(conv.weight.mean(1, keepdim=True).repeat(1, in_ch, 1, 1) * 3.0 / in_ch)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class ResNetEncoder(nn.Module):
    def __init__(self, name, in_ch, pretrained, rgb_first=False):
        super().__init__()
        weights = None
        if pretrained:
            weights = {"resnet18": "IMAGENET1K_V1", "resnet34": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2"}[name]
        r = getattr(torchvision.models, name)(weights=weights)
        r.conv1 = adapt_first_conv(r.conv1, in_ch, rgb_first)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        wide = name == "resnet50"
        self.channels = [64] + ([256, 512, 1024, 2048] if wide else [64, 128, 256, 512])  # strides 2..32

    def forward(self, x):
        f = [self.stem(x)]
        y = self.pool(f[0])
        for layer in self.layers:
            y = layer(y)
            f.append(y)
        return f


class EfficientNetEncoder(nn.Module):
    def __init__(self, name, in_ch, pretrained, rgb_first=False):
        super().__init__()
        m = getattr(torchvision.models, name)(weights="IMAGENET1K_V1" if pretrained else None)
        feats = m.features
        feats[0][0] = adapt_first_conv(feats[0][0], in_ch, rgb_first)
        # strides 2, 4, 8, 16, 32
        self.stages = nn.ModuleList([feats[0:2], feats[2:3], feats[3:4], feats[4:6], feats[6:8]])
        with torch.no_grad():
            y, ch = torch.zeros(1, in_ch, 64, 64), []
            for st in self.stages:
                y = st(y)
                ch.append(y.shape[1])
        self.channels = ch

    def forward(self, x):
        f, y = [], x
        for st in self.stages:
            y = st(y)
            f.append(y)
        return f


def make_encoder(name, in_ch, pretrained, rgb_first=False):
    if name.startswith("resnet"):
        return ResNetEncoder(name, in_ch, pretrained, rgb_first)
    if name.startswith("efficientnet"):
        return EfficientNetEncoder(name, in_ch, pretrained, rgb_first)
    raise ValueError(f"unknown encoder {name}; known: {ENCODERS}")


class UNet(nn.Module):
    """Encoder features at strides 2..32 -> decoder with skips -> full resolution (+ shallow full-res branch) ->
    1 logit per pixel (dead zone). Input: per-channel normalised image in ~[0, 1]."""

    def __init__(self, encoder="resnet34", in_ch=3, pretrained=True, dec=(256, 128, 64, 32), full_res=16,
                 head_bias=-4.0, rgb_first=False):
        super().__init__()
        self.enc = make_encoder(encoder, in_ch, pretrained, rgb_first)
        c = self.enc.channels
        self.dec = nn.ModuleList([Block(c[4] + c[3], dec[0]), Block(dec[0] + c[2], dec[1]),
                                  Block(dec[1] + c[1], dec[2]), Block(dec[2] + c[0], dec[3])])
        self.full = Block(in_ch, full_res) if full_res else None
        self.dec0 = Block(dec[3] + (full_res or 0), dec[3])
        self.head = nn.Conv2d(dec[3], 1, 1)
        nn.init.constant_(self.head.bias, head_bias)  # rare positives: start near p ~ 0.02

    def forward(self, x):
        x = (x - 0.5) / 0.25
        f = self.enc(x)
        y = f[4]
        for blk, skip in zip(self.dec, (f[3], f[2], f[1], f[0])):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = blk(torch.cat([y, skip], 1))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if self.full is not None:
            y = torch.cat([y, self.full(x)], 1)
        return self.head(self.dec0(y))


def build(cfg, in_ch, pretrained=None):
    return UNet(encoder=cfg["encoder"], in_ch=in_ch, pretrained=cfg["pretrained"] if pretrained is None else pretrained,
                full_res=cfg["full_res"], rgb_first=cfg.get("inputs", ["composite"])[0] == "composite")
