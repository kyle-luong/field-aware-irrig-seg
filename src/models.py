"""Model factory.

Modern baselines:
  - deeplabv3plus : DeepLabV3+ (CNN, ResNet50 encoder).
  - segformer     : SegFormer with MiT-B2 encoder.
  - swinv2        : Swin Transformer V2 base + UPerNet decoder. Encoder needs
                    256x256 (window=8 -> divisible-by-8 constraint), so we
                    interpolate to 256 in the forward pass and back at the end.

When in_channels > 3 with pretrained weights, the first conv is initialized via
RGB+zero: channels 0..2 keep the pretrained 3-channel weights unchanged (so the
layer-1 output for the RGB sub-input is identical to the pretrained model's),
and channels 3..N-1 are zero so they contribute nothing at init. Training then
learns to use the extra channels via standard backprop -- gradient flow into
zero-init weights is fine. Mean-replicate was tried first but destroys the
per-color discriminative structure ImageNet's first conv learned, leaving the
rest of the encoder downstream-corrupted; the model then collapses to majority
class. RGB+zero leaves the encoder pristine at init.
"""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model(arch: str, encoder: str, in_channels: int, num_classes: int,
                pretrained: bool = True) -> nn.Module:
    weights = "imagenet" if pretrained else None
    net = _build(arch, encoder, in_channels, num_classes, weights)
    if pretrained and in_channels > 3:
        rgb = _build(arch, encoder, 3, num_classes, weights)
        _rgb_plus_zero_first_conv(net, rgb)
        del rgb
    if arch == "upernet" and "swinv2" in encoder:
        net = _ResizeWrapper(net, target=256)
    return net


def _build(arch, encoder, in_channels, num_classes, weights):
    if arch == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=weights,
                                 in_channels=in_channels, classes=num_classes)
    if arch == "segformer":
        return smp.Segformer(encoder_name=encoder, encoder_weights=weights,
                             in_channels=in_channels, classes=num_classes)
    if arch == "upernet":
        return smp.UPerNet(encoder_name=encoder, encoder_weights=weights,
                           in_channels=in_channels, classes=num_classes)
    raise ValueError(f"unknown arch: {arch}")


def _first_conv(model: nn.Module) -> nn.Conv2d:
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            return m
    raise RuntimeError("no Conv2d found in model")


@torch.no_grad()
def _rgb_plus_zero_first_conv(model: nn.Module, rgb_model: nn.Module) -> None:
    new = _first_conv(model)
    src = _first_conv(rgb_model)
    new.weight.data.zero_()
    new.weight.data[:, :3].copy_(src.weight.data)
    if src.bias is not None and new.bias is not None:
        new.bias.data.copy_(src.bias.data)


class _ResizeWrapper(nn.Module):
    def __init__(self, net: nn.Module, target: int):
        super().__init__()
        self.net = net
        self.target = target

    def forward(self, x):
        h, w = x.shape[-2:]
        if (h, w) != (self.target, self.target):
            x = F.interpolate(x, size=(self.target, self.target), mode="bilinear", align_corners=False)
        y = self.net(x)
        if y.shape[-2:] != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return y
