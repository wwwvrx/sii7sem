import torch
from torch import nn
from torch.nn import functional as F


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base_channels=16):
        super().__init__()
        b = base_channels
        self.enc1, self.enc2, self.enc3 = conv_block(3, b), conv_block(b, b*2), conv_block(b*2, b*4)
        self.bottleneck = conv_block(b*4, b*8)
        self.dec3, self.dec2, self.dec1 = conv_block(b*12, b*4), conv_block(b*6, b*2), conv_block(b*3, b)
        self.output = nn.Conv2d(b, 1, 1)

    def forward(self, image):
        e1 = self.enc1(image)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        x = self.bottleneck(F.max_pool2d(e3, 2))
        for skip, decoder in [(e3, self.dec3), (e2, self.dec2), (e1, self.dec1)]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return self.output(x)


def segmentation_loss(logits, masks):
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probabilities = logits.sigmoid()
    dims = (1, 2, 3)
    dice = (2*(probabilities*masks).sum(dims)+1) / (probabilities.sum(dims)+masks.sum(dims)+1)
    return bce + (1-dice).mean()


def binary_metrics(tp, fp, fn, tn):
    # счётчики суммируются по всем пикселям набора перед расчётом метрик.
    return {'iou': tp / (tp+fp+fn) if tp+fp+fn else 1.,
            'dice': 2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else 1.,
            'pixel_accuracy': (tp+tn) / (tp+fp+fn+tn) if tp+fp+fn+tn else 1.}
