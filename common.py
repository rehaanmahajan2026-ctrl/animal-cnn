"""Shared by notebook.ipynb and inference.py: models, preprocessing, decision rule."""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from PIL import Image, ImageOps

SIZE = 128
FAMILIAR = ["buffalo", "cat", "chicken", "cow", "dog", "goat", "horse", "pig", "sheep"]
UNFAMILIAR = ["camel", "donkey"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def load_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")

def preprocess(img):
    """PIL image -> normalised 3x128x128 tensor."""
    img = img.resize((SIZE, SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD

class PlainCNN(nn.Module):
    def __init__(self, n, bn=False):
        super().__init__()
        layers, c_in = [], 3
        for i, c in enumerate([16, 32, 64, 128]):
            layers.append(nn.Conv2d(c_in, c, 3, stride=2 if i == 0 else 1, padding=1, bias=not bn))
            if bn: layers.append(nn.BatchNorm2d(c))
            layers.append(nn.ReLU())
            if i: layers.append(nn.MaxPool2d(2))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, n)
    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))

def conv_bn(i, o, k=3, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o))

class Block(nn.Module):
    """Depthwise-separable residual block."""
    def __init__(self, i, o, s):
        super().__init__()
        self.body = nn.Sequential(conv_bn(i, i, 3, s, i), nn.ReLU(), conv_bn(i, o, 1), nn.ReLU(),
                                  conv_bn(o, o, 3, 1, o), nn.ReLU(), conv_bn(o, o, 1))
        self.skip = nn.Identity() if (i == o and s == 1) else conv_bn(i, o, 1, s)
    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))

class SepResNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(3, 32, 3, 2), nn.ReLU())
        self.blocks = nn.Sequential(Block(32, 64, 2), Block(64, 128, 2), Block(128, 128, 1),
                                    Block(128, 256, 2))
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(256, n)
    def forward(self, x):
        return self.head(self.drop(self.blocks(self.stem(x)).mean((2, 3))))

def build_model(arch, n=len(FAMILIAR), pretrained=False):
    if arch == "plain": return PlainCNN(n)
    if arch == "plain_bn": return PlainCNN(n, bn=True)
    if arch == "sepres": return SepResNet(n)
    if arch == "mnv3":
        import timm
        return timm.create_model("mobilenetv3_small_050", pretrained=pretrained, num_classes=n)
    raise ValueError(arch)

def count_params(m):
    return sum(p.numel() for p in m.parameters())  # includes frozen ones

def count_macs(model):
    """Multiply-accumulates of all Conv2d and Linear layers for one 128x128 image."""
    total, hooks = [0], []
    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            total[0] += mod.weight[0].numel() * out.shape[1] * out.shape[2] * out.shape[3]
        else:
            total[0] += mod.in_features * out.numel()
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, SIZE, SIZE))
    for h in hooks: h.remove()
    return total[0]

def decide(logits, temperature, threshold, classes):
    """logits: 1-D tensor. Returns (label, confidence, action)."""
    p = torch.softmax(logits / temperature, 0)
    conf, idx = p.max(0)
    if conf.item() < threshold:
        return "unfamiliar", conf.item(), "record"
    return classes[idx.item()], conf.item(), "skip"
