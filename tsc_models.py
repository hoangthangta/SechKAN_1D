"""
Standard deep TSC baselines with their usual (unconstrained) sizes.

FCN and ResNet follow Wang et al. (2017), "Time series classification from
scratch with deep neural networks: A strong baseline".
InceptionTime follows Ismail Fawaz et al. (2020); one network is built here,
the ensemble of 5 is formed by the 5 seeds in run_ucr.py / stats.py.

All models take input of shape (B, L) or (B, C, L) and return logits.
"""

import torch
import torch.nn as nn


def _to_3d(x):
    return x.unsqueeze(1) if x.dim() == 2 else x


class FCN(nn.Module):
    def __init__(self, in_channels=1, num_classes=2, filters=(128, 256, 128), kernels=(8, 5, 3)):
        super().__init__()
        layers, c = [], in_channels
        for f, k in zip(filters, kernels):
            layers += [nn.Conv1d(c, f, k, padding="same"), nn.BatchNorm1d(f), nn.ReLU()]
            c = f
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        x = self.features(_to_3d(x))
        return self.fc(x.mean(-1))


class _ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernels=(8, 5, 3)):
        super().__init__()
        layers, c = [], in_ch
        for i, k in enumerate(kernels):
            layers += [nn.Conv1d(c, out_ch, k, padding="same"), nn.BatchNorm1d(out_ch)]
            if i < len(kernels) - 1:
                layers.append(nn.ReLU())
            c = out_ch
        self.body = nn.Sequential(*layers)
        self.short = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1), nn.BatchNorm1d(out_ch))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + self.short(x))


class ResNetTSC(nn.Module):
    def __init__(self, in_channels=1, num_classes=2, filters=(64, 128, 128)):
        super().__init__()
        blocks, c = [], in_channels
        for f in filters:
            blocks.append(_ResBlock(c, f))
            c = f
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        x = self.blocks(_to_3d(x))
        return self.fc(x.mean(-1))


class _InceptionModule(nn.Module):
    def __init__(self, in_ch, nf=32, kernels=(40, 20, 10), bottleneck=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_ch, bottleneck, 1, bias=False) if in_ch > 1 else nn.Identity()
        b = bottleneck if in_ch > 1 else in_ch
        # odd kernels keep 'same' padding symmetric
        self.convs = nn.ModuleList(
            [nn.Conv1d(b, nf, k - 1 if k % 2 == 0 else k, padding="same", bias=False) for k in kernels]
        )
        self.pool_conv = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(in_ch, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(kernels) + 1))
        self.act = nn.ReLU()

    def forward(self, x):
        z = self.bottleneck(x)
        out = [conv(z) for conv in self.convs] + [self.pool_conv(x)]
        return self.act(self.bn(torch.cat(out, 1)))


class InceptionTimeNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=2, nf=32, depth=6, residual=True):
        super().__init__()
        self.residual = residual
        self.modules_ = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        c, res_c = in_channels, in_channels
        out_c = nf * 4
        for d in range(depth):
            self.modules_.append(_InceptionModule(c, nf))
            c = out_c
            if residual and d % 3 == 2:
                self.shortcuts.append(nn.Sequential(nn.Conv1d(res_c, out_c, 1, bias=False), nn.BatchNorm1d(out_c)))
                res_c = out_c
        self.act = nn.ReLU()
        self.fc = nn.Linear(out_c, num_classes)

    def forward(self, x):
        x = _to_3d(x)
        res = x
        for d, m in enumerate(self.modules_):
            x = m(x)
            if self.residual and d % 3 == 2:
                x = self.act(x + self.shortcuts[d // 3](res))
                res = x
        return self.fc(x.mean(-1))
