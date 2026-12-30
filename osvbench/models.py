"""The small CNN of baselines B2-B4, its training (SigNet-F manner) and Siamese fine-tuning."""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

CNN_INPUT = (64, 96)  # the 80x128 images are reduced to this size for the CNN


class Net(nn.Module):
    """Four convolutional blocks and a 256-dimensional embedding.

    Heads: writer classification (wh) and genuine/forgery (fh), used only in training.
    """

    def __init__(self, n_writers):
        super().__init__()

        def blk(i, o, k):
            return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))

        self.f = nn.Sequential(blk(1, 16, 5), blk(16, 32, 3), blk(32, 64, 3), blk(64, 96, 3),
                               nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(),
                               nn.Linear(96 * 6, 256), nn.BatchNorm1d(256), nn.ReLU())
        self.wh = nn.Linear(256, n_writers)
        self.fh = nn.Linear(256, 1)

    def forward(self, x):
        e = self.f(x)
        return e, self.wh(e), self.fh(e).squeeze(1)


def tens(X):
    return Fnn.interpolate(torch.from_numpy(X.astype(np.float32) / 255.)[:, None], size=CNN_INPUT, mode="area")


@torch.no_grad()
def embed(net, X):
    net.eval()
    return torch.cat([net.f(tens(X[i:i + 256])) for i in range(0, len(X), 256)]).numpy()


def load_net(path, n_writers):
    net = Net(n_writers)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


def augment(x):
    """Small random affine transformation: scale +/-5%, rotation +/-0.05 rad, shift +/-4%."""
    n = len(x)
    th = torch.zeros(n, 2, 3)
    sc = 1 + 0.1 * (torch.rand(n) - 0.5)
    r = 0.1 * (torch.rand(n) - 0.5)
    th[:, 0, 0] = sc * torch.cos(r); th[:, 0, 1] = -torch.sin(r)
    th[:, 1, 0] = torch.sin(r);      th[:, 1, 1] = sc * torch.cos(r)
    th[:, :, 2] = 0.08 * (torch.rand(n, 2) - 0.5)
    return Fnn.grid_sample(x, Fnn.affine_grid(th, x.shape, align_corners=False), align_corners=False)


def train_cnn(X, w, g, epochs=10, lam=0.5, seed=0, verbose=True):
    """Writer classification on genuine signatures + genuine/forgery loss, equal weight (lam=0.5)."""
    torch.manual_seed(seed)
    ws = np.unique(w); wi = {x: i for i, x in enumerate(ws)}
    Xt = tens(X); y = torch.tensor([wi[x] for x in w]); gt = torch.tensor(g, dtype=torch.float32)
    net = Net(len(ws))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt)); tl = 0.0; t = time.time()
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            e, lw, lf = net(augment(Xt[b])); gm = gt[b] == 1
            loss = (1 - lam) * Fnn.cross_entropy(lw[gm], y[b][gm]) + \
                lam * Fnn.binary_cross_entropy_with_logits(lf, 1 - gt[b])
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(b)
        sch.step()
        if verbose:
            print(f"  CNN epoch {ep + 1}/{epochs}  loss {tl / len(Xt):.3f}  {time.time() - t:.0f}s", flush=True)
    return net


def siamese_finetune(net, X, w, g, epochs=4, iters=120, margin=0.5, seed=3, verbose=True):
    """Contrastive fine-tuning on genuine-genuine (1) and genuine-skilled (0) pairs of the source writers."""
    Xt = tens(X); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.f.parameters(), 2e-4)
    for ep in range(epochs):
        net.train(); tl = 0.0; t = time.time()
        for _ in range(iters):
            xs = rng.choice(np.unique(w), 16, replace=False); a = []; b = []; lab = []
            for x in xs:
                gi = np.where((w == x) & (g == 1))[0]; fi = np.where((w == x) & (g == 0))[0]
                p = rng.choice(gi, 2, replace=False)
                a += [p[0], p[0]]; b += [p[1], rng.choice(fi)]; lab += [1, 0]
            ea = Fnn.normalize(net.f(augment(Xt[a])), dim=1); eb = Fnn.normalize(net.f(augment(Xt[b])), dim=1)
            d = (ea - eb).norm(dim=1); L = torch.tensor(lab, dtype=torch.float32)
            loss = (L * d ** 2 + (1 - L) * Fnn.relu(margin - d) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        if verbose:
            print(f"  Siamese epoch {ep + 1}/{epochs}  loss {tl / iters:.4f}  {time.time() - t:.0f}s", flush=True)
    return net
