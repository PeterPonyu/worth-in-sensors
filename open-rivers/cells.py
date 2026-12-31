"""Three models of a river, all given the same weather, one day after the other.

Free     LSTM with 256 units, as in the standard benchmark (Kratzert et al. 2021). It may produce water that never fell.
Exact    mass-conserving LSTM (Hoedt et al., ICML 2021): 64 stores of water. Rain is shared out among the stores, a part of every store leaves, the rest is moved about. What leaves the
         first store goes to the air. So a river never carries more than has fallen, but it may lose any amount.
Opened   the same with one constant inflow per river. Its size starts from the balance of the training years and is learned.

The stores have no fast library, so several networks are trained side by side: every tensor has a leading dimension for the network.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Free(nn.Module):
    m = 1

    def __init__(self, inputs, mean, std, width=256, drop=.4):
        super().__init__()
        self.cell, self.drop, self.out = nn.LSTM(inputs, width, batch_first=True), nn.Dropout(drop), nn.Linear(width, 1)
        with torch.no_grad():
            self.cell.bias_hh_l0[width:2 * width] = 3.                                                # keep what was learned at first
        self.mean, self.std = mean, std

    def forward(self, x, rain, river):
        """x: 1 x b x days x inputs (the first is the scaled rain). -> flow in mm a day, 1 x b x days"""
        return (self.out(self.drop(self.cell(x[0])[0]))[..., 0] * self.std + self.mean)[None]


def shares(a):
    """Positive shares that add up to one (softmax, as in the formulas of the paper)"""
    return torch.softmax(a, -1)


class Stores(nn.Module):
    def __init__(self, m, inputs, width=64, inflow=None, seeds=None, chunk=0):
        """inflow: m x rivers, mm a day at the start, or None for the exact model. chunk: days between two checkpoints, to save memory (0: none)"""
        super().__init__()
        self.m, self.width, self.streams, self.chunk = m, width, 1 if inflow is None else 2, chunk
        n, outs = inputs + width, (width, *[width] * self.streams, width * width)
        W = torch.zeros(m, n, sum(outs))
        for k in range(m):
            torch.manual_seed(k if seeds is None else seeds[k])
            for part in W[k].split(outs, -1):
                nn.init.orthogonal_(part)
        self.W, self.b = nn.Parameter(W), nn.Parameter(torch.zeros(m, 1, sum(outs)))
        with torch.no_grad():
            self.b[..., :width] = -3.                                                                 # the stores begin nearly closed
        self.size = None if inflow is None else nn.Parameter(torch.log(torch.expm1(inflow.clamp(min=.01))))

    def days(self, x, water, c):
        out, k = [], self.width
        for t in range(x.shape[2]):
            g = torch.baddbmm(self.b, torch.cat([x[:, :, t], c / (c.sum(-1, keepdim=True) + 1e-5)], -1), self.W)
            leave = torch.sigmoid(g[..., :k])
            enter = shares(g[..., k:k * (1 + self.streams)].unflatten(-1, (self.streams, k)))
            move = shares(g[..., k * (1 + self.streams):].unflatten(-1, (k, k)))
            new = (c[..., None, :] @ move)[..., 0, :] + (water[:, :, t, None] @ enter)[..., 0, :]
            gone = leave * new
            c = new - gone
            out.append(gone)
        return torch.stack(out, 2), c

    def forward(self, x, rain, river, everything=False):
        """x: m x b x days x inputs, rain: m x b x days in mm a day, river: m x b, which river. -> flow, m x b x days"""
        water = rain[..., None]
        if self.size is not None:
            water = torch.cat([water, F.softplus(self.size).gather(1, river)[..., None, None].expand_as(water)], -1)
        c, out, step = x.new_zeros(*x.shape[:2], self.width), [], self.chunk or x.shape[2]
        for a in range(0, x.shape[2], step):
            part = (x[:, :, a:a + step], water[:, :, a:a + step], c)
            gone, c = checkpoint(self.days, *part, use_reentrant=False) if self.chunk and torch.is_grad_enabled() else self.days(*part)
            out.append(gone)
        gone = torch.cat(out, 2)
        return (gone, c, water) if everything else gone[..., 1:].sum(-1)


class Adam:
    """Adam with one step size per network and the length of every network's gradient limited to one"""
    def __init__(self, params, rate):
        self.p, self.rate, self.k = list(params), rate, 0
        self.a, self.v = [torch.zeros_like(p) for p in self.p], [torch.zeros_like(p) for p in self.p]

    @torch.no_grad()
    def step(self, share):
        self.k += 1
        m = len(self.rate)
        size = sum((p.grad.reshape(m, -1) ** 2).sum(1) for p in self.p).sqrt()
        cut = (1 / size.clamp(min=1e-12)).clamp(max=1.)
        for p, a, v in zip(self.p, self.a, self.v):
            shape = (m,) + (1,) * (p.dim() - 1)
            g = p.grad * cut.view(shape)
            a.mul_(.9).add_(g, alpha=.1)
            v.mul_(.999).addcmul_(g, g, value=.001)
            p -= share * self.rate.view(shape) * (a / (1 - .9 ** self.k)) / ((v / (1 - .999 ** self.k)).sqrt() + 1e-8)
            p.grad = None

    def state(self):
        return dict(k=self.k, a=self.a, v=self.v)

    def restore(self, s):
        self.k = s['k']
        for mine, old in ((self.a, s['a']), (self.v, s['v'])):
            for x, y in zip(mine, old):
                x.copy_(y)


def cosine(k, steps):
    return .01 + .99 * .5 * (1 + math.cos(math.pi * k / steps))
