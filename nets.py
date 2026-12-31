"""The same question for neural networks: hundreds of small networks trained side by side on the graphics card.

exact    the network is a stream function; its derivatives are the wind, so nothing spreads or gathers (the law holds by construction)
free     the network gives the two components directly
soft     the free network with a penalty on spreading, the usual physics-informed training
open     a stream function plus a small velocity potential: the law, opened by the share of rising and sinking air fitted on 2022 (`fitted.json`), nothing tuned

Settings (feature scale, how strongly large weights are punished, and the penalty of `soft`) are chosen by the error on a fifth of the stations; then the network
is trained on all of them.

python nets.py 2022 | 2020 2021 2023  [fields=6] [sizes=12,27,60,135] [name=...] [kinds=exact,free,soft,open]
"""
import json
import sys
import time

import numpy as np
import torch

import windtest

SIZES = (8, 12, 18, 27, 40, 60, 90, 135)
KINDS = ('exact', 'free', 'soft', 'open')
SCALES, DECAYS, PENALTY = (.5, 1.), (0., 1e-3, 1e-2), (.1, 1.)
WIDTH, FEATURES, STEPS, RATE = 96, 48, 1000, 3e-3
GPU = torch.device('cuda')


def start(m, outputs, gen):
    """Weights of m networks: fixed random waves, two hidden layers, linear output."""
    def layer(a, b):
        return torch.randn(m, a, b, device=GPU, generator=gen) / a ** .5
    return [layer(2 * FEATURES, WIDTH), layer(WIDTH, WIDTH), .1 * layer(WIDTH, outputs)] + [torch.zeros(m, 1, WIDTH, device=GPU) for _ in range(2)]


def value(w, B, x):
    """w: weights of m networks; B: m x 2 x FEATURES; x: m x n x 2. -> output and its derivatives by both coordinates, computed forward"""
    a = x @ B
    h, d = torch.cat([a.sin(), a.cos()], -1), torch.stack([torch.cat([a.cos() * B[:, None, k], -a.sin() * B[:, None, k]], -1) for k in range(2)])
    for W, b in zip(w[:2], w[3:]):
        a = h @ W + b
        h, d = torch.tanh(a), (d @ W) * (1 - torch.tanh(a) ** 2)
    return h @ w[2], d @ w[2]


def wind(kind, w, B, x, leak=None):
    """Wind of m networks at the points, and how much it spreads (for `soft` only). leak: m, size of the velocity potential in `open`"""
    f, d = value(w, B, x)
    if kind == 'exact':
        return torch.stack([-d[1, ..., 0], d[0, ..., 0]], -1), None
    if kind == 'open':
        s = leak[:, None]
        return torch.stack([-d[1, ..., 0] + s * d[0, ..., 1], d[0, ..., 0] + s * d[1, ..., 1]], -1), None
    return f, d[0, ..., 0] + d[1, ..., 1]


def train(kind, X, Y, weight, scale, decay, penalty, leak, seed):
    """X: m x n x 2 places, Y: m x n x 2 wind, weight: m x n (0 = station not used); scale, decay, penalty, leak: m. -> networks"""
    gen = torch.Generator(GPU).manual_seed(seed)
    m = len(X)
    B = torch.randn(m, 2, FEATURES, device=GPU, generator=gen) * scale[:, None, None]
    w = [p.requires_grad_() for p in start(m, 1 if kind == 'exact' else 2, gen)]
    opt = torch.optim.Adam(w, lr=RATE, fused=True)
    total = weight.sum(1)
    lo, hi = X.amin((0, 1)), X.amax((0, 1))
    for k in range(STEPS):
        for g in opt.param_groups:
            g['lr'] = RATE * .5 * (1 + np.cos(np.pi * k / STEPS))
        p, _ = wind(kind, w, B, X, leak)
        loss = (((p - Y) ** 2).sum(-1) * weight).sum(1) / total + decay * sum((v ** 2).sum((1, 2)) for v in w[:3])
        if kind == 'soft':
            Z = lo + (hi - lo) * torch.rand(m, 64, 2, device=GPU, generator=gen)
            loss = loss + penalty * (wind(kind, w, B, Z)[1] ** 2).mean(1)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    return [p.detach() for p in w], B


def flat(S):
    """Places in thousand kilometres on a map that keeps small shapes and turns the law into the flat one: Mercator, wind multiplied by the cosine of the latitude."""
    x, _, _ = S
    lat, lon = np.arcsin(x[:, 2] / windtest.laws.EARTH), np.unwrap(np.arctan2(x[:, 1], x[:, 0]))
    return np.stack([lon, np.log(np.tan(np.pi / 4 + lat / 2))], 1) * windtest.laws.EARTH, np.cos(lat)


def fields(years, cells, per_cell, seed=0):
    rng, out = np.random.default_rng(seed), []
    days, share = windtest.days(years), {(z['level'], z['band']): z['share'] for z in json.loads((windtest.OUT / 'fitted.json').read_text())}
    for level, band in cells:
        s = share[(int(windtest.winds.LEVELS[level]), band)]
        for k in rng.choice(len(days) * 6, per_cell, False):
            S, w = windtest.patch(days[k // 6], level, band, 60 * int(k % 6))
            x, c = flat(S)
            out.append(dict(level=int(windtest.winds.LEVELS[level]), band=band, day=days[k // 6], sector=60 * int(k % 6), x=x - x.mean(0), c=c, w=w, order=rng.permutation(len(w)), leak=(s / (1 - s)) ** .5))
    return out


def run(years, cells, per_cell, name, sizes=SIZES, kinds=KINDS):
    F, t0, rows = fields(years, cells, per_cell), time.time(), []
    leak = torch.tensor([f['leak'] for f in F], dtype=torch.float32, device=GPU)
    for n in sizes:
        sets, chunk = [], 2048 if n <= 40 else 1024
        for f in F:
            tr, te = f['order'][:n], f['order'][n:n + 100]
            mean = f['w'][tr].mean(0)
            size = np.sqrt(((f['w'][tr] - mean) ** 2).mean())
            sets.append((f['x'][tr], f['c'][tr], (f['w'][tr] - mean) / size, f['x'][te], f['c'][te], (f['w'][te] - mean) / size))
        X, C, Y, Xt, Ct, Yt = (torch.tensor(np.array(a), dtype=torch.float32, device=GPU) for a in zip(*sets))
        Yc, hold = Y * C[..., None], (torch.arange(n, device=GPU) % 5 == 0).float()      # the wind times the cosine obeys the flat law
        for kind in kinds:
            grid = torch.tensor([(s, d, p) for s in SCALES for d in DECAYS for p in (PENALTY if kind == 'soft' else (0.,))], device=GPU)
            err = torch.zeros(len(grid), len(F), device=GPU)
            jobs = torch.cartesian_prod(torch.arange(len(grid)), torch.arange(len(F))).to(GPU)
            for a in range(0, len(jobs), chunk):
                g, i = jobs[a:a + chunk].T
                w, B = train(kind, X[i], Yc[i], (1 - hold).expand(len(i), n), *grid[g].T, leak[i], a)
                out, _ = wind(kind, w, B, X[i], leak[i])
                err[g, i] = ((((out / C[i][..., None] - Y[i]) ** 2).sum(-1)) * hold).sum(1)
            best, final = err.argmin(0), torch.zeros(len(F), device=GPU)
            for a in range(0, len(F), chunk):
                i = torch.arange(a, min(a + chunk, len(F)), device=GPU)
                w, B = train(kind, X[i], Yc[i], torch.ones(len(i), n, device=GPU), *grid[best[i]].T, leak[i], 7 + a)
                out, _ = wind(kind, w, B, Xt[i], leak[i])
                final[i] = ((out / Ct[i][..., None] - Yt[i]) ** 2).sum((1, 2)) / (Yt[i] ** 2).sum((1, 2))
            rows += [dict(level=f['level'], band=f['band'], year=f['day'][0], record=f['day'][1], sector=f['sector'], n=n, net=kind, error=float(e), **dict(zip(('scale', 'decay', 'penalty'), np.round(b, 6).tolist())))
                     for f, e, b in zip(F, final.tolist(), grid[best].cpu().numpy().astype(float))]
        print(n, round(time.time() - t0), 's', flush=True)
        (windtest.OUT / f'nets-{name}.json').write_text(json.dumps(rows))


if __name__ == '__main__':
    years, more = [int(v) for v in sys.argv[1:] if v.isdigit()], dict(v.split('=') for v in sys.argv[1:] if '=' in v)
    run(years, [(k, b) for k in range(17) for b in windtest.BANDS], int(more.get('fields', 6)), more.get('name', '-'.join(map(str, years))),
        [int(v) for v in more['sizes'].split(',')] if 'sizes' in more else SIZES, more['kinds'].split(',') if 'kinds' in more else KINDS)
