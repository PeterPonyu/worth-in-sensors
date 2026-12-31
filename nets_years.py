"""Networks on the wind of further years, one number of stations at a time, so that each can run on its own card.

The small networks are those of `nets.py` to the last digit (tests/test_nets2.py). The large ones have three hidden layers of 256 units on 128 waves and
3,000 steps. Beside the error of the final network its error on the fifth of the stations that was held out is saved, so that the usual way
to choose between two models can be compared with the forecast.

python nets_years.py small 60 [years=2018,2019] [fields=20]      -> results/winds/nets-2/small-060.json; what is finished is skipped
python nets_years.py large 60                                    all sizes: python nets_years.py large
"""
import json
import os
import sys
import time

import numpy as np
import torch

import nets
import places
import windtest

SHAPES = {'small': dict(hidden=2, width=96, waves=48, steps=1000, fields=20, sizes=(8, 12, 18, 27, 40, 60, 90, 135)),
          'large': dict(hidden=3, width=256, waves=128, steps=3000, fields=5, sizes=(12, 27, 60, 135))}
KINDS, YEARS, OPEN = ('exact', 'free', 'open'), (2018, 2019), (2020, 2021, 2022, 2023)
CELLS = [(k, b) for k in range(17) for b in windtest.BANDS]
OUT = windtest.OUT / 'nets-2'
places.winds()
nets.GPU = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------- `nets.py` for any depth and width

def start(s, m, outputs, gen):
    """Weights of m networks: fixed random waves, hidden layers, linear output."""
    def layer(a, b):
        return torch.randn(m, a, b, device=nets.GPU, generator=gen) / a ** .5
    w = [layer(2 * s['waves'], s['width'])] + [layer(s['width'], s['width']) for _ in range(s['hidden'] - 1)] + [.1 * layer(s['width'], outputs)]
    return w + [torch.zeros(m, 1, s['width'], device=nets.GPU) for _ in range(s['hidden'])]


def value(w, B, x):
    """Output and its derivatives by both coordinates, computed forward"""
    a, H = x @ B, len(w) // 2
    h, d = torch.cat([a.sin(), a.cos()], -1), torch.stack([torch.cat([a.cos() * B[:, None, k], -a.sin() * B[:, None, k]], -1) for k in range(2)])
    for W, b in zip(w[:H], w[H + 1:]):
        a = h @ W + b
        h, d = torch.tanh(a), (d @ W) * (1 - torch.tanh(a) ** 2)
    return h @ w[H], d @ w[H]


def wind(kind, w, B, x, leak=None):
    """Wind of m networks at the points. exact: stream function; open: with a small velocity potential; free: the two components"""
    f, d = value(w, B, x)
    if kind == 'exact':
        return torch.stack([-d[1, ..., 0], d[0, ..., 0]], -1)
    if kind == 'open':
        s = leak[:, None]
        return torch.stack([-d[1, ..., 0] + s * d[0, ..., 1], d[0, ..., 0] + s * d[1, ..., 1]], -1)
    return f


def train(s, kind, X, Y, weight, scale, decay, leak, seed):
    """X: m x n x 2 places, Y: m x n x 2 wind, weight: m x n (0 = station not used); scale, decay, leak: m. -> networks"""
    gen = torch.Generator(nets.GPU).manual_seed(seed)
    m, H = len(X), s['hidden']
    B = torch.randn(m, 2, s['waves'], device=nets.GPU, generator=gen) * scale[:, None, None]
    w = [p.requires_grad_() for p in start(s, m, 1 if kind == 'exact' else 2, gen)]
    opt = torch.optim.Adam(w, lr=nets.RATE, fused=nets.GPU.type == 'cuda')
    total = weight.sum(1)
    for k in range(s['steps']):
        for g in opt.param_groups:
            g['lr'] = nets.RATE * .5 * (1 + np.cos(np.pi * k / s['steps']))
        loss = (((wind(kind, w, B, X, leak) - Y) ** 2).sum(-1) * weight).sum(1) / total + decay * sum((v ** 2).sum((1, 2)) for v in w[:H + 1])
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    return [p.detach() for p in w], B


def errors(s, F, n, kinds=KINDS):
    """-> one row per field and kind: error of the final network at 100 other places, and of the best setting on the held-out fifth of the stations"""
    G, sets, rows = nets.GPU, [], []
    chunk = 2048 if n <= 40 else 1024
    if s['width'] > 96:
        chunk //= 2
    leak = torch.tensor([f['leak'] for f in F], dtype=torch.float32, device=G)
    for f in F:
        tr, te = f['order'][:n], f['order'][n:n + 100]
        mean = f['w'][tr].mean(0)
        size = np.sqrt(((f['w'][tr] - mean) ** 2).mean())
        sets.append((f['x'][tr], f['c'][tr], (f['w'][tr] - mean) / size, f['x'][te], f['c'][te], (f['w'][te] - mean) / size))
    X, C, Y, Xt, Ct, Yt = (torch.tensor(np.array(a), dtype=torch.float32, device=G) for a in zip(*sets))
    Yc, hold = Y * C[..., None], (torch.arange(n, device=G) % 5 == 0).float()                        # the wind times the cosine obeys the flat law
    grid = torch.tensor([(a, b) for a in nets.SCALES for b in nets.DECAYS], device=G)
    for kind in kinds:
        err = torch.zeros(len(grid), len(F), device=G)
        jobs = torch.cartesian_prod(torch.arange(len(grid)), torch.arange(len(F))).to(G)
        for a in range(0, len(jobs), chunk):
            g, i = jobs[a:a + chunk].T
            w, B = train(s, kind, X[i], Yc[i], (1 - hold).expand(len(i), n), grid[g, 0], grid[g, 1], leak[i], a)
            err[g, i] = (((wind(kind, w, B, X[i], leak[i]) / C[i][..., None] - Y[i]) ** 2).sum(-1) * hold).sum(1)
        best, final = err.argmin(0), torch.zeros(len(F), device=G)
        for a in range(0, len(F), chunk):
            i = torch.arange(a, min(a + chunk, len(F)), device=G)
            w, B = train(s, kind, X[i], Yc[i], torch.ones(len(i), n, device=G), grid[best[i], 0], grid[best[i], 1], leak[i], 7 + a)
            final[i] = ((wind(kind, w, B, Xt[i], leak[i]) / Ct[i][..., None] - Yt[i]) ** 2).sum((1, 2)) / (Yt[i] ** 2).sum((1, 2))
        held = (err.amin(0) / hold.sum()).tolist()
        rows += [dict(level=f['level'], band=f['band'], year=f['day'][0], record=f['day'][1], sector=f['sector'], n=n, net=kind, error=float(e), held=float(h), scale=round(float(b[0]), 6), decay=round(float(b[1]), 6))
                 for f, e, h, b in zip(F, final.tolist(), held, grid[best].tolist())]
    return rows


def run(shape, sizes=None, years=YEARS, fields=None, out=OUT, cells=CELLS):
    s = SHAPES[shape]
    F = nets.fields(years, cells, fields or s['fields'])
    out.mkdir(parents=True, exist_ok=True)
    for n in sizes or s['sizes']:
        p, t0 = out / ('%s-%03d.json' % (shape, n)), time.time()
        if p.exists():
            print(p.name, 'is there', flush=True)
            continue
        text = json.dumps(dict(shape=shape, n=n, years=list(years), rows=errors(s, F, n)))
        tmp = p.with_name(p.name + '.%d.tmp' % os.getpid())
        tmp.write_text(text)
        tmp.rename(p)
        print(p.name, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    more = dict(v.split('=') for v in sys.argv[2:] if '=' in v)
    run(sys.argv[1], [int(v) for v in sys.argv[2:] if v.isdigit()] or None, tuple(int(v) for v in more['years'].split(',')) if 'years' in more else YEARS, int(more['fields']) if 'fields' in more else None)
