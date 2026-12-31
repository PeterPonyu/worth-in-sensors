"""Transformers that have read an archive of wind maps: does a built-in law still pay?

One network for all 51 cases. Attention among the stations, then from the wanted place to the stations; attention also sees where two places lie relative to each other.
free     gives the two wind components
exact    gives a stream function, whose derivatives are the wind: nothing spreads or gathers
open     stream function plus a potential of the size fitted on 2022

python fieldformer.py train KIND "ARCHIVE" START [shape]      KIND free|exact|open, ARCHIVE '12 days'|'122 days'|'3 years'|'18 years', START 0|1, shape base|large
python fieldformer.py test  KIND "ARCHIVE" START [shape]      on 2024 and 2025 -> results/winds/formers/*.json
python fieldformer.py bar                                     optimal interpolation on the same fields and stations -> results/winds/formers/interpolation.json
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.func import jvp
from torch.nn import functional as F

import archive_maps as am
import nets
import windtest

SHAPES = {'base': dict(width=192, heads=6, deep=4, cross=2, steps=60000, rate=3e-4), 'large': dict(width=512, heads=8, deep=8, cross=3, steps=100000, rate=1.5e-4)}
KINDS, BATCH, PLACES, FEW, MANY = ('free', 'exact', 'open'), 64, 100, 8, 135
LOOK, LOOKS, PER_CASE = 5000, (8, 27, 90), 40                                                        # steps between two looks at 2017, sizes looked at, fields per case in the test
STORE, OUT = am.HOME / 'store', windtest.OUT / 'formers'
GPU = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BANDS = list(windtest.BANDS)


class Norm(nn.Module):
    """Layer normalisation, written out: PyTorch 2.12 gives wrong gradients when its own is differentiated forward and then backward (tests/test_formers.py)"""
    def __init__(self, width):
        super().__init__()
        self.size, self.shift = nn.Parameter(torch.ones(width)), nn.Parameter(torch.zeros(width))

    def forward(self, v):
        v = v - v.mean(-1, keepdim=True)
        return v / (v.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt() * self.size + self.shift


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.q, self.k, self.v, self.o = heads, nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, a, b, near):
        """near: batch x heads x places of a x places of b, added to the attention"""
        q, k, v = (f(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f, x in ((self.q, a), (self.k, b), (self.v, b)))
        s = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + near, -1)                 # written out, because the library's version has no forward derivative
        return self.o((s @ v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.a, self.b, self.c = Norm(width), Norm(width), Norm(width)
        self.look, self.think = Attention(width, heads), nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, v, h, near):
        v = v + self.look(self.a(v), self.b(v if h is None else h), near)
        return v + self.think(self.c(v))


class Fields(nn.Module):
    def __init__(self, kind, width, heads, deep, cross, waves=32, **_):
        super().__init__()
        self.kind, self.heads, self.deep, self.cross = kind, heads, deep, cross
        self.register_buffer('waves', torch.randn(2, waves) * torch.logspace(-.5, .7, waves))          # wavelengths from about 20,000 km down to 1,200 km, a few grid steps
        self.station, self.place, self.case = nn.Linear(2 * waves + 2, width), nn.Linear(2 * waves, width), nn.Embedding(len(am.CELLS), width)
        self.near = nn.ModuleList([nn.Sequential(nn.Linear(2 * waves, 64), nn.GELU(), nn.Linear(64, heads * n)) for n in (deep, cross)])
        self.enc, self.dec = (nn.ModuleList([Block(width, heads) for _ in range(n)]) for n in (deep, cross))
        self.last, self.out = Norm(width), nn.Linear(width, 1 if kind == 'exact' else 2)
        with torch.no_grad():
            self.out.weight.mul_(.1)
            self.out.bias.zero_()

    def wave(self, x):
        a = x @ self.waves
        return torch.cat([a.sin(), a.cos()], -1)

    def distance(self, k, a, b):
        return self.near[k](self.wave(a[:, :, None] - b[:, None])).permute(0, 3, 1, 2).chunk((self.deep, self.cross)[k], 1)

    def read(self, x, w, case):
        h = self.station(torch.cat([self.wave(x), w], -1)) + self.case(case)[:, None]
        for block, near in zip(self.enc, self.distance(0, x, x)):
            h = block(h, None, near)
        return h

    def at(self, h, x, case, q):
        v = self.place(self.wave(q)) + self.case(case)[:, None]
        for block, near in zip(self.dec, self.distance(1, q, x)):
            v = block(v, h, near)
        return self.out(self.last(v))

    def forward(self, x, w, case, q, leak):
        """x, w: stations and their wind; q: wanted places. -> wind there times the cosine of the latitude, which obeys the flat law"""
        h = self.read(x, w, case)
        if self.kind == 'free':
            return self.at(h, x, case, q)
        dx, dy = (jvp(lambda p: self.at(h, x, case, p), (q,), (torch.zeros_like(q).index_fill_(-1, torch.tensor([k], device=q.device), 1.),))[1] for k in range(2))
        p = torch.stack([-dy[..., 0], dx[..., 0]], -1)
        return p if self.kind == 'exact' else p + leak[:, None, None] * torch.stack([dx[..., 1], dy[..., 1]], -1)


class Maps:
    """An archive on the card. A field: one day, one case, one stretch of 60 degrees that may begin anywhere"""
    def __init__(self, years, step=1):
        self.w = torch.cat([torch.tensor(np.array(am.year(y)[::step])) for y in years]).to(GPU)       # days x 2 x 17 x 73 x 144, half precision
        self.lat = torch.tensor(np.stack([am.rows(b) for b in BANDS]), device=GPU)
        flat = [nets.flat(am.places_of(b)) for b in BANDS]
        self.x = torch.tensor(np.stack([x - x.mean(0) for x, _ in flat]), dtype=torch.float32, device=GPU)
        self.c = torch.tensor(np.stack([c for _, c in flat]), dtype=torch.float32, device=GPU)
        s = am.shares()
        self.leak = torch.tensor([math.sqrt(v / (1 - v)) for v in (s[(int(am.winds.LEVELS[k]), b)] for k, b in am.CELLS)], dtype=torch.float32, device=GPU)

    def fields(self, day, case, lon):
        """-> places, cosines, wind (fields x 408 x 2)"""
        level, band = torch.div(case, 3, rounding_mode='floor'), case % 3
        i, j = self.lat[band], (lon[:, None] + torch.arange(24, device=GPU)) % 144
        w = self.w[day[:, None, None], :, level[:, None, None], i[:, :, None], j[:, None]]
        return self.x[band], self.c[band], w.flatten(1, 2).float()


def split(x, c, w, order, n):
    """n stations and up to 100 other places. The wind is taken relative to the mean of the stations, in units of its spread there, as for the smooth priors."""
    tr, te = order[:, :n], order[:, n:n + PLACES]
    take = lambda a, i: a.gather(1, i if a.dim() == 2 else i[..., None].expand(-1, -1, a.shape[-1]))     # noqa: E731
    a, b = take(w, tr), take(w, te)
    mean = a.mean(1, keepdim=True)
    size = ((a - mean) ** 2).mean((1, 2), keepdim=True).sqrt().clamp(min=1e-3)
    return take(x, tr), (a - mean) / size, take(x, te), take(c, te), (b - mean) / size


def error(net, m, day, case, lon, order, n):
    x, w, q, c, y = split(*m.fields(day, case, lon), order, n)
    return ((net(x, w, case, q, m.leak[case]) / c[..., None] - y) ** 2).sum((1, 2)) / (y ** 2).sum((1, 2))


def chosen(days, per_case, seed):
    """Fields for a look or a test: day, case and sector, and an order of all places; always the same"""
    rng = np.random.default_rng(seed)
    pick = [(k, int(d) // 6, 24 * (int(d) % 6)) for k in range(len(am.CELLS)) for d in rng.choice(days * 6, per_case, False)]
    order = np.stack([rng.permutation(408) for _ in pick])
    return tuple(torch.tensor(a, device=GPU) for a in ([p[1] for p in pick], [p[0] for p in pick], [p[2] for p in pick], order))


@torch.no_grad()
def look(net, m, f, sizes, chunk=128):
    net.eval()
    e = {n: torch.cat([error(net, m, *(a[k:k + chunk] for a in f), n) for k in range(0, len(f[0]), chunk)]).cpu().numpy() for n in sizes}
    net.train()
    return e


def name(kind, archive, start, shape):
    return '%s-%s-%s-%d' % (shape, kind, archive.replace(' ', '-'), start)


def train(kind, archive, start, shape='base'):
    s, tag, t0 = SHAPES[shape], name(kind, archive, start, shape), time.time()
    done, state = STORE / (tag + '.pt'), STORE / ('state-%s.pt' % tag)
    if done.exists():
        return print(done.name, 'is there')
    m, v = Maps(*am.ARCHIVE[archive]), Maps((am.CHOICE,))
    f = chosen(len(v.w), 4, 2017)
    torch.manual_seed(start)
    net = Fields(kind, **s).to(GPU)
    flat = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if p.dim() > 1], weight_decay=.01), dict(params=flat, weight_decay=0.)], s['rate'], fused=GPU.type == 'cuda')
    gen, k0, best, seen = torch.Generator(GPU).manual_seed(1000 + start), 0, (np.inf, None), []
    if state.exists():
        z = torch.load(state, map_location=GPU, weights_only=False)
        net.load_state_dict(z['net']), opt.load_state_dict(z['opt']), gen.set_state(z['gen'].cpu())
        k0, best, seen = z['k'], z['best'], z['seen']
    for k in range(k0, s['steps']):
        for g in opt.param_groups:
            g['lr'] = s['rate'] * min(1, (k + 1) / 1000) * (.01 + .99 * .5 * (1 + math.cos(math.pi * k / s['steps'])))
        draw = lambda top: torch.randint(top, (BATCH,), device=GPU, generator=gen)                    # noqa: E731
        n = int(round(math.exp(math.log(FEW) + float(torch.rand((), device=GPU, generator=gen)) * math.log(MANY / FEW))))
        loss = error(net, m, draw(len(m.w)), draw(len(am.CELLS)), draw(144), torch.rand(BATCH, 408, device=GPU, generator=gen).argsort(1), n).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if (k + 1) % LOOK == 0 or k + 1 == s['steps']:
            e = float(np.mean([np.log(a).mean() for a in look(net, v, f, LOOKS).values()]))
            seen.append((k + 1, e))
            if e < best[0]:
                best = (e, {a: b.detach().clone() for a, b in net.state_dict().items()})
            print('%s, step %d of %d, %.0f s, error on 2017 %.3f (best %.3f)' % (tag, k + 1, s['steps'], time.time() - t0, math.exp(e), math.exp(best[0])), flush=True)
            if k + 1 < s['steps']:
                write(state, dict(k=k + 1, net=net.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), best=best, seen=seen))
    write(done, dict(net=best[1], seen=seen))
    if state.exists():
        state.unlink()


def write(path, z):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('tmp-%d-%s' % (os.getpid(), path.name))
    torch.save(z, tmp)
    tmp.rename(path)


def test_fields():
    m = Maps(am.TEST)
    return m, chosen(len(m.w), PER_CASE, 2024)


def record(path, e, f, **more):
    level, band = [int(am.winds.LEVELS[k]) for k, _ in am.CELLS], [b for _, b in am.CELLS]
    case = f[1].cpu().numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('tmp-%d-%s' % (os.getpid(), path.name))
    tmp.write_text(json.dumps(dict(more, cases=[[level[c], band[c]] for c in range(len(level))], case=case.tolist(), day=f[0].tolist(), lon=f[2].tolist(), error={int(n): np.round(v, 6).tolist() for n, v in e.items()})))
    tmp.rename(path)


def test(kind, archive, start, shape='base'):
    p = OUT / (name(kind, archive, start, shape) + '.json')
    if p.exists():
        return print(p.name, 'is there')
    m, f = test_fields()
    net = Fields(kind, **SHAPES[shape]).to(GPU)
    net.load_state_dict(torch.load(STORE / (name(kind, archive, start, shape) + '.pt'), map_location=GPU, weights_only=False)['net'])
    e = look(net, m, f, am.SIZES)
    record(p, e, f, kind=kind, archive=archive, start=start, shape=shape)
    print(p.name, {n: round(float(np.exp(np.log(v).mean())), 4) for n, v in e.items()}, flush=True)


def interpolated(job):
    """Optimal interpolation with the covariance of 18 years, for the fields of one case"""
    c, w, order = job
    level, band = am.CELLS[c]
    free = am.families(am.patches(am.ARCHIVE['18 years'][0], level, band), level, band)[1]
    Y = w.reshape(len(w), -1).astype(float).T
    return [[float(am.errors(free, Y[:, [i]], windtest.pairs(q[:n]), windtest.pairs(q[n:n + PLACES]))[0]) for i, q in enumerate(order)] for n in am.SIZES]


def bar():
    p = OUT / 'interpolation.json'
    if p.exists():
        return print(p.name, 'is there')
    m, f = test_fields()
    w, order, case = m.fields(*f[:3])[2].cpu().numpy(), f[3].cpu().numpy(), f[1].cpu().numpy()
    jobs = [(c, w[case == c], order[case == c]) for c in range(len(am.CELLS))]
    with ProcessPoolExecutor(am.CORES) as pool:
        R = np.array(list(pool.map(interpolated, jobs)))                                              # cases x sizes x fields
    record(p, {n: R[:, k].ravel() for k, n in enumerate(am.SIZES)}, f, kind='interpolation', archive='18 years')


if __name__ == '__main__':
    do, more = sys.argv[1], sys.argv[2:]
    if do == 'bar':
        bar()
    else:
        {'train': train, 'test': test}[do](more[0], more[1], int(more[2]), *more[3:4])
