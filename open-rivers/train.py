"""Training the three river models.

python train.py tune KIND           the step size, for this kind of model alone, chosen on 1981 to 1989                 -> results/tune-KIND.json
python train.py run KIND YEARS      five networks on 1, 3 or 9 years; length of training chosen on 1981 to 1989; then the test decade
                                    -> results/KIND-YEARS.npz (errors per river), store/KIND-YEARS.npz (the simulated flow)

KIND: free, exact, open. What is finished is skipped, what was interrupted goes on.
"""
import json
import os
import sys
import time

import numpy as np
import torch

import cells
import rivers

KINDS = ('free', 'exact', 'open')
BATCH, WARM, SCORED = 64, 365, 365                                                                  # stretches of two years; the first one only fills the stores
RATES, STEPS, TRIAL = (3e-4, 1e-3, 3e-3, 1e-2), (1500, 5000, 15000), 5000
OUT = rivers.HERE / 'results'
GPU = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def saved(path, write):
    """Written completely or not at all"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('tmp-%d-%s' % (os.getpid(), path.name))
    write(tmp)
    tmp.rename(path)


class Data:
    """Everything on the card. Weather is scaled by its own mean and spread in 2000 to 2008, for all lengths of training alike."""
    def __init__(self, d):
        t = rivers.training(9, 0)
        w, s, q = d['weather'], d['static'], d['flow']
        mean, std = w[:, t].mean((0, 1)), w[:, t].std((0, 1))
        self.raw, self.rivers = d, len(w)
        self.x = torch.tensor((w - mean) / std.clip(1e-6), device=GPU)
        self.fixed = torch.tensor((s - s.mean(0)) / s.std(0).clip(1e-6), dtype=torch.float32, device=GPU)
        self.rain, self.ok = torch.tensor(w[..., 0], device=GPU), torch.tensor(np.isfinite(q), device=GPU)
        self.flow = torch.tensor(np.nan_to_num(q), device=GPU)
        self.inputs = w.shape[2] + s.shape[1]

    def piece(self, river, end, long):
        """river, end: m x b; the stretch of `long` days that ends there. -> inputs, rain, flow, which flows were measured"""
        t = end[..., None] - long + 1 + torch.arange(long, device=GPU)
        r = river[..., None].expand_as(t)
        return torch.cat([self.x[r, t], self.fixed[river][:, :, None].expand(*t.shape, self.fixed.shape[1])], -1), self.rain[r, t], self.flow[r, t], self.ok[r, t]


def score(sim, d, days):
    """-> mean squared error and Nash-Sutcliffe efficiency, networks x rivers. NaN with less than a year of measured days"""
    q = d['flow'][:, days].astype(float)
    ok = np.isfinite(q)
    n, q = ok.sum(1), np.where(ok, q, 0)
    spread = (ok * (q - (q.sum(1) / n.clip(1))[:, None]) ** 2).sum(1)
    sse = (ok * (np.asarray(sim, float) - q) ** 2).sum(-1)
    good = (n >= 365) & (spread > 0)
    return np.where(good, sse / n.clip(1), np.nan), np.where(good, 1 - sse / spread.clip(1e-12), np.nan)


@torch.no_grad()
def simulate(net, D, days):
    """Flow on these days for every river, after a year of filling the stores. A river cannot run backwards."""
    net.eval()
    long, out = len(days) + WARM, []
    for part in torch.arange(D.rivers, device=GPU).split(128 if isinstance(net, cells.Free) else D.rivers):
        r = part.expand(net.m, len(part))
        x, rain, _, _ = D.piece(r, torch.full_like(r, int(days[-1])), long)
        out.append(net(x, rain, r)[..., WARM:].clamp(min=0).cpu())
    return torch.cat(out, 1).numpy()


def network(kind, D, years, starts):
    """The networks before training. Each knows only the flow of its own years."""
    q = [D.raw['flow'][:, rivers.training(years, s)] for s in starts]
    if kind == 'free':
        torch.manual_seed(starts[0])
        return cells.Free(D.inputs, float(np.nanmean(q[0])), float(np.nanstd(q[0]))).to(GPU)
    inflow = None
    if kind == 'open':
        b = np.stack([rivers.balance(D.raw, rivers.training(years, s))[0] for s in starts])
        rain = np.stack([D.raw['weather'][:, rivers.training(years, s), 0].mean(1) for s in starts])
        inflow = torch.tensor(np.maximum(np.nan_to_num(b), 0) * rain, dtype=torch.float32)            # the water that rain and climate do not explain
    small = GPU.type == 'cuda' and torch.cuda.get_device_properties(0).total_memory < 60e9
    return cells.Stores(len(starts), D.inputs, inflow=inflow, seeds=list(starts), chunk=73 if small else 0).to(GPU)


def fit(kind, D, years, starts, rates, steps, state, say=250):
    """Networks trained side by side, one per start, each on its own years, draws and step size. The draws of a start are the same for all kinds."""
    net, m = network(kind, D, years, starts), len(starts)
    blocks = [rivers.training(years, s) for s in starts]
    draw = [np.random.default_rng([20261223, years, s]) for s in starts]
    river = torch.tensor(np.stack([g.integers(D.rivers, size=(steps, BATCH)) for g in draw], 1))
    end = torch.tensor(np.stack([g.integers(b[0] + SCORED - 1, b[-1] + 1, size=(steps, BATCH)) for g, b in zip(draw, blocks)], 1))
    spread = torch.tensor(np.nan_to_num(np.stack([np.nanstd(D.raw['flow'][:, b], axis=1) for b in blocks]), nan=1.), dtype=torch.float32, device=GPU)
    opt, k0, t0 = cells.Adam(net.parameters(), torch.tensor(rates, dtype=torch.float32, device=GPU)), 0, time.time()
    if state.exists():
        z = torch.load(state, map_location=GPU, weights_only=False)
        net.load_state_dict(z['net']), opt.restore(z['opt'])
        torch.set_rng_state(z['rng'].cpu())
        if GPU.type == 'cuda':
            torch.cuda.set_rng_state(z['card'].cpu())
        k0 = z['k']
    net.train()
    for k in range(k0, steps):
        r, e = river[k].to(GPU), end[k].to(GPU)
        x, rain, q, ok = D.piece(r, e, WARM + SCORED)
        miss = ((net(x, rain, r) - q)[..., WARM:] * ok[..., WARM:]) / (spread.gather(1, r) + .1)[..., None]
        loss = (miss ** 2).sum((1, 2)) / ok[..., WARM:].sum((1, 2)).clamp(min=1)
        loss.sum().backward()
        opt.step(cells.cosine(k, steps))
        if (k + 1) % say == 0:
            print('%s, %d years, step %d of %d, %.0f s, loss' % (kind, years, k + 1, steps, time.time() - t0), np.round(loss.tolist(), 3), flush=True)
        if (k + 1) % 1000 == 0 and k + 1 < steps:
            z = dict(k=k + 1, net=net.state_dict(), opt=opt.state(), rng=torch.get_rng_state(), card=torch.cuda.get_rng_state() if GPU.type == 'cuda' else None)
            saved(state, lambda p: torch.save(z, p))                                                  # noqa: B023
    if state.exists():
        state.unlink()
    return net


def bundles(kind, starts, rates):
    """The library's LSTM trains one network at a time; the stores train all at once"""
    return [([s], [r]) for s, r in zip(starts, rates)] if kind == 'free' else [(list(starts), list(rates))]


def tune(kind, D):
    p = OUT / ('tune-%s.json' % kind)
    if not p.exists():
        days, found = rivers.within(*rivers.CHOICE), []
        for i, (starts, rates) in enumerate(bundles(kind, [0] * len(RATES), RATES)):
            net = fit(kind, D, 9, starts, rates, TRIAL, rivers.STORE / ('state-tune-%s-%d.pt' % (kind, i)))
            found += np.nanmedian(score(simulate(net, D, days), D.raw, days)[1], 1).tolist()
        best = RATES[int(np.nanargmax(np.nan_to_num(found, nan=-np.inf)))]
        saved(p, lambda q: q.write_text(json.dumps(dict(kind=kind, rates=RATES, median_score_1981_to_1989=found, chosen=best))))
        print(p.read_text(), flush=True)
    return json.loads(p.read_text())['chosen']


def run(kind, years, D):
    done = OUT / ('%s-%d.npz' % (kind, years))
    if done.exists():
        return print(done.name, 'is there')
    rate, choice, test, starts = tune(kind, D), rivers.within(*rivers.CHOICE), rivers.within(*rivers.TEST), range(rivers.STARTS)
    sims, scores, size = [], [], []
    for i, (s, rates) in enumerate(bundles(kind, starts, [rate] * rivers.STARTS)):
        val, sim, inflow = [], [], []
        for steps in STEPS:
            name = '%s-%d-%d-%d' % (kind, years, i, steps)
            p = rivers.STORE / (name + '.pt')
            if p.exists():
                net = network(kind, D, years, s)
                net.load_state_dict(torch.load(p, map_location=GPU, weights_only=True))
            else:
                net = fit(kind, D, years, s, rates, steps, rivers.STORE / ('state-%s.pt' % name))
                saved(p, lambda q: torch.save(net.state_dict(), q))                                   # noqa: B023
            val.append(np.nanmedian(score(simulate(net, D, choice), D.raw, choice)[1], 1))
            sim.append(simulate(net, D, test))
            inflow.append(None if getattr(net, 'size', None) is None else torch.nn.functional.softplus(net.size).detach().cpu().numpy())
        best = np.nan_to_num(np.array(val), nan=-np.inf).argmax(0)
        scores += np.array(val).T.tolist()
        sims += [sim[b][j] for j, b in enumerate(best)]
        size += [] if inflow[0] is None else [inflow[b][j] for j, b in enumerate(best)]
        print(kind, years, 'years, starts', list(s), 'steps chosen', [STEPS[b] for b in best], flush=True)
    sims = np.stack(sims)
    mse, nse = score(sims, D.raw, test)
    water, strain = np.array([rivers.balance(D.raw, rivers.training(years, s)) for s in starts]).transpose(1, 0, 2)
    saved(rivers.STORE / done.name, lambda q: np.savez_compressed(q, sim=sims.astype(np.float32), days=rivers.DAYS[test].astype(str), gauges=D.raw['gauges']))
    saved(done, lambda q: np.savez_compressed(q, mse=mse, nse=nse, water=water, strain=strain, gauges=D.raw['gauges'], steps=np.array(STEPS), validation=np.array(scores), rate=rate, inflow=np.array(size)))
    print(done.name, 'median score of the five networks', np.round(np.nanmedian(nse, 1), 3), flush=True)


if __name__ == '__main__':
    rivers.places.ready('rivers')
    D = Data(rivers.load())
    if sys.argv[1] == 'tune':
        tune(sys.argv[2], D)
    else:
        run(sys.argv[2], int(sys.argv[3]), D)
