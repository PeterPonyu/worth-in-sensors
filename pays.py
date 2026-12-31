"""How many sensors is a conservation law worth, and up to how many should it be built in? A few archived maps of the field are enough.

python pays.py maps.npz                 table by number of stations, and the number up to which the law pays
python pays.py --example                three days of the wind of 2022 at 500 hPa, northern belt

maps.npz holds `lat` and `lon` (degrees, one value for each place) and `wind` (maps x places x 2, east and north, any unit). The law: air neither spreads nor gathers.
For another law call pays() with your own covariances: two lists of matrices over the values of a map, one matrix for each setting; the values of a place stand next to each other.

How it works: stations are drawn on the maps, a model with the law and a model without it predict 100 other places, and each takes the setting that the stations support best.
No network is trained. For neural networks on three other years the number was within a factor of two in 84 to 88 % of 51 cases with three days of maps.
"""
import sys
from pathlib import Path

import numpy as np

import laws
import turning

SIZES, DRAWS, WANTED = (8, 12, 18, 27, 40, 60, 90, 135), 3, 100
LENGTHS = (.25, .35, .5, .7, 1., 1.4, 2., 2.8)


def scaled(maps):
    """maps x places x values -> values x maps, every map centred and with unit strength"""
    w = np.asarray(maps, float)
    w = w - w.mean(1, keepdims=True)
    return (w / np.sqrt((w ** 2).mean((1, 2), keepdims=True))).reshape(len(w), -1).T


def error(family, Y, tr, te, per):
    """Squared error at the values te, relative to their strength, mean over maps. The setting with the largest evidence is chosen for every map."""
    m = np.stack([Y[tr[k::per]].mean(0) for k in range(per)])                                       # the mean of the stations is known
    A, T, best = Y[tr] - np.tile(m, (len(tr) // per, 1)), Y[te] - np.tile(m, (len(te) // per, 1)), None
    for K in family:
        lam, U = np.linalg.eigh(K[np.ix_(tr, tr)])
        lam, Z, G = np.maximum(lam, 0), U.T @ A, K[np.ix_(te, tr)] @ U
        for r in turning.NOISE * lam.mean():
            q = lam + r
            evidence = -len(tr) / 2 * np.log((Z ** 2 / q[:, None]).mean(0)) - np.log(q).sum() / 2
            e = ((G @ (Z / q[:, None]) - T) ** 2).sum(0) / (T ** 2).sum(0)
            best = (evidence, e) if best is None else (np.maximum(best[0], evidence), np.where(evidence > best[0], e, best[1]))
    return best[1].mean()


def worth(n, law, free):
    """Stations that the model without the law needs for the same error, divided by the stations used. Infinite: more than were tried; 0: fewer than were tried."""
    free = np.minimum.accumulate(free)                                                              # more stations never make it worse
    same = np.exp(np.interp(np.log(law), np.log(free)[::-1], np.log(n)[::-1]))
    return np.where(law < free.min(), np.inf, np.where(law > free.max(), 0, same)) / n


def pays(maps, law, leak, sizes=SIZES, draws=DRAWS, wanted=WANTED):
    """maps: maps x places x values. law, leak: covariances of what obeys the law and of what it leaves out. -> dict with the number up to which the law pays, errors and worth by size"""
    per, places, Y = np.shape(maps)[2], np.shape(maps)[1], scaled(maps)
    sizes = np.array([n for n in sizes if n <= places - 20])
    rows = lambda idx: (per * idx[:, None] + np.arange(per)).ravel()                                # noqa: E731
    families, e = (law, [a + b for a, b in zip(law, leak)]), []
    for n in sizes:
        orders = [np.random.default_rng([n, r]).permutation(places) for r in range(draws)]
        e.append(np.mean([[error(f, Y, rows(q[:n]), rows(q[n:n + wanted]), per) for f in families] for q in orders], 0))
    law_, free = np.array(e).T
    return dict(up_to=float(turning.crossing(sizes, law_, free)), sizes=sizes, law=law_, free=free, worth=worth(sizes, law_, free))


def wind(lat, lon, maps, **more):
    """The law for air: closed currents obey it, rising and sinking air is what it leaves out."""
    S = laws.sphere(np.asarray(lat, float), np.asarray(lon, float))
    return pays(maps, [laws.wind(S, S, v) for v in LENGTHS], [laws.wind(S, S, v, part='leak') for v in LENGTHS], **more)


def tell(z):
    first, last = z['sizes'][0], z['sizes'][-1]
    print('stations   error with the law   without   worth of the law')
    for n, a, b, w in zip(z['sizes'], z['law'], z['free'], z['worth']):
        print(f'{n:8d}   {a:18.3f}   {b:7.3f}   ' + (f'more than {last / n:.1f}' if np.isinf(w) else f'less than {first / n:.1f}' if w == 0 else f'{w:.2f} times the stations'))
    v = z['up_to']
    print(f'Build the law in at every size tried (up to {last} stations).' if np.isinf(v) else f'The model without the law leads from {first} stations on. Leave the law out, or open it.' if v < first
          else f'Build the law in up to about {v:.0f} stations. Beyond that open it, or leave it out.')


def example(level=500, band='north', few=3):
    import windtest
    days = windtest.days(windtest.FIT)
    days, k = [days[i] for i in np.unique(np.linspace(0, len(days) - 1, few).round().astype(int))], windtest.winds.LEVELS.tolist().index(level)
    i = np.flatnonzero((windtest.winds.LAT >= windtest.BANDS[band][0]) & (windtest.winds.LAT <= windtest.BANDS[band][1]))
    j = np.flatnonzero(windtest.winds.LON < 60)
    lat, lon = (a.ravel() for a in np.meshgrid(windtest.winds.LAT[i], windtest.winds.LON[j], indexing='ij'))
    return lat, lon, np.array([windtest.patch(d, k, band, s)[1] for d in days for s in windtest.SECTORS])


if __name__ == '__main__':
    if sys.argv[1:] == ['--example']:
        lat, lon, maps = example()
    elif len(sys.argv) == 2 and Path(sys.argv[1]).exists():
        with np.load(sys.argv[1], allow_pickle=False) as f:
            lat, lon, maps = f['lat'], f['lon'], f['wind']
    else:
        raise SystemExit(__doc__)
    tell(wind(lat, lon, maps))
