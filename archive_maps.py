"""Whole years of daily wind maps (NCEP-DOE Reanalysis 2, daily means, NOAA PSL, public): 17 heights, 2.5 degrees. And what an archive of them says before any network is trained.

python archive_maps.py fetch       says what would be fetched: 42 files of 170 MB, 7 GB; `fetch go` does it, what is there is skipped
python archive_maps.py read        raw files -> store/YYYY.npy, half precision
python archive_maps.py forecast    errors to expect with the law and without it, for archives of 12 days to 18 years -> results/winds/maps-archive.json

The calculation. A model that has read an archive knows how winds at two places go together. Without the law its best prediction from a few stations is kernel regression with the covariance
of the archive, drawn towards a smooth prior as far as the readings demand. This is also optimal interpolation, the standard of weather services. A model with the law can at best give the
same prediction with its lawless part cut off. What is cut off is no loss as long as it is noise, and it is a loss for good where the wind really spreads or gathers. Both run on the maps of
2017, which follow every archive.
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

import places
import turning
import windtest

winds, laws = windtest.winds, windtest.laws
HOME = places.DATA / 'ncep-reanalysis2-daily'
ADDRESS = 'https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis2.dailyavgs/pressure/{v}wnd.{year}.nc'
ARCHIVE = {'12 days': ((2016,), 31), '122 days': ((2016,), 3), '3 years': ((2014, 2015, 2016), 1), '18 years': (tuple(range(1999, 2017)), 1)}      # years, one day in so many
CHOICE, TEST = 2017, (2024, 2025)                                                                    # 2018 and 2019 belong to the second network test
YEARS = (*ARCHIVE['18 years'][0], CHOICE, *TEST)
SIZES, DRAWS, CORES = (8, 12, 18, 27, 40, 60, 90, 135), 3, 8
PULL, LENGTHS = (.03, .1, .3, 1.), (.5, 1., 2.)                                                      # how far the archive is drawn to the smooth prior, and the lengths of that prior
CELLS = [(k, b) for k in range(17) for b in windtest.BANDS]


def fetch(go):
    names = [n for n in ('%swnd.%d.nc' % (v, y) for y in YEARS for v in 'uv') if not (HOME / n).exists()]
    print('%d files, about %.1f GB, into %s' % (len(names), .17 * len(names), HOME))
    if not go:
        return
    HOME.mkdir(parents=True, exist_ok=True)

    def one(name):
        p, url = HOME / name, ADDRESS.format(v=name[0], year=name[5:9])
        for k in range(200):
            if p.exists():
                return
            part = p.with_suffix('.part')
            have = part.stat().st_size if part.exists() else 0
            try:
                q = urllib.request.Request(url, headers={'User-Agent': 'research-download', 'Range': 'bytes=%d-' % have})
                with urllib.request.urlopen(q, timeout=90) as r, open(part, 'ab' if r.status == 206 else 'wb') as f:
                    whole = int(r.headers['Content-Range'].split('/')[1]) if r.status == 206 else int(r.headers['Content-Length'])
                    for block in iter(lambda: r.read(1 << 20), b''):
                        f.write(block)
                if part.stat().st_size == whole:
                    part.rename(p)
                    print(name, flush=True)
            except OSError as e:
                print(name, 'again:', str(e)[:80], flush=True)
                time.sleep(min(2 * k + 1, 30))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, names))


def raw(path):
    """One file -> days x 17 x 73 x 144 in metres per second. Old and new NetCDF."""
    v = path.name[:4]
    with path.open('rb') as f:
        old = f.read(3) == b'CDF'
    if old:
        from scipy.io import netcdf_file
        with netcdf_file(str(path), mmap=False) as f:
            x = f.variables[v]
            a, axes, note = np.array(x.data), {k: np.array(f.variables[k].data) for k in ('level', 'lat', 'lon')}, dict(x._attributes)
    else:
        import h5py
        with h5py.File(path, 'r') as f:
            x = f[v]
            a, axes, note = x[...], {k: f[k][...] for k in ('level', 'lat', 'lon')}, dict(x.attrs)
    if not (len(a) in (365, 366) and a.shape[1:] == winds.SHAPE and np.allclose(axes['level'], winds.LEVELS) and np.allclose(axes['lat'], winds.LAT) and np.allclose(axes['lon'], winds.LON)):
        raise ValueError('%s: another grid, %s' % (path.name, a.shape))
    hole = np.zeros(a.shape, bool)
    for k in ('missing_value', '_FillValue'):
        if k in note:
            hole |= a == np.ravel(note[k])[0]
    a = a.astype(np.float32) * float(np.ravel(note.get('scale_factor', 1.))[0]) + float(np.ravel(note.get('add_offset', 0.))[0])
    if hole.any() or not np.isfinite(a).all() or np.abs(a).max() > 250:
        raise ValueError('%s: holes or impossible winds' % path.name)
    return a


def read(years):
    (HOME / 'store').mkdir(parents=True, exist_ok=True)
    for y in years:
        p, tmp = HOME / 'store' / ('%d.npy' % y), HOME / 'store' / ('tmp-%d.npy' % y)
        if not p.exists():
            a = np.stack([raw(HOME / ('%swnd.%d.nc' % (v, y))) for v in 'uv'], 1).astype(np.float16)
            np.save(tmp, a)
            tmp.rename(p)
            print(p.name, a.shape, flush=True)


def year(y):
    """days x 2 x 17 x 73 x 144"""
    return np.load(HOME / 'store' / ('%d.npy' % y), mmap_mode='r')


def rows(band):
    return np.flatnonzero((winds.LAT >= windtest.BANDS[band][0]) & (winds.LAT <= windtest.BANDS[band][1]))


def places_of(band):
    lat, lon = (a.ravel() for a in np.meshgrid(winds.LAT[rows(band)], winds.LON[:24], indexing='ij'))
    return laws.sphere(lat, lon)


def patches(years, level, band, step=1):
    """All fields of a case, centred and with unit strength, one per day and sector: values x fields"""
    out, i = [], rows(band)
    for y in years:
        a = year(y)[::step, :, level][:, :, i[0]:i[-1] + 1].astype(np.float64)                        # days x 2 x 17 x 144
        out.append(a.reshape(len(a), 2, len(i), 6, 24).transpose(0, 3, 2, 4, 1).reshape(len(a) * 6, -1, 2))
    w = np.concatenate(out)
    w = w - w.mean(1, keepdims=True)
    return (w / np.sqrt((w ** 2).mean((1, 2), keepdims=True))).reshape(len(w), -1).T


def even(K):
    return K / np.trace(K) * len(K)


def shares():
    """Share of the wind that spreads or gathers, per case, as fitted on 2022"""
    return {(z['level'], z['band']): z['share'] for z in json.loads((windtest.OUT / 'fitted.json').read_text())}


def families(fields, level, band):
    """-> (settings with the law, settings without it). A setting: the covariance among all places, and that of the predicted wind with them"""
    S, s = places_of(band), shares()[(int(winds.LEVELS[level]), band)]
    law, leak = windtest.kernels(S)
    L, B, C = (1 - s) * sum(law) / len(law), s * sum(leak) / len(leak), even(fields @ fields.T / fields.shape[1])
    cut = np.linalg.solve(L + B + 1e-3 * np.eye(len(L)), L).T                                         # map -> its part that neither spreads nor gathers
    smooth = [even((1 - s) * laws.wind(S, S, v) + s * laws.wind(S, S, v, part='leak')) for v in LENGTHS]
    free = [(1 - p) * C + p * a for p in PULL for a in smooth]
    return [(K, cut @ K) for K in free], [(K, K) for K in free]


def errors(family, Y, tr, te):
    """Relative error for every field, each with the setting of the largest evidence. Like `maps.errors`, but what is predicted has a covariance of its own"""
    m = np.stack([Y[tr[::2]].mean(0), Y[tr[1::2]].mean(0)])
    A, T, best = Y[tr] - np.tile(m, (len(tr) // 2, 1)), Y[te] - np.tile(m, (len(te) // 2, 1)), None
    for K, H in family:
        lam, U = np.linalg.eigh(K[np.ix_(tr, tr)])
        lam, Z, G = np.maximum(lam, 0), U.T @ A, H[np.ix_(te, tr)] @ U
        for r in turning.NOISE * lam.mean():
            q = lam + r
            ev = -len(tr) / 2 * np.log((Z ** 2 / q[:, None]).mean(0)) - np.log(q).sum() / 2
            e = ((G @ (Z / q[:, None]) - T) ** 2).sum(0) / (T ** 2).sum(0)
            best = (ev, e) if best is None else (np.maximum(best[0], ev), np.where(ev > best[0], e, best[1]))
    return best[1]


def case(job):
    level, band, long = job
    two, Y = families(patches(ARCHIVE[long][0], level, band, ARCHIVE[long][1]), level, band), patches((CHOICE,), level, band, 5)
    e = []
    for n in SIZES:
        p = [np.random.default_rng([n, r]).permutation(len(Y) // 2) for r in range(DRAWS)]
        e.append(np.mean([[errors(f, Y, windtest.pairs(q[:n]), windtest.pairs(q[n:n + 100])).mean() for f in two] for q in p], 0))
    e = np.array(e)
    return dict(archive=long, level=int(winds.LEVELS[level]), band=band, turn=turning.crossing(SIZES, e[:, 0], e[:, 1]), exact=e[:, 0].tolist(), free=e[:, 1].tolist())


def forecast(cells=CELLS, archives=tuple(ARCHIVE), out=windtest.OUT / 'maps-archive.json'):
    with ProcessPoolExecutor(CORES) as pool:
        R = list(pool.map(case, [(k, b, v) for v in archives for k, b in cells]))
    out.write_text(json.dumps(dict(sizes=SIZES, cases=R)))
    for v in archives:
        e = np.array([[r['exact'], r['free']] for r in R if r['archive'] == v])
        print('%-8s error with the law over error without it, typical case, at %s stations: %s' % (v, SIZES, np.round(np.exp(np.log(e[:, 0] / e[:, 1]).mean(0)), 2)))


if __name__ == '__main__':
    if sys.argv[1] == 'fetch':
        fetch(sys.argv[2:] == ['go'])
    if sys.argv[1] == 'read':
        read([int(y) for y in sys.argv[2:]] or YEARS)
    if sys.argv[1] == 'forecast':
        forecast()
