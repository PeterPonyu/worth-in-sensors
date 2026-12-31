"""Heights of the 17 pressure surfaces, on the days of the wind maps (NCEP-DOE Reanalysis 2, NOAA PSL, public).

python heights.py 2022 2020 ...        a few days are read out of the yearly file; finished ones are skipped
"""
import sys

import winds

HOME = winds.HOME.with_name('ncep-reanalysis2-heights')


class Remote:
    """A file on a web server, read in pieces of one megabyte, so that a few days can be taken out of a year"""
    def __init__(self, url, piece=1 << 20):
        import urllib.request
        self.open, self.url, self.piece, self.at, self.kept = urllib.request, url, piece, 0, {}
        with self._ask(0, 0) as r:
            self.size = int(r.headers['Content-Range'].split('/')[1])

    def _ask(self, a, b):
        return self.open.urlopen(self.open.Request(self.url, headers={'User-Agent': 'research-download', 'Range': f'bytes={a}-{b}'}), timeout=60)

    def _part(self, k):
        if k not in self.kept:
            for again in range(6):
                try:
                    with self._ask(k * self.piece, min(self.size, (k + 1) * self.piece) - 1) as r:
                        self.kept[k] = r.read()
                    break
                except OSError:
                    if again == 5:
                        raise
        return self.kept[k]

    def seek(self, to, how=0):
        self.at = to + (0, self.at, self.size)[how]
        return self.at

    def tell(self):
        return self.at

    def read(self, n=-1):
        n = self.size - self.at if n < 0 else min(n, self.size - self.at)
        out = b''.join(self._part(k) for k in range(self.at // self.piece, (self.at + max(n, 1) - 1) // self.piece + 1))
        a = self.at % self.piece
        self.at += n
        return out[a:a + n]

    def readinto(self, b):
        got = self.read(len(b))
        b[:len(got)] = got
        return len(got)


def fetch(*years):
    import h5py
    import numpy as np
    HOME.mkdir(parents=True, exist_ok=True)
    for year in years:
        far = Remote(f'https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis2/pressure/hgt.{year}.nc')
        with h5py.File(far, 'r') as f:
            h = f['hgt']
            factor, offset = (float(np.ravel(h.attrs.get(k, d))[0]) for k, d in (('scale_factor', 1.), ('add_offset', 0.)))
            assert h.shape[1:] == winds.SHAPE and np.allclose(f['lat'][:], winds.LAT) and np.allclose(f['level'][:], winds.LEVELS)
            for t in range(0, 1460, 60):
                p = HOME / f'z-{year}-{t:04d}.npy'
                if not p.exists():
                    a = (h[t].astype(float) * factor + offset).astype(np.float32)
                    np.save(p.with_suffix('.part.npy'), a)
                    p.with_suffix('.part.npy').rename(p)
        print(year, 'days', len(list(HOME.glob(f'z-{year}-????.npy'))), 'height of 500 hPa', float(a[5].min()), float(a[5].max()), 'fetched %.0f MB' % (len(far.kept) * far.piece / 1e6), flush=True)


if __name__ == '__main__':
    fetch(*sys.argv[1:])
