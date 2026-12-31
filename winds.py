"""Horizontal wind at 17 heights (NCEP-DOE Reanalysis 2, NOAA PSL, public), every 15 days of a year, 2.5 degrees.

python winds.py fetch 2022        one small request per day and component; finished ones are skipped
"""
import os
import http.client
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HOME = Path(os.environ.get('DATA_FOLDER', 'data')) / 'ncep-reanalysis2-wind'
ADDRESS = 'https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis2/pressure/{v}wnd.{year}.nc.dods?{v}wnd[{t}][0:1:16][0:1:72][0:1:143]'
LEVELS = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10])
LAT, LON = 90 - 2.5 * np.arange(73), 2.5 * np.arange(144)
SHAPE = (17, 73, 144)


def values(body):
    """The numbers of a DAP answer: a text header, the count written twice, then big-endian floats."""
    b = body[body.index(b'Data:\n') + 6:]
    n = int(np.prod(SHAPE))
    if np.frombuffer(b[:8], '>u4').tolist() != [n, n]:
        raise OSError('unexpected answer')
    return np.frombuffer(b[8:8 + 4 * n], '>f4').reshape(SHAPE).astype(np.float32)


def fetch(year):
    HOME.mkdir(parents=True, exist_ok=True)

    def one(j):
        v, t = j
        p = HOME / f'{v}-{year}-{t:04d}.npy'
        for k in range(30):
            if p.exists():
                return
            try:
                with urllib.request.urlopen(urllib.request.Request(ADDRESS.format(v=v, year=year, t=t).replace('[', '%5B').replace(']', '%5D'), headers={'User-Agent': 'research-download'}), timeout=90) as r:
                    a = values(r.read())
                tmp = p.with_suffix('.part.npy')
                np.save(tmp, a)
                tmp.rename(p)
                print(p.name, float(np.abs(a).max()), flush=True)
            except (OSError, ValueError, http.client.HTTPException) as e:
                print(p.name, 'again:', str(e)[:80], flush=True)
                time.sleep(min(2 * k + 1, 20))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, [(v, t) for t in range(0, 1460, 60) for v in 'uv']))
    print('done:', len(list(HOME.glob(f'?-{year}-*.npy'))), 'files', flush=True)


if __name__ == '__main__':
    for y in sys.argv[2:]:
        fetch(int(y))
