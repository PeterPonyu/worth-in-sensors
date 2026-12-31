"""Weather balloons of 2026: real wind measurements at real stations (Integrated Global Radiosonde Archive 2.2, NOAA, public domain).

python balloons.py fetch            the stations of four dense regions, about 420 files and 580 MB; finished files are skipped
python balloons.py read odd         winds of the odd months (to fit); `even`: of the even months (to test)
"""
import os
import datetime as dt
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

HOME = Path(os.environ.get('DATA_FOLDER', 'data')) / 'igra-2026'
FROM = 'https://www.ncei.noaa.gov/pub/data/igra/data/data-y2d/{0}-data-beg2026.txt.zip'
REGIONS = {'Europe': (30, 70, -10), 'Asia': (30, 70, 75), 'North America': (30, 70, -125), 'South Asia': (-20, 20, 70)}       # south, north, west; each 60 degrees wide
HEIGHTS = (1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10)
READ = HOME / 'read'


def stations():
    """-> {number: (latitude, longitude)} of the fixed stations that were active in 2026"""
    out = {}
    for line in (HOME / 'igra2-station-list.txt').read_text(errors='replace').splitlines():
        m = re.match(r'(\S{11})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+.*?\s+(\d{4})\s+(\d{4})\s+(\d+)\s*$', line)
        if m and int(m[6]) >= 2026 and float(m[2]) > -90:
            out[m[1]] = float(m[2]), float(m[3])
    return out


def region(name, places=None):
    a, b, west = REGIONS[name]
    return sorted(i for i, (lat, lon) in (places or stations()).items() if a <= lat <= b and (lon - west) % 360 < 60)


def one(number):
    p = HOME / 'files' / f'{number}.zip'
    if p.exists():
        return 'here'
    tmp = p.with_suffix('.part')
    for _ in range(12):
        r = subprocess.run(['curl', '-sL', '-C', '-', '-m', '900', '--connect-timeout', '60', '-w', '%{http_code}', '-o', str(tmp), FROM.format(number)], capture_output=True, text=True)
        try:
            if zipfile.ZipFile(tmp).testzip() is None:
                tmp.rename(p)
                return 'done'
        except (OSError, zipfile.BadZipFile):
            if r.returncode == 0 or r.stdout == '404':
                tmp.unlink(missing_ok=True)
            if r.stdout == '404':
                return 'no file for 2026'
    return 'failed'


def fetch(at_once=32):
    (HOME / 'files').mkdir(parents=True, exist_ok=True)
    places = stations()
    want = sorted({i for r in REGIONS for i in region(r, places)})
    with ThreadPoolExecutor(at_once) as pool:
        for k, (i, how) in enumerate(zip(want, pool.map(one, want)), 1):
            if k % 20 == 0 or how not in ('here', 'done'):
                print(dt.datetime.now(dt.UTC).strftime('%T'), k, 'of', len(want), i, how, flush=True)


def soundings(number, months):
    """Winds at the standard heights of every sounding at 00 UTC in these months. -> {(month, day): heights x (east, north)}, missing values nan"""
    with zipfile.ZipFile(HOME / 'files' / f'{number}.zip') as z:
        lines = z.read(z.namelist()[0]).decode('ascii', 'replace').splitlines()
    out, w, row = {}, None, {100 * h: k for k, h in enumerate(HEIGHTS)}
    for line in lines:
        if line[0] == '#':
            when = int(line[18:20]), int(line[21:23])
            w = out.setdefault(when, np.full((len(HEIGHTS), 2), np.nan)) if when[0] in months and line[24:26] == '00' else None
        elif w is not None and line[0] == '1' and int(line[9:15]) in row:
            direction, speed = int(line[40:45]), int(line[46:51]) / 10
            if 0 <= direction <= 360 and 0 <= speed < 150:
                a = np.radians(direction)
                w[row[int(line[9:15])]] = -speed * np.sin(a), -speed * np.cos(a)
    return out


def read(months, name):
    """One file per region: winds as days x stations x heights x (east, north)."""
    READ.mkdir(parents=True, exist_ok=True)
    places, days = stations(), sorted({(d.month, d.day) for d in (dt.date(2026, 1, 1) + dt.timedelta(k) for k in range(365)) if d.month in months})
    with ProcessPoolExecutor(8) as pool:
        for r in REGIONS:
            here = [i for i in region(r, places) if (HOME / 'files' / f'{i}.zip').exists()]
            W = np.full((len(days), len(here), len(HEIGHTS), 2), np.nan, np.float32)
            for k, z in enumerate(pool.map(soundings, here, [months] * len(here), chunksize=4)):
                for j, d in enumerate(days):
                    if d in z:
                        W[j, k] = z[d]
            np.savez_compressed(READ / f'{r.replace(" ", "-")}-{name}.npz', W=W, lat=[places[i][0] for i in here], lon=[places[i][1] for i in here], number=here, days=days)
            print(r, W.shape, 'stations with wind at 500 hPa on a middling day:', int(np.median(np.isfinite(W[:, :, HEIGHTS.index(500), 0]).sum(1))), flush=True)


ODD, EVEN = (1, 3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12)

if __name__ == '__main__':
    if sys.argv[1] == 'fetch':
        fetch()
    if sys.argv[1] == 'read':
        read(*{'odd': (ODD, 'odd'), 'even': (EVEN, 'even')}[sys.argv[2]])
