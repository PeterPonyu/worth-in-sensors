"""Vehicle positions on two freeway sections (NGSIM, U.S. Department of Transportation, public), once per second.

python roads.py fetch us-101|i-80      one small query per lane and five minutes; finished ones are skipped
"""
import os
import csv
import io
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path(os.environ.get('DATA_FOLDER', 'data')) / 'ngsim'
ADDRESS = 'https://data.transportation.gov/resource/8ect-6jqj.csv?'
COLUMNS = 'vehicle_id,global_time,local_x,local_y,v_length,v_vel,lane_id'
SPAN = 300_000                                                                     # milliseconds in one query


def ask(**q):
    url = ADDRESS + urllib.parse.urlencode({'$' + k: v for k, v in q.items()})
    for t in range(40):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-download'}), timeout=90) as r:
                return r.read().decode()
        except OSError as e:
            if getattr(e, 'code', 0) == 400:
                raise
            time.sleep(min(2 * t + 1, 20))
    raise OSError('no answer')


def fetch(site):
    lanes = list(csv.DictReader(io.StringIO(ask(select='lane_id,count(*) as n,min(global_time) as a,max(global_time) as b', where=f"location='{site}'", group='lane_id', order='lane_id'))))
    out = HOME / site
    out.mkdir(parents=True, exist_ok=True)
    (out / 'lanes.csv').write_text('lane,rows,first,last\n' + ''.join(f'{r["lane_id"]},{r["n"]},{r["a"]},{r["b"]}\n' for r in lanes))
    a, b = min(int(float(r['a'])) for r in lanes), max(int(float(r['b'])) for r in lanes)
    jobs = [(r['lane_id'], t) for r in lanes for t in range(a - a % SPAN, b + 1, SPAN)]
    jobs = [j for j in jobs if not (out / f'{j[0]}-{j[1]}.csv').exists()]
    print(f'{site}: {len(lanes)} lanes, {(b - a) / 60000:.1f} min, {len(jobs)} queries to go', flush=True)

    def one(j):
        lane, t = j
        body = ask(select=COLUMNS, where=f"location='{site}' AND lane_id='{lane}' AND global_time >= {t} AND global_time < {t + SPAN} AND global_time % 1000 < 100", order='global_time,vehicle_id', limit=200000)
        p = out / f'{lane}-{t}.csv'
        p.with_suffix('.part').write_text(body)
        p.with_suffix('.part').rename(p)
        print(p.name, body.count('\n') - 1, 'rows', flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, jobs))


if __name__ == '__main__':
    for s in sys.argv[2:]:
        fetch(s)
