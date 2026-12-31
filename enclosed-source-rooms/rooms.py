"""The two measured rooms of Real Acoustic Fields: which recordings are needed, where they sit in the archive, and how to get them.

python rooms.py plan  furnished|empty        what would be downloaded; reads only files on this disk
python rooms.py fetch furnished|empty --go   downloads it. Can be stopped and started again; every file is checked

Needed are all recordings of the loudspeaker positions that stand among their own microphones.
"""
import os
import json
import queue
import re
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get('DATA_FOLDER', 'data'))
GEO = DATA / 'raf-geometry'
SOURCE = 'https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/real_acoustic_fields/rir/archived'
PART = 1 << 30                                                               # every archive part except the last is 1 GiB
PLACED = 36                                                                  # microphones that stood on the same towers at the same time
ROOMS = {
    'furnished': dict(stem='raf_furnishedroom', geometry='furnishedroom-FurnishedRoom_metadata_all_', index=DATA / 'raf-furnished/furnishedroom-central-directory.bin',
                      last=9, home=DATA / 'raf-furnished'),
    'empty': dict(stem='raf_emptyroom', geometry='emptyroom-EmptyRoom_metadata_all_', index=GEO / 'emptyroom-central-directory.bin', last=11, home=DATA / 'raf-empty'),
}


def geometry(room):
    """-> loudspeaker pose (quaternion, position) and microphone position of every recording."""
    g = ROOMS[room]['geometry']
    tx, rx = np.loadtxt(GEO / f'{g}tx_pos.txt', delimiter=','), np.loadtxt(GEO / f'{g}rx_pos.txt', delimiter=',')
    return tx, rx[:len(tx)]


def inside(points, x):
    """Is x inside the convex hull of the points?"""
    from scipy.spatial import Delaunay
    return np.linalg.matrix_rank(points - points.mean(0), tol=.05) == 3 and Delaunay(points - x).find_simplex(np.zeros(3)) >= 0


def positions(room):
    """Loudspeaker positions (same pose within 1 cm and 0.02 of the quaternion) with at least 24 microphones around them. -> tx, rx, {number: recordings}"""
    from scipy.cluster.hierarchy import fcluster, linkage
    tx, rx = geometry(room)
    q = tx[:, :4] * np.sign(tx[:, 3:4] + 1e-12)
    u, back = np.unique(np.round(np.hstack([tx[:, 4:] / .01, q / .02]), 0), axis=0, return_inverse=True)
    g = fcluster(linkage(u, 'single'), 1.5, 'distance')[back.ravel()]
    keep = {}
    for c in range(1, g.max() + 1):
        i = np.where(g == c)[0]
        if len(i) >= 24 and inside(rx[i], tx[i, 4:].mean(0)):
            keep[c] = i
    return tx, rx, keep


def entries(room):
    """The archive's own index. -> {recording: place, size and checksum}"""
    b, i, out = ROOMS[room]['index'].read_bytes(), 0, {}
    while b[i:i + 4] == b'PK\x01\x02':
        method, = struct.unpack('<H', b[i + 10:i + 12])
        crc, packed, size = struct.unpack('<III', b[i + 16:i + 28])
        n, x, k = struct.unpack('<HHH', b[i + 28:i + 34])
        part, = struct.unpack('<H', b[i + 34:i + 36])
        start, = struct.unpack('<I', b[i + 42:i + 46])
        m = re.search(r'data/(\d+)/rir\.wav$', b[i + 46:i + 46 + n].decode())
        if m:
            out[int(m[1])] = dict(at=part * PART + start, name=n, method=method, crc=crc, packed=packed, size=size)
        i += 46 + n + x + k
    return out


def ranges(E, ids, most=2 << 20):
    """Byte ranges that hold the wanted files. Neighbours are fetched together, up to 2 MB at a time. -> [[first, last + 1, recordings], ...]"""
    R = []
    for k in sorted(ids, key=lambda k: E[k]['at']):
        a = E[k]['at']
        b = a + 30 + E[k]['name'] + 64 + E[k]['packed']                       # 64 spare bytes for the local extra field
        if R and a <= R[-1][1] + 4096 and b - R[-1][0] <= most:
            R[-1][1] = max(b, R[-1][1])
            R[-1][2].append(int(k))
        else:
            R.append([a, b, [int(k)]])
    return R


def pieces(room, a, b):
    """A range split at the borders of the archive parts. -> [(part's file name, first byte, last byte), ...]"""
    r, cut = ROOMS[room], [a] + [d * PART for d in range(a // PART + 1, b // PART + 1) if a < d * PART < b] + [b]
    name = lambda d: f'{r["stem"]}.zip' if d == r['last'] else f'{r["stem"]}.z{d + 1:02d}'          # noqa: E731
    return [(name(x // PART), x % PART, x % PART + (y - x) - 1) for x, y in zip(cut, cut[1:])]


def unpack(E, a, blob, ids):
    """Recordings out of one fetched range, each checked against the archive's checksum. -> {recording: bytes}, bad ones"""
    good, bad = {}, []
    for k in ids:
        e, o = E[k], E[k]['at'] - a
        n, x = struct.unpack('<HH', blob[o + 26:o + 30]) if blob[o:o + 4] == b'PK\x03\x04' else (0, 0)
        raw = blob[o + 30 + n + x:o + 30 + n + x + e['packed']]
        try:
            raw = zlib.decompress(raw, -15) if e['method'] == 8 else raw
        except zlib.error:
            raw = b''
        if len(raw) == e['size'] and zlib.crc32(raw) == e['crc']:
            good[k] = raw
        else:
            bad.append(k)
    return good, bad


def plan(room):
    tx, rx, keep = positions(room)
    E, ids = entries(room), np.concatenate(list(keep.values()))
    out = ROOMS[room]['home'] / 'wav'
    have = {int(p.stem) for p in out.glob('*.wav')} if out.exists() else set()
    left = [k for k in ids if int(k) not in have]
    R = ranges(E, left)
    return dict(positions=len(keep), recordings=len(ids), have=len(ids) - len(left), ranges=len(R), megabytes=round(sum(b - a for a, b, _ in R) / 1e6, 1),
                microphones=[int(np.median([len(i) for i in keep.values()])), min(map(len, keep.values())), max(map(len, keep.values()))],
                placements=[int(v) for v in np.percentile([len(np.unique(i // PLACED)) for i in keep.values()], [0, 50, 100])]), E, R


def fetch(room, workers=12, get=None, say=print):
    """Every finished recording is written at once, so nothing is fetched twice."""
    import requests
    facts, E, R = plan(room)
    out, jobs, lock, done, failed, t0 = ROOMS[room]['home'] / 'wav', queue.Queue(), threading.Lock(), [0, 0], [], time.time()
    out.mkdir(parents=True, exist_ok=True)
    for r in R:
        jobs.put((r, 0))

    def pull(s, name, a, b):
        with s.get(f'{SOURCE}/{name}', headers={'Range': f'bytes={a}-{b}'}, timeout=(60, 60)) as r:
            if r.status_code != 206 or len(r.content) != b - a + 1:
                raise OSError(f'{name}: HTTP {r.status_code}, {len(r.content)} bytes')
            return r.content

    def work():
        s = requests.Session()
        while True:
            try:
                (a, b, ids), tries = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                blob = b''.join((get or (lambda *p: pull(s, *p)))(*p) for p in pieces(room, a, b))
                good, bad = unpack(E, a, blob, ids)
                if bad:
                    raise OSError(f'{len(bad)} recordings with a wrong checksum')
                for k, raw in good.items():
                    tmp = out / f'{k:06d}.part'
                    tmp.write_bytes(raw)
                    tmp.rename(out / f'{k:06d}.wav')
                with lock:
                    done[0] += len(good)
                    done[1] += b - a
            except OSError as e:
                if tries < 40:
                    time.sleep(min(2 * tries + 1, 20) if get is None else 0)
                    jobs.put(((a, b, ids), tries + 1))
                else:
                    failed.append(str(e))
    T = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
    for t in T:
        t.start()
    while any(t.is_alive() for t in T):
        time.sleep(.05 if get else 10)
        if not get:
            say(f'{time.strftime("%H:%M:%S", time.gmtime())} UTC  {done[0]} of {facts["recordings"] - facts["have"]} recordings, {done[1] / 1e6:.0f} MB, {done[1] / 1e3 / (time.time() - t0):.0f} kB/s', flush=True)
    note = dict(source=SOURCE, licence='CC BY-NC', finished_utc=time.strftime('%F %H:%M', time.gmtime()), recordings=facts['recordings'], failed=failed)
    (ROOMS[room]['home'] / 'receipt.json').write_text(json.dumps(note, indent=1))
    return failed


def main(do, room, *flags):
    facts, *_ = plan(room)
    m, p = facts['microphones'], facts['placements']
    print(f'{room} room: {facts["positions"]} loudspeaker positions, {facts["recordings"]:,} recordings ({m[1]} to {m[2]} per position, median {m[0]}; {p[0]} to {p[2]} microphone placements, median {p[1]})')
    print(f'  on disk {facts["have"]:,}; still to fetch {facts["megabytes"]:,} MB in {facts["ranges"]} pieces, from the public archive to {ROOMS[room]["home"]}')
    if do == 'fetch' and '--go' in flags:
        bad = fetch(room)
        print('  done' if not bad else f'  {len(bad)} pieces failed: {bad[:3]}')
        return bool(bad)
    if facts['megabytes']:
        print('  nothing downloaded; to download: python rooms.py fetch', room, '--go')
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
