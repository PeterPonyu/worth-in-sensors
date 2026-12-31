"""Fetch only the furnished-room impulse responses whose loudspeaker is enclosed by its own receivers.
Byte-range reads of the public Real Acoustic Fields archive, resumable, every file checked against the archive CRC-32.
usage: fetch_room.py index | list | wavs"""
import sys, os, re, json, time, zlib, struct, threading, queue
from pathlib import Path
import numpy as np, requests
from scipy.spatial import Delaunay
from scipy.cluster.hierarchy import fcluster, linkage

B = 'https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/real_acoustic_fields/rir/archived'
OUT = Path(os.environ.get('DATA_FOLDER', 'data')) / 'raf-furnished'; OUT.mkdir(parents=True, exist_ok=True)
GEO = os.path.join(os.environ.get('DATA_FOLDER', 'data'), 'raf-geometry/furnishedroom-FurnishedRoom_metadata_all_')
CD_OFF, CD_SIZE, LAST_DISK, SEG = 801206381, 16083732, 9, 1073741824
WORKERS = int(os.environ.get('WORKERS', 12))
seg = lambda d: 'raf_furnishedroom.zip' if d == LAST_DISK else f'raf_furnishedroom.z{d + 1:02d}'

def pull(jobs):
    """jobs: list of (archive part, first byte, last byte, target path). Existing complete targets are skipped."""
    q = queue.Queue(); todo = [j for j in jobs if not (j[3].exists() and j[3].stat().st_size == j[2] - j[1] + 1)]
    for j in todo: q.put((j, 0))
    lock, st = threading.Lock(), dict(b=0, n=0, fail=[]); t0 = time.time()
    def work():
        s = requests.Session()
        while True:
            try: (nm, a, b, p), k = q.get_nowait()
            except queue.Empty: return
            tmp = p.with_suffix(p.suffix + '.part')
            try:
                have = tmp.stat().st_size if tmp.exists() else 0
                if have < b - a + 1:
                    with s.get(f'{B}/{nm}', headers={'Range': f'bytes={a + have}-{b}'}, stream=True, timeout=(60, 60)) as r:
                        if r.status_code != 206: raise RuntimeError(f'HTTP {r.status_code}')
                        with open(tmp, 'ab') as f:
                            for c in r.iter_content(65536):
                                f.write(c)
                                with lock: st['b'] += len(c)
                if tmp.stat().st_size != b - a + 1: raise RuntimeError('short read')
                tmp.rename(p)
                with lock: st['n'] += 1
            except Exception as e:
                s = requests.Session()
                if k < 40: time.sleep(min(2 * k + 1, 20)); q.put(((nm, a, b, p), k + 1))
                else: st['fail'].append((str(p), repr(e)))
    T = [threading.Thread(target=work, daemon=True) for _ in range(WORKERS)]
    for t in T: t.start()
    while any(t.is_alive() for t in T):
        time.sleep(10); dt = time.time() - t0
        print(f'{time.strftime("%H:%M:%S", time.gmtime())} UTC {st["n"]}/{len(todo)} pieces, {st["b"] / 1e6:.1f} MB, {st["b"] / dt / 1e3:.0f} kB/s', flush=True)
    if st['fail']: print('FAILED', st['fail'][:5], len(st['fail'])); sys.exit(1)

def index():
    """Fetch the archive's central directory in pieces and join them."""
    d = OUT / 'index-pieces'; d.mkdir(exist_ok=True); step = 1 << 20; jobs = []
    for i, a in enumerate(range(0, CD_SIZE, step)):
        jobs.append((seg(LAST_DISK), CD_OFF + a, CD_OFF + min(a + step, CD_SIZE) - 1, d / f'{i:03d}.bin'))
    pull(jobs); cd = b''.join(j[3].read_bytes() for j in jobs); assert len(cd) == CD_SIZE and cd[:4] == b'PK\x01\x02'
    (OUT / 'furnishedroom-central-directory.bin').write_bytes(cd); print('index complete', len(cd))

def groups():
    """Loudspeaker positions as in the TASLP geometry check (1 cm, quaternion 0.02); keep those inside their receivers' convex hull."""
    tx = np.loadtxt(GEO + 'tx_pos.txt', delimiter=','); rx = np.loadtxt(GEO + 'rx_pos.txt', delimiter=',')[:len(tx)]
    q = tx[:, :4] * np.sign(tx[:, 3:4] + 1e-12); u, inv = np.unique(np.round(np.hstack([tx[:, 4:] / .01, q / .02]), 0), axis=0, return_inverse=True)
    g = fcluster(linkage(u, 'single'), 1.5, 'distance')[inv.ravel()]; keep = {}
    for c in range(1, g.max() + 1):
        i = np.where(g == c)[0]; r = rx[i]
        if len(i) >= 24 and np.linalg.matrix_rank(r - r.mean(0), tol=.05) == 3 and Delaunay(r).find_simplex(tx[i, 4:].mean(0)) >= 0: keep[c] = i
    return tx, rx, keep

def entries():
    b = (OUT / 'furnishedroom-central-directory.bin').read_bytes(); i = 0; E = {}
    while b[i:i + 4] == b'PK\x01\x02':
        method, = struct.unpack('<H', b[i + 10:i + 12]); crc, c, u = struct.unpack('<III', b[i + 16:i + 28]); n, x, k = struct.unpack('<HHH', b[i + 28:i + 34])
        disk, = struct.unpack('<H', b[i + 34:i + 36]); off, = struct.unpack('<I', b[i + 42:i + 46]); name = b[i + 46:i + 46 + n].decode()
        m = re.search(r'data/(\d+)/rir\.wav$', name)
        if m: E[int(m[1])] = dict(name=name, method=method, crc=crc, csize=c, usize=u, disk=disk, off=off)
        i += 46 + n + x + k
    return E

def plan():
    """Byte ranges (header + data) of the wanted files, merged when they touch, split at 2 MB and at archive-part borders."""
    E = entries(); tx, rx, keep = groups(); ids = np.concatenate(list(keep.values())); R = []
    for k in sorted(ids, key=lambda k: (E[k]['disk'], E[k]['off'])):
        e = E[k]; a = e['disk'] * SEG + e['off']; b = a + 30 + len(e['name']) + 64 + e['csize']      # 64 spare bytes for the local extra field
        if R and a <= R[-1][1] + 4096 and b - R[-1][0] <= 2 << 20: R[-1][1] = max(b, R[-1][1]); R[-1][2].append(int(k))
        else: R.append([a, b, [int(k)]])
    return E, keep, ids, R

if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'index': index()
    else:
        E, keep, ids, R = plan(); total = sum(b - a for a, b, _ in R)
        print(len(keep), 'positions,', len(ids), 'responses,', len(R), 'ranges,', round(total / 1e6, 1), 'MB; methods', {E[k]['method'] for k in ids}, 'raw sizes', sorted({E[k]['usize'] for k in ids})[:5])
        if what == 'list': sys.exit()
        P = OUT / 'pieces'; P.mkdir(exist_ok=True); W = OUT / 'wav'; W.mkdir(exist_ok=True); jobs, parts = [], []
        for a, b, ks in R:
            cut = [a] + [d * SEG for d in range(a // SEG + 1, b // SEG + 1) if a < d * SEG < b] + [b]; ps = []
            for x, y in zip(cut, cut[1:]):
                p = P / f'{x:011d}-{y:011d}.bin'; jobs.append((seg(x // SEG), x % SEG, x % SEG + (y - x) - 1, p)); ps.append(p)
            parts.append((a, ps, ks))
        pull(jobs); bad = []
        for a, ps, ks in parts:
            buf = b''.join(p.read_bytes() for p in ps)
            for k in ks:
                e = E[k]; o = e['disk'] * SEG + e['off'] - a; assert buf[o:o + 4] == b'PK\x03\x04', k
                n, x = struct.unpack('<HH', buf[o + 26:o + 30]); s = o + 30 + n + x; raw = buf[s:s + e['csize']]
                raw = zlib.decompress(raw, -15) if e['method'] == 8 else raw
                if zlib.crc32(raw) != e['crc'] or len(raw) != e['usize']: bad.append(k); continue
                (W / f'{k:06d}.wav').write_bytes(raw)
        print('written', len(ids) - len(bad), 'files; checksum failures', len(bad), bad[:5])
        (OUT / 'receipt.json').write_text(json.dumps(dict(source=B, licence='CC BY-NC (as recorded in the TASLP download record)', fetched_utc=time.strftime('%F %H:%M', time.gmtime()), files=len(ids) - len(bad), bytes_requested=int(total), checksum_failures=bad), indent=1))
