"""python -m pytest -q test_rooms.py"""
import io
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'first-room')]
import fetch_room as old  # noqa: E402
import rooms  # noqa: E402
import run  # noqa: E402
import score  # noqa: E402
import t2  # noqa: E402


def archive(n=40, part=5000, seed=0):
    """A zip cut into parts of equal size, with an index whose addresses count parts, as in the published archive."""
    rng, f, wav = np.random.default_rng(seed), io.BytesIO(), {}
    with zipfile.ZipFile(f, 'w') as z:
        for k in range(n):
            wav[k] = rng.integers(0, 40, int(rng.integers(300, 2500)), dtype=np.uint8).tobytes()
            z.writestr(zipfile.ZipInfo(f'room/data/{k:06d}/rir.wav'), wav[k], zipfile.ZIP_DEFLATED if k % 2 else zipfile.ZIP_STORED)
    b = f.getvalue()
    first = b.index(b'PK\x01\x02')
    index, i = bytearray(b[first:b.rindex(b'PK\x05\x06')]), 0
    while index[i:i + 4] == b'PK\x01\x02':
        at, = struct.unpack('<I', index[i + 42:i + 46])
        index[i + 34:i + 36], index[i + 42:i + 46] = struct.pack('<H', at // part), struct.pack('<I', at % part)
        i += 46 + sum(struct.unpack('<HHH', index[i + 28:i + 34]))
    return b, bytes(index), wav


def test_only_the_wanted_recordings_are_fetched_checked_and_resumed(tmp_path, monkeypatch):
    b, index, wav = archive()
    (tmp_path / 'index.bin').write_bytes(index)
    last = (len(b) - 1) // 5000
    monkeypatch.setattr(rooms, 'PART', 5000)
    monkeypatch.setitem(rooms.ROOMS, 'toy', dict(stem='toy', index=tmp_path / 'index.bin', last=last, home=tmp_path))
    want = {1: np.arange(3, 30)}
    monkeypatch.setattr(rooms, 'positions', lambda room: (None, None, want))
    asked, trouble = [], [2]

    def get(name, first, end):
        d = last if name == 'toy.zip' else int(name[-2:]) - 1
        asked.append(end - first + 1)
        got = b[d * 5000 + first:d * 5000 + end + 1]
        if trouble[0]:                                                       # the first answers are damaged; they must be asked for again
            trouble[0] -= 1
            return bytes(len(got))
        return got
    assert rooms.fetch('toy', workers=3, get=get) == []
    assert {int(p.stem): p.read_bytes() for p in (tmp_path / 'wav').glob('*.wav')} == {k: wav[k] for k in want[1]}
    assert rooms.plan('toy')[0]['megabytes'] == 0
    (tmp_path / 'wav/000007.wav').unlink()
    asked.clear()
    rooms.fetch('toy', workers=2, get=get)
    assert (tmp_path / 'wav/000007.wav').read_bytes() == wav[7] and sum(asked) < 3000


def test_same_recordings_and_ranges_as_the_first_room_test():
    E, keep, ids, R = old.plan()
    tx, rx, mine = rooms.positions('furnished')
    assert {k: list(v) for k, v in keep.items()} == {k: list(v) for k, v in mine.items()}
    assert [list(r) for r in rooms.ranges(rooms.entries('furnished'), ids)] == [list(r) for r in R]


@pytest.fixture(scope='module')
def one():
    """The smallest furnished position with made-up sound."""
    tx, rx, keep = rooms.positions('furnished')
    c = min(keep, key=lambda c: len(keep[c]))
    i = keep[c]
    s, every = tx[i, 4:].mean(0), np.vstack([rx, tx[:, 4:]])
    P, _ = run.simulated(rx[i], s, (every.min(0) - .35, every.max(0) + .35), 1, echo=.5)
    return rx[i], P / np.sqrt((np.abs(P) ** 2).mean(0)), s


def test_same_predictions_as_the_first_room_test(one):
    R, P, s = one
    a = t2.evaluate(R, P, s, run.FREQS)
    b, folds = run.held_out(R, P, s, np.random.default_rng(0).permutation(len(R)) % 5)
    assert folds == 5
    for n in run.PRIORS:
        assert b[n]['error'] == pytest.approx(10 * np.log10(a[n]['error']), abs=1e-6)
        assert b[n]['covers'] == pytest.approx(100 * a[n]['cover_total'], abs=1e-6) and b[n]['noise'] == pytest.approx(100 * a[n]['noise_share'], rel=1e-6)


def test_warning_threshold_and_votes():
    rows = np.array([[1, 9, 1], [1, 9, 1], [1, 9, 1], [2, 2, 1.5], [3, 5, 4]], float)
    assert score.alarm(rows, 1.7) == pytest.approx((100, 100 / 3))             # position 1 counts once although it has three rows
    t = score.threshold(rows)
    assert score.alarm(rows, t)[1] <= 5 and score.alarm(rows, t)[0] == pytest.approx(200 / 3)


def test_scan_gain_is_the_gain_of_the_first_room_tests_evidence(one):
    R, P, s = one
    import scan
    waves = 2 * np.pi * np.array(run.FREQS) / run.SPEED
    D, r, want = t2.dist(R, R), np.linalg.norm(R - s, axis=1), 0.
    for b, k in enumerate(waves):
        lam, U = np.linalg.eigh(np.sinc(k * D / np.pi))
        lam, g = np.maximum(lam, 0), np.exp(1j * k * r) / r
        g, y = U.T @ (g / np.sqrt((np.abs(g) ** 2).mean())), U.T @ P[:, b]
        want += t2._search(lam, np.abs(y) ** 2, len(R), np.abs(g) ** 2, g.conj() * y)[0] - t2._search(lam, np.abs(y) ** 2, len(R))[0]
    assert scan.gains(R, P, s[None], waves)[0] == pytest.approx(want, rel=1e-9)


def test_scan_finds_the_source_and_knows_which_side_it_is_on(one):
    import scan
    R, P, s = one
    waves = 2 * np.pi * np.array(run.FREQS) / run.SPEED
    x, gain, among = scan.find(R, P, waves)
    assert among and np.linalg.norm(x - s) < .2 and gain > .5
    far = R.mean(0) + np.array([4., 0, 0])
    r = np.linalg.norm(R - far, axis=1)
    Q = np.exp(1j * waves * r[:, None]) / r[:, None]
    rng = np.random.default_rng(0)
    Q = Q + .02 * np.abs(Q).mean() * (rng.normal(size=Q.shape) + 1j * rng.normal(size=Q.shape))
    assert not (scan.find(R, Q, waves)[2] and scan.find(R, Q, waves)[1] > .5)
