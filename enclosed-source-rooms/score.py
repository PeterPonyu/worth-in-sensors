"""Tables and the criteria for a room. The threshold of the warning comes from the furnished room and from simulated rooms, never from the room it is tested on."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import FOUND, RESULTS, boot  # noqa: E402

DETECT, FALSE_ALARM = 80., 5.                                                 # per cent
SIGNALS = {'noise against the background': lambda u, background: u['noise']['exact physics'] / background,
           'noise against the generic prior': lambda u, background: u['noise']['exact physics'] / u['noise']['generic'],
           'found source': lambda u, background: u['gain'] if u['among'] else 0.}


def load(what):
    return sorted((json.loads(p.read_text()) for p in (RESULTS / what).glob('*.json')), key=lambda j: j['position'])


def compare(J, part, a, b):
    """Difference of two priors in dB over positions, with a bootstrap interval. Positive: a is worse."""
    x = np.array([j[part][a]['error'] - j[part][b]['error'] for j in J if j[part]])
    return (*boot(x), int((x > 0).sum()), len(x))


def signals(J, name):
    """The warning signal for every enclosed and every one-sided set of microphones, and the position each belongs to."""
    f = SIGNALS[name]
    rows = [(j['position'], f(s['enclosed'], j['background']), f(s['one_side'], j['background'])) for j in J for s in j['sides']]
    return np.array(rows).reshape(-1, 3)


def alarm(rows, threshold):
    """Every position counts once. -> detected, false alarms, in per cent"""
    each = [((rows[rows[:, 0] == p, 1] > threshold).mean(), (rows[rows[:, 0] == p, 2] > threshold).mean()) for p in np.unique(rows[:, 0])]
    return tuple(100 * np.mean(each, 0))


def threshold(rows):
    """The smallest value that keeps false alarms within the limit on the rows it is read off."""
    for t in np.sort(rows[:, 1:].ravel()):
        if alarm(rows, t)[1] <= FALSE_ALARM:
            return float(t)


def show(what, say=print):
    J = load(what)
    say(f'{what}: {len(J)} positions')
    for part, words in (('placements_held_out', 'whole placements held out'), ('single_held_out', 'single microphones held out')):
        U = [j for j in J if j[part]]
        say(f'  {words}, {len(U)} positions')
        for n in U[0][part]:
            say(f'    {n:22s} error {np.mean([j[part][n]["error"] for j in U]):6.2f} dB, 95 % interval covers {np.mean([j[part][n]["covers"] for j in U]):.0f} %, fitted noise {np.mean([j[part][n]["noise"] for j in U]):.2f} % of the energy')
        for a, b in (('exact physics', 'generic'), ('physics + source', 'generic'), ('physics + source', 'exact physics'), (FOUND, 'generic'), (FOUND, 'exact physics')):
            if a not in U[0][part]:
                continue
            m, lo, hi, k, n = compare(J, part, a, b)
            say(f'    {a} minus {b}: {m:+.2f} dB [{lo:+.2f}, {hi:+.2f}], worse at {k} of {n}')
    say(f'  background noise {np.median([j["background"] for j in J]):.2f} % of the energy (median)')
    for name in SIGNALS:
        r = signals(J, name)
        t = threshold(r)
        d, f = alarm(r, t)
        say(f'  alarm by {name}: median {np.median(r[:, 1]):.2f} enclosed, {np.median(r[:, 2]):.2f} one-sided; threshold {t:.2f} on this room itself detects {d:.0f} % at {f:.1f} % false alarms')
    off = [np.median([s['enclosed']['off'] for s in j['sides']]) for j in J if j['sides']]
    say(f'  found source: {np.median(off):.2f} m from the loudspeaker (median over positions; within 0.3 m at {sum(v < .3 for v in off)} of {len(off)})')


def verdict(what, t, say=print):
    """The three criteria for a room (CRITERIA.md). `t`: threshold of the source search, from other rooms."""
    J = load(what)
    a, b, c = (compare(J, 'placements_held_out', *p) for p in (('exact physics', 'generic'), (FOUND, 'generic'), (FOUND, 'exact physics')))
    d, f = alarm(signals(J, 'found source'), t)
    r = {'exact physics is worse than the generic prior': a[1] > 0, 'one found source beats both': b[2] < 0 and c[2] < 0, 'the alarm works': d >= DETECT and f <= FALSE_ALARM}
    facts = [f'{m:+.2f} dB [{lo:+.2f}, {hi:+.2f}]' for m, lo, hi, *_ in (a, b)] + [f'detects {d:.0f} %, false alarms {f:.1f} % with threshold {t:.2f}']
    for (k, v), fact in zip(r.items(), facts):
        say(f'  {"met   " if v else "missed"}  {k}: {fact}')
    return r


if __name__ == '__main__':
    if len(sys.argv) == 3:
        verdict(sys.argv[1], float(sys.argv[2]))
    else:
        show(sys.argv[1])
