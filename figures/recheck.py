"""The key numbers of the second paper, worked out a second time from the raw result files. Nothing from the project is imported.

python figures/recheck.py
"""
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

R = Path(__file__).resolve().parents[1] / 'results'
bad = 0


def same(words, told, again, by=1e-6):
    global bad
    a, b = np.atleast_1d(np.asarray(told, float)), np.atleast_1d(np.asarray(again, float))
    ok = a.shape == b.shape and bool(np.all((np.abs(a - b) <= by) | (np.isinf(a) & (a == b))))
    bad += not ok
    print(f'  {"ok  " if ok else "DIFFERS"} {words}: {np.round(a, 4).tolist()} | again {np.round(b, 4).tolist()}')


def turn(sizes, law, free):
    """Going from the largest size down: the first size at which the law is not worse; then the crossing on a log-log line."""
    d = [math.log(a / b) for a, b in zip(law, free)]
    k = len(d) - 1
    while k >= 0 and d[k] > 0:
        k -= 1
    if k == len(d) - 1:
        return math.inf
    if k < 0:
        return 0.
    share = -d[k] / (d[k + 1] - d[k])
    return math.exp(math.log(sizes[k]) * (1 - share) + math.log(sizes[k + 1]) * share)


def ranks(v):
    v = np.asarray(v, float)
    return np.array([(v < x).sum() + ((v == x).sum() + 1) / 2 for x in v])


def rank_correlation(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def winds():
    print('wind maps')
    told = json.loads((R / 'winds/measured-verdict.json').read_text())
    expected = {(z['level'], z['band']): z for z in json.loads((R / 'winds/expected.json').read_text())}
    data, days = defaultdict(lambda: defaultdict(list)), set()
    for p in (R / 'winds/measured').glob('*.json'):
        level, band, year, record = p.stem.split('-')
        days.add((year, record))
        for n, law, free, gain, sector in json.loads(p.read_text()):
            data[int(level), band][int(n)].append((law, free, gain))
    same('cases, days, fields per case', [told['cells'], 38, 114], [len(data), len(days), median(len(v[5]) for v in data.values())])
    assert {y for y, _ in days} == {'2020', '2021', '2023'}
    m, e, before, early = [], [], [], []
    for k, v in data.items():
        n = sorted(v)
        t = turn(n, [np.mean([r[0] for r in v[i]]) for i in n], [np.mean([r[1] for r in v[i]]) for i in n])
        m.append(min(max(t, 5), 300))
        e.append(min(max(expected[k]['hurts'], 5), 300))
        at = max(i for i in n if i <= max(t, 5) and i <= 90)
        share = np.mean([r[2] > math.log(20) for r in v[at]])
        (before if t >= 40 else early if t < 20 else []).append(share)
    within = np.mean([max(a / b, b / a) <= 2 for a, b in zip(m, e)])
    c = median(m)
    same('turning point within a factor of two, rank correlation', [told['turning_point']['within_two'], told['turning_point']['rank']], [within, rank_correlation(m, e)])
    same('one number for all cases', told['turning_point']['rival_constant_within_two'], np.mean([max(a / c, c / a) <= 2 for a in m]))
    same('alarm before harm; harm before alarm (medians over cases)', [told['alarm_before_harm']['median'], told['harm_before_alarm']['median']], [median(before), median(early)])
    same('number of these cases', [told['alarm_before_harm']['cells'], told['harm_before_alarm']['cells']], [len(before), len(early)])
    clear = right = 0                                                           # here the interval comes from the spread of the paired differences, not from resampling
    for k, v in data.items():
        for j, i in enumerate(sorted(v)):
            a, b = (np.array([r[c] for r in v[i]]) for c in (0, 1))
            d = a / a.mean() - b / b.mean()                                     # first-order spread of the log ratio of the two means
            x, s = math.log(a.mean() / b.mean()), d.std(ddof=1) / math.sqrt(len(d))
            if abs(x) > 1.96 * s:
                clear += 1
                right += (x > 0) == (expected[k]['curve'][j][1] > expected[k]['curve'][j][2])
    same('right winner in clear comparisons, another interval', told['winner']['right'], right / clear, .02)


def effect():
    """The map shown in the second figure is the one nearest to the medians, and the end points of the air paths over all maps"""
    p = R / 'winds/paths.json'
    if not p.exists():
        return
    print('air paths')
    told = json.loads((Path(__file__).with_name('drawn') / 'numbers/effect.json').read_text())
    maps = []
    for z in json.loads(p.read_text()):
        if (z['level'], z['band']) == (500, 'north'):
            for sector in sorted({q[5] for q in z['rows']}):
                maps.append({int(q[0]): q[1:5] for q in z['rows'] if q[5] == sector})
    sizes = sorted(maps[0])
    mean = {n: [sum(m[n][k] for m in maps) / len(maps) for k in range(4)] for n in sizes}                                                    # wind and path with the law, wind and path without
    same('maps', told['fields'], len(maps))
    for n in (12, 27, 40, 300):
        a = mean[n]
        same(f'{n} stations: wind (m/s) with and without the law, path (km) with and without', told['mean'][str(n)], [a[0], a[2], a[1], a[3]])
        if str(n) in told['won']:
            same(f'{n} stations: share of maps with the nearer path', told['won'][str(n)], sum(m[n][1] < m[n][3] for m in maps) / len(maps))
    same('stations up to which the law pays for the paths', told['path_turn'], turn(sizes, [mean[n][1] for n in sizes], [mean[n][3] for n in sizes]))
    rows = []
    for q in sorted((R / 'winds/measured').glob('500-north-*.json')):
        year, record = q.stem.split('-')[2:]
        by = defaultdict(dict)
        for n, law, free, _, sector in json.loads(q.read_text()):
            by[int(sector)][int(n)] = math.log(law / free)
        rows += [(int(year), int(record), s, v[27], v[300]) for s, v in by.items()]
    a, b = (np.array([r[k] for r in rows]) for k in (3, 4))
    off = ((a - median(a)) / a.std()) ** 2 + ((b - median(b)) / b.std()) ** 2
    same('map shown: year, record, sector', [*told['day'], told['sector']], rows[int(np.argmin(off))][:3])


def balloons():
    print('balloons')
    told = json.loads((R / 'balloons/even-verdict.json').read_text())
    x, y, last, opened, clear, right = [], [], [], defaultdict(list), 0, 0
    for z in json.loads((R / 'balloons/expected.json').read_text()):
        p = R / 'balloons/even' / f'{z["region"].replace(" ", "-")}-{z["height"]}.json'
        rows = json.loads(p.read_text()) if z.get('curve') and p.exists() else []
        if not rows:
            continue
        days = defaultdict(lambda: defaultdict(list))
        for n, day, _, law, free, open_, _ in rows:
            days[int(n)][day].append((law, free, open_))
        for n, law, free, _ in z['curve']:
            d = np.array([np.mean(v, 0) for v in days[int(n)].values()])
            a, b, c = d.mean(0)
            x.append(math.log(law / free))
            y.append(math.log(a / b))
            opened[int(n)].append(c / min(a, b))
            s = (d[:, 0] / a - d[:, 1] / b).std(ddof=1) / math.sqrt(len(d))
            if abs(y[-1]) > 1.96 * s:
                clear += 1
                right += (x[-1] > 0) == (y[-1] > 0)
        last.append((x[-1], y[-1]))
    same('comparisons and cases', [told['comparisons'], told['today']['cases']], [len(x), len(last)])
    same('rank correlation and typical deviation of the benefit', [told['benefit']['rank'], told['benefit']['off']], [rank_correlation(x, y), median(abs(a - b) for a, b in zip(x, y))])
    same('law pays at the largest size: computed, measured, same side', [told['today']['law_pays_computed'], told['today']['law_pays_measured'], told['today']['same_side']],
         [sum(a < 0 for a, _ in last), sum(b < 0 for _, b in last), np.mean([(a < 0) == (b < 0) for a, b in last])])
    same('opened law against the better of the two, by size', list(told['opened'].values()), [np.mean(opened[n]) for n in sorted(opened)])
    same('right winner in clear comparisons, another interval', told['winner']['right'], right / clear, .02)


def networks(name='2020-2021-2023'):
    p = R / f'winds/nets-{name}-verdict.json'
    if not p.exists():
        return
    print('neural networks')
    told, data = json.loads(p.read_text()), defaultdict(list)
    for r in json.loads((R / f'winds/nets-{name}.json').read_text()):
        data[r['level'], r['band'], r['n'], r['net']].append(r['error'])
    e = {(z['level'], z['band']): z['hurts'] for z in json.loads((R / 'winds/expected.json').read_text())}
    n, cases = sorted({k[2] for k in data}), sorted({k[:2] for k in data})
    mean = {k: np.mean(v) for k, v in data.items()}
    t = {kind: [min(max(turn(n, [mean[(*c, i, kind)] for i in n], [mean[(*c, i, 'free')] for i in n]), n[0]), n[-1]) for c in cases] for kind in ('exact', 'soft', 'open')}
    x = [min(max(e[c], n[0]), n[-1]) for c in cases]
    same('turning point within a factor of two, rank correlation', [told['turning_point']['within_two'], told['turning_point']['rank']], [np.mean([max(a / b, b / a) <= 2 for a, b in zip(t['exact'], x)]), rank_correlation(t['exact'], x)])
    same('penalty turns later', told['soft']['later'], np.mean([a > b for a, b in zip(t['soft'], t['exact'])]))
    same('opened against exact, by size', list(told['opened']['against_exact'].values()), [math.exp(np.mean([math.log(mean[(*c, i, 'open')] / mean[(*c, i, 'exact')]) for c in cases])) for i in n], 6e-4)


def needed(sizes, law, free):
    """Stations without the law for the error reached with it, over the stations used; walks along the free curve"""
    out, best = [], np.minimum.accumulate(free)
    for n, e in zip(sizes, law):
        if e < best[-1] or e > best[0]:
            out.append(math.inf if e < best[-1] else 0.)
            continue
        k = max(i for i in range(len(best)) if best[i] >= e)
        if k == len(best) - 1 or best[k] == e:
            out.append(sizes[k] / n)
        else:
            s = math.log(best[k] / e) / math.log(best[k] / best[k + 1])
            out.append(sizes[k] ** (1 - s) * sizes[k + 1] ** s / n)
    return out


def worth():
    p = R.parent / 'figures/drawn/numbers/worth.json'
    if not p.exists():
        return
    print('worth in sensors')
    told, data = json.loads(p.read_text()), defaultdict(lambda: defaultdict(list))
    for f in (R / 'winds/measured').glob('*.json'):
        level, band, *_ = f.stem.split('-')
        for n, law, free, *_ in json.loads(f.read_text()):
            data[int(level), band][int(n)].append((law, free))
    expected = {(z['level'], z['band']): z['curve'] for z in json.loads((R / 'winds/expected.json').read_text())}
    m, c = {}, {}
    for k, v in data.items():
        n = sorted(v)
        m[k] = needed(n, *np.array([np.mean(v[i], 0) for i in n]).T)
        c[k] = needed(n, *np.array([z[1:3] for z in expected[k]]).T)
    same('wind, median by size, measured', told['measured'], [median(q[i] for q in m.values()) for i in range(len(n))], 1e-3)
    same('wind, median by size, computed', told['computed'], [median(q[i] for q in c.values()) for i in range(len(n))], 1e-3)
    pairs = [(a, b) for k in m for a, b in zip(m[k], c[k]) if 0 < a < math.inf and 0 < b < math.inf]
    same('compared, within a factor of 1.5, rank correlation', [told['compared'], told['within_half'], told['rank']], [len(pairs), np.mean([max(a / b, b / a) < 1.5 for a, b in pairs]), rank_correlation(*zip(*pairs))], 2e-3)
    nets = defaultdict(list)
    for r in json.loads((R / 'winds/nets-2020-2021-2023.json').read_text()):
        nets[r['level'], r['band'], r['n'], r['net']].append(r['error'])
    sizes, cases = sorted({k[2] for k in nets}), sorted({k[:2] for k in nets})
    for words, kind in (('networks', 'exact'), ('networks, opened', 'open')):
        w = [needed(sizes, *(np.array([np.mean(nets[(*q, i, z)]) for i in sizes]) for z in (kind, 'free'))) for q in cases]
        same(f'{words}, median by size', [told['systems'][words][str(i)][0] for i in sizes], [median(q[i] for q in w) for i in range(len(sizes))], 1e-3)


def decisions():
    p = R.parent / 'figures/drawn/numbers/decisions.json'
    if not p.exists():
        return
    print('price of a rule')
    told, checks = json.loads(p.read_text()), R.parent / 'days/results'

    def price(cases, at):
        """cases: {case: [(size, law, free)]}, at: {case: size up to which the law is built in} -> percent"""
        return 100 * (math.exp(np.mean([np.mean([math.log((a if n < at[k] else b) / min(a, b)) for n, a, b in v]) for k, v in cases.items()])) - 1)

    def four(words, cases, at, **more):
        z, sizes = told['earlier'] if words == 'Networks, 2020 to 2023' else told['systems'][words], sorted({n for v in cases.values() for n, *_ in v})
        one = min(price(cases, dict.fromkeys(cases, n + .1)) for n in [0, *sizes])
        same(f'{words}: always, never, one size, computed', [z['always'], z['never'], z['one'], z['computed'], z['cases']], [price(cases, dict.fromkeys(cases, math.inf)), price(cases, dict.fromkeys(cases, 0)), one, price(cases, at), len(cases)], 1e-4)
        for k, v in more.items():
            same(f'{words}: {k}', z[k], price(cases, v), 1e-4)

    expected = {(z['level'], z['band']): z['hurts'] for z in json.loads((R / 'winds/expected.json').read_text())}
    data = defaultdict(lambda: defaultdict(list))
    for f in (R / 'winds/measured').glob('*.json'):
        level, band, *_ = f.stem.split('-')
        for n, law, free, *_ in json.loads(f.read_text()):
            data[int(level), band][int(n)].append((law, free))
    four('Wind maps', {k: [(n, *np.mean(v[n], 0)) for n in v] for k, v in data.items()}, expected)
    leak = {(z['level'], z['band']): z['share'] for z in json.loads((R / 'winds/expected.json').read_text())}
    extra = lambda v, need: np.mean([math.log((a if b > need else b) / min(a, b)) for _, a, b in v])                       # noqa: E731   the law is built in while the error without it is above `need`
    percent = lambda v: 100 * (math.exp(np.mean(v)) - 1)                                                                    # noqa: E731
    rows = {k: [(n, *np.mean(v[n], 0)) for n in v] for k, v in data.items()}
    same('Wind maps: rule of two numbers', [told['systems']['Wind maps'][k] for k in ('two', 'two_from', 'two_to')], [percent([extra(v, m * leak[k]) for k, v in rows.items()]) for m in (2.5, 2, 3)], 1e-4)

    air, at = {}, {}
    for z in json.loads((R / 'balloons/expected.json').read_text()):
        f = R / 'balloons/even' / f'{z["region"].replace(" ", "-")}-{z["height"]}.json'
        rows = json.loads(f.read_text()) if z.get('curve') and f.exists() else []
        days = defaultdict(lambda: defaultdict(list))
        for n, day, _, law, free, *_ in rows:
            days[int(n)][day].append((law, free))
        for n, law, free, _ in z['curve'] if rows else []:                              # every size is a case of its own here, joined below: the computed winner may change more than once
            air.setdefault((z['region'], z['height']), []).append((int(n), *np.mean([np.mean(v, 0) for v in days[int(n)].values()], 0), law < free))
    z = told['systems']['Balloons']
    cost = lambda pick: 100 * (math.exp(np.mean([np.mean([math.log((a if pick(n, c) else b) / min(a, b)) for n, a, b, c in v]) for v in air.values()])) - 1)                      # noqa: E731
    same('Balloons: always, never, one size, computed', [z['always'], z['never'], z['one'], z['computed'], z['cases']],
         [cost(lambda n, c: True), cost(lambda n, c: False), min(cost(lambda n, c: n <= m) for m in [0, *{n for v in air.values() for n, *_ in v}]), cost(lambda n, c: c), len(air)], 1e-4)

    need = {}
    for f in [f for f in json.loads((R / 'balloons/fitted.json').read_text()) if 'noise' in f]:
        r = f['noise'] / (1 + f['noise'])
        need[f['region'], f['height']] = [m * f['share'] * (1 - r) + r for m in (2.5, 2, 3)]
    same('Balloons: rule of two numbers', [z[k] for k in ('two', 'two_from', 'two_to')], [percent([extra([q[:3] for q in v], need[k][i]) for k, v in air.items()]) for i in range(3)], 1e-4)

    nets = defaultdict(list)
    for r in json.loads((R / 'winds/nets-2020-2021-2023.json').read_text()):
        nets[r['level'], r['band'], r['n'], r['net']].append(r['error'])
    sizes = sorted({k[2] for k in nets})
    cases = {q: [(n, np.mean(nets[(*q, n, 'exact')]), np.mean(nets[(*q, n, 'free')])) for n in sizes] for q in {k[:2] for k in nets}}
    clip = lambda v: min(max(v, sizes[0]), sizes[-1])                                                                    # noqa: E731
    real = {k: clip(turn(*zip(*v))) for k, v in cases.items()}
    maps = {f'{d} {k}': {(c['level'], c['band']): c[k]['turn'] for c in json.loads((checks / f'archive-2022{name}.json').read_text())} for d, name in ((1, '-days1'), (3, '-days3'), (8, '-days8'), (25, '')) for k in ('smooth priors', 'own kernel, plain')}
    four('Networks, 2020 to 2023', cases, maps['3 smooth priors'], fitted=expected)
    near = lambda s: np.mean([max(clip(s[k]) / real[k], real[k] / clip(s[k])) <= 2 for k in cases])                      # noqa: E731
    for k, s in maps.items():
        same(f'days and prior {k}: within a factor of two, price', told['days'][k], [near(s), price(cases, s)], 1e-4)
    same('five numbers: within a factor of two', told['five_numbers'], near(expected))

    for words, name in (('Furnished room', 'furnished'), ('Empty room', 'empty')):
        head, *lines = (R / f'curves/{name}-turns.csv').read_text().split()
        at = {k: head.split(',').index(k) for k in ('position', 'band', 'guess', 'rule')}
        turns = {(int(q[at['position']]), int(q[at['band']])): (float(q[at['guess']] or 'nan'), float(q[at['rule']])) for q in (x.split(',') for x in lines)}
        cases = {}
        for f in (R / f'curves/{name}-turns').glob('*.json'):
            z, total = json.loads(f.read_text()), defaultdict(lambda: np.zeros(2))
            for n, _, _, prior, error, energy, _ in z['measured']:
                total[n, prior] += error, energy
            cases[z['position'], z['band']] = [(n, *(total[n, p][0] / total[n, p][1] for p in ('closed', 'generic'))) for n in sorted({n for n, _ in total})]
        four(words, cases, {k: v[0] for k, v in turns.items()}, cube={k: v[1] for k, v in turns.items()})


def archive():
    """Transformers that have read maps: every ratio of the panel and every number of the verdict, field by field from the files of the runs"""
    home = R / 'winds/formers'
    if not (R / 'winds/formers-verdict.json').exists():
        print('transformers: no results in this folder')
        return
    print('transformers')
    v, f = json.loads((R / 'winds/formers-verdict.json').read_text())['base'], json.loads((Path(__file__).resolve().parent / 'drawn/numbers/networks.json').read_text())['archive']
    runs = defaultdict(lambda: defaultdict(list))
    for p in home.glob('*.json'):
        z = json.loads(p.read_text())
        by = defaultdict(lambda: defaultdict(list))
        for n, errors in z['error'].items():
            for c, e in zip(z['case'], errors):
                by[int(n)][c].append(e)
        for n, q in by.items():
            for c, e in q.items():
                runs[z['archive'], z['kind']][n, c].append(sum(e) / len(e))
    mean = {k: {x: sum(e) / len(e) for x, e in q.items()} for k, q in runs.items()}
    sizes, cases = sorted({n for n, _ in mean['18 years', 'free']}), sorted({c for _, c in mean['18 years', 'free']})
    level = lambda a, b, n: math.exp(sum(math.log(mean[a][n, c] / mean[b][n, c]) for c in cases) / len(cases))     # noqa: E731
    archives = sorted({a for a, _ in mean})
    same('runs, cases, sizes', [25, 51, 8], [sum(len(q[sizes[0], 0]) for q in runs.values()), len(cases), len(sizes)])
    for a in archives:
        for kind in ('exact', 'open'):
            same(f'{kind} law over no law, {a}', [f[f'{a}, {kind}'][str(n)] for n in sizes], [level((a, kind), (a, 'free'), n) for n in sizes])
        best = {x: min(mean[a, 'exact'][x], mean[a, 'free'][x]) for x in mean[a, 'free']}
        same(f'opened law over the better of the two others, {a}', v['opened law against the better of the two others, per cent more error'][a], 100 * (math.exp(sum(math.log(mean[a, 'open'][x] / best[x]) for x in best) / len(best)) - 1), .01)
    for a in ('3 years', '18 years'):
        late = [mean[a, 'exact'][n, c] > mean[a, 'free'][n, c] for n in sizes if n >= 40 for c in cases]
        same(f'law costs from 40 stations on, {a}', v['worse from 40 stations on, share of cases'][a], sum(late) / len(late))
    same('no law over optimal interpolation', list(v['free network against optimal interpolation'].values()), [level(('18 years', 'free'), ('18 years', 'interpolation'), n) for n in sizes], .001)
    z = json.loads((R / 'winds/maps-archive.json').read_text())
    at, names = z['sizes'].index(135), json.loads((home / 'base-free-18-years-0.json').read_text())['cases']
    told = {(r['level'], r['band']): r['exact'][at] - r['free'][at] for r in z['cases'] if r['archive'] == '18 years'}
    more = [mean['18 years', 'exact'][135, c] - mean['18 years', 'free'][135, c] for c in cases]
    tell = [told[tuple(names[c])] if tuple(names[c]) in told else told[tuple(reversed(names[c]))] for c in cases]
    x = v['extra error at 135 stations']
    same('extra error at 135 stations: measured, computed, rank correlation, share within a factor of two', [x['measured'], x['computed'], x['rank'], x['within_two']],
         [median(more), median(tell), rank_correlation(more, tell), sum(.5 <= a / b <= 2 for a, b in zip(more, tell)) / len(more)])


def second():
    """The balance of wind and pressure: errors by law, turning points, the error at the turning point and what a barometer replaces, from the files of the test days"""
    home = R / 'winds/second'
    if not (home / 'measured-verdict.json').exists():
        print('wind and height: no results in this folder')
        return
    print('wind and height')
    v, f = json.loads((home / 'measured-verdict.json').read_text()), json.loads((Path(__file__).resolve().parent / 'drawn/numbers/ladder.json').read_text())
    plan = {(z['level'], z['band']): z for z in json.loads((home / 'expected-2022.json').read_text())}
    data = defaultdict(lambda: defaultdict(list))
    for p in (home / 'measured').glob('*.json'):
        level, band, _, _ = p.stem.split('-')
        for n, *errors, sector in json.loads(p.read_text()):
            data[int(level), band][int(n)].append(errors)
    mean = {k: {n: [sum(e[j] for e in rows) / len(rows) for j in range(6)] for n, rows in q.items()} for k, q in data.items()}
    sizes = sorted(next(iter(mean.values())))
    same('cases, fields, fields per case', [v['cases'], f['fields'], v['cases'] * 114], [len(mean), sum(len(q[5]) for q in data.values()), 114 * len(mean)])
    for words, j in (('one law', 0), ('balance', 2), ('balance opened', 5)):
        use = [n for n in sizes if all(m[n][j] == m[n][j] for m in mean.values())]
        same(f'{words}: error over that without a law', [f[words][str(n)] for n in use], [math.exp(sum(math.log(m[n][j] / m[n][1]) for m in mean.values()) / len(mean)) for n in use])
    inside = lambda x: min(max(x, sizes[0]), sizes[-1])                                                    # noqa: E731
    t = {k: [inside(turn(sizes, [m[n][j] for n in sizes], [m[n][1] for n in sizes])) for j in (0, 2, 3)] for k, m in mean.items()}
    told = {k: inside(turn(sizes, [e[2] for e in z['errors']], [e[1] for e in z['errors']])) for k, z in plan.items()}
    same('turning point within a factor of 1.5', v['turning_point']['within_one_and_a_half'], sum(1 / 1.5 <= told[k] / x[1] <= 1.5 for k, x in t.items()) / len(t))
    same('middle turning point of the first law', f['turning first'], median(x[0] for x in t.values()))

    def price(j, k, leak):
        x, m = t[k][j], mean[k]
        if not sizes[0] < x < sizes[-1]:
            return None
        i = max(q for q in range(len(sizes) - 1) if sizes[q] <= x)
        s = math.log(x / sizes[i]) / math.log(sizes[i + 1] / sizes[i])
        return math.exp((1 - s) * math.log(m[sizes[i]][1]) + s * math.log(m[sizes[i + 1]][1])) / plan[k][leak]
    for words, j, leak in (('median', 1, 'leak_balance'), ('median_wind', 2, 'leak_first'), ('median_first', 0, 'leak_first')):
        same(f'error without a law at the turning point, in leaks ({words})', v['multiple'][words], median(x for k in mean if (x := price(j, k, leak)) is not None))
    less = [m[n][2] < m[n][3] for k, m in mean.items() if k[0] <= 850 for n in (5, 8, 12, 18)]
    ajar = [m[n][5] < m[n][1] for m in mean.values() for n in sizes if n <= 60]
    same('a barometer lowers the error; the opened balance beats no law', [v['barometer']['lower'], v['opened']['lower']], [sum(less) / len(less), sum(ajar) / len(ajar)])

    def replaced(m, n, j):
        """Stations with wind alone that reach this error, per station: going along the falling curve"""
        curve, low = [], math.inf
        for a in sizes:
            low = min(low, m[a][3])
            curve.append(low)
        e = m[n][j]
        if not curve[-1] <= e <= curve[0]:
            return None
        i = next(q for q in range(1, len(sizes)) if curve[q] <= e)
        s = math.log(e / curve[i - 1]) / math.log(curve[i] / curve[i - 1]) if curve[i] < curve[i - 1] else 1.
        return math.exp((1 - s) * math.log(sizes[i - 1]) + s * math.log(sizes[i])) / n
    for words, j in (('added', 2), ('alone', 4)):
        q = f[f'barometer {words}']
        again = [median([x for k, m in mean.items() if k[0] <= 850 and (x := replaced(m, int(n), j)) is not None]) for n in q]
        same(f'wind stations replaced by a barometer {words}', [x[1] for x in q.values()], again, .02)


def further():
    """The networks of 2018 and 2019, from the raw files: turning points, prices, and what the figures and the table of rules show of them."""
    numbers = R.parent / 'figures/drawn/numbers'
    if not (R / 'winds/nets-2-verdict.json').exists():
        return
    print('networks of 2018 and 2019')
    told, shown = json.loads((R / 'winds/nets-2-verdict.json').read_text()), {k: json.loads((numbers / f'{k}.json').read_text()) for k in ('computed', 'networks', 'decisions')}
    for shape, words, verdict in (('small', 'Neural networks', told['1 turning point']), ('large', 'Larger networks', told['3 larger network'])):
        data, fields = defaultdict(list), defaultdict(dict)
        for p in (R / 'winds/nets-2').glob(f'{shape}-*.json'):
            z = json.loads(p.read_text())
            assert set(z['years']) == {2018, 2019}
            for r in z['rows']:
                data[r['level'], r['band'], r['n'], r['net']].append(r['error'])
                fields[r['level'], r['band'], r['n'], r['year'], r['record'], r['sector']][r['net']] = r['error'], r['held']
        sizes, cases = sorted({k[2] for k in data}), sorted({k[:2] for k in data})
        mean, clip = {k: np.mean(v) for k, v in data.items()}, lambda v: min(max(v, sizes[0]), sizes[-1])                         # noqa: B023
        maps = {(c['level'], c['band']): c['own kernel']['turn'] for c in json.loads((R / f'winds/maps-{shape}.json').read_text())['cases']}
        real = [clip(turn(sizes, [mean[(*c, n, 'exact')] for n in sizes], [mean[(*c, n, 'free')] for n in sizes])) for c in cases]
        guess, near = [clip(maps[c]) for c in cases], lambda s: np.mean([max(a / b, b / a) <= 2 + 1e-9 for a, b in zip(s, real)])                                             # noqa: B023
        same(f'{words}: within a factor of two, rank correlation', [verdict['within_two'], verdict['rank']], [near(guess), rank_correlation(guess, real)])
        same(f'{words}: the same in Fig. 3', [shown['computed']['systems'][words][k] for k in ('cases', 'within_two', 'rank')], [len(cases), near(guess), rank_correlation(guess, real)])
        if shape == 'small':
            five = {(z['level'], z['band']): z['hurts'] for z in json.loads((R / 'winds/expected.json').read_text())}
            same(f'{words}: five numbers, best single number', [verdict['five_numbers'], verdict['one_number']], [near([clip(five[c]) for c in cases]), max(near([k] * len(cases)) for k in range(sizes[0], sizes[-1] + 1))])
        fifth = defaultdict(list)
        for (level, band, n, *_), v in fields.items():
            fifth[level, band, n].append(v['exact' if v['exact'][1] <= v['free'][1] else 'free'][0])

        def price(pick):
            return 100 * (math.exp(np.mean([np.mean([math.log(pick(c, n) / min(mean[(*c, n, 'exact')], mean[(*c, n, 'free')])) for n in sizes]) for c in cases])) - 1)                    # noqa: B023
        again = dict(computed=price(lambda c, n: mean[(*c, n, 'exact' if n < maps[c] else 'free')]), always=price(lambda c, n: mean[(*c, n, 'exact')]), never=price(lambda c, n: mean[(*c, n, 'free')]),
                     one=min(price(lambda c, n: mean[(*c, n, 'exact' if n < v else 'free')]) for v in [0, *[n + .5 for n in sizes]]), fifth=price(lambda c, n: np.mean(fifth[(*c, n)])), opened=price(lambda c, n: mean[(*c, n, 'open')]))   # noqa: B023
        leak = {(z['level'], z['band']): z['share'] for z in json.loads((R / 'winds/expected.json').read_text())}
        for k, m in (('two', 2.5), ('two_from', 2), ('two_to', 3)):
            again[k] = price(lambda c, n: mean[(*c, n, 'exact' if mean[(*c, n, 'free')] > m * leak[c] else 'free')])        # noqa: B023
        z = shown['decisions']['systems'][words]
        same(f'{words}: price of {", ".join(again)}', [z[k] for k in again], list(again.values()), 1e-4)
        cost = told['2 decision'] if shape == 'small' else verdict['cost']
        same(f'{words}: the same in the verdict', [cost[k] for k in ('forecast', 'always the law', 'never', 'a fifth of the stations', 'opened law')], [again[k] for k in ('computed', 'always', 'never', 'fifth', 'opened')], 1e-4)
        for kind in ('exact', 'open'):
            same(f'{words}: {kind} against no law, by size', [shown['networks']['further'][f'{shape}-{kind}'][str(n)] for n in sizes], [math.exp(np.mean([math.log(mean[(*c, n, kind)] / mean[(*c, n, 'free')]) for c in cases])) for n in sizes])
        first = [v for k, v in fields.items() if k[2] == sizes[0]]
        rest = [v for v in first if v['exact'][0] <= 2]
        z = shown['networks']['further'][f'{shape}-wild']
        same(f'{words}: fields that err wildly at the smallest size', [z['fields'], z['wild'], z['largest'], *z['others']], [len(first), len(first) - len(rest), max(v['exact'][0] for v in first), np.mean([v['exact'][0] for v in rest]), np.mean([v['free'][0] for v in rest])])


if __name__ == '__main__':
    winds()
    effect()
    balloons()
    networks()
    further()
    worth()
    decisions()
    archive()
    second()
    print(f'\n{bad} numbers disagree')
