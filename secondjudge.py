"""The criteria for the balance of wind and pressure (CRITERIA.md).

python secondjudge.py expect             errors of 2022, kept as the forecast
python secondjudge.py measured           the days of 2020, 2021 and 2023
"""
import json
import sys

import numpy as np
import pandas as pd

import second
import turning
import windtest

FIRST, FREE, BOTH, WIND, HEIGHT, OPEN = range(6)
N, LEAST, MOST, ALOFT = np.array(second.SIZES, float), 5., 200., 850
OUT = second.OUT


def forecast():
    s = {(r['level'], r['band']): r['share'] for r in json.loads((OUT / 'share-2022.json').read_text())}
    first = {(z['level'], z['band']): z['share'] for z in json.loads((windtest.OUT / 'expected.json').read_text())}
    return [dict(level=k[0], band=k[1], leak_balance=s[k], leak_first=first[k], errors=v.mean(0).tolist()) for k, v in sorted(second.seen('tried').items(), key=lambda q: (-q[0][0], q[0][1]))]


def turn(m, j):
    """Stations from which on law j has the larger error, between the smallest and the largest network"""
    return float(np.clip(turning.crossing(N, m[:, j], m[:, FREE]), LEAST, MOST))


def without(m, n):
    """Error without a law in a network of n stations"""
    return float(np.exp(np.interp(np.log(n), np.log(N), np.log(m[:, FREE]))))


def verdict(fields, plan, seed=0):
    """fields: {(level, belt): fields x sizes x predictions}. plan: the forecast. -> table of cases, statements"""
    rng, rows, right, better, less = np.random.default_rng(seed), [], [], [], []
    for z in plan:
        f = fields.get((z['level'], z['band']))
        if f is None:
            continue
        m, c = f.mean(0), np.array(z['errors'])
        ratio = np.log([(b := f[i].mean(0))[:, BOTH] / b[:, FREE] for i in rng.integers(0, len(f), (400, len(f)))])
        low, high = np.quantile(ratio, [.025, .975], 0)
        clear = (low > 0) | (high < 0)
        right += list((np.sign(np.log(m[:, BOTH] / m[:, FREE])) == np.sign(np.log(c[:, BOTH] / c[:, FREE])))[clear])
        better += list((m[:, OPEN] < m[:, FREE])[N <= 60])
        if z['level'] <= ALOFT:
            less += list((m[:, BOTH] < m[:, WIND])[(N >= 5) & (N <= 18)])
        t = {j: turn(m, j) for j in (FIRST, BOTH, WIND)}
        inside = lambda v: LEAST < v < MOST                                                            # noqa: E731
        rows.append(dict(level=z['level'], band=z['band'], fields=len(f), leak=z['leak_balance'], measured=t[BOTH], expected=turn(c, BOTH),
                         multiple=without(m, t[BOTH]) / z['leak_balance'] if inside(t[BOTH]) else np.nan,
                         multiple_wind=without(m, t[WIND]) / z['leak_first'] if inside(t[WIND]) else np.nan,
                         multiple_first=without(m, t[FIRST]) / z['leak_first'] if inside(t[FIRST]) else np.nan))
    t = pd.DataFrame(rows)
    far, k = np.abs(np.log2(t.expected / t.measured)), t.multiple.dropna()
    out = dict(cases=len(t), winner=dict(clear=len(right), right=float(np.mean(right))),
               turning_point=dict(within_two=float((far <= 1).mean()), within_one_and_a_half=float((far <= np.log2(1.5)).mean()), rank=float(t.measured.corr(t.expected, 'spearman')),
                                  rival_constant_within_one_and_a_half=float((np.abs(np.log2(t.measured.median() / t.measured)) <= np.log2(1.5)).mean())),
               multiple=dict(cases=len(k), median=float(k.median()), quartiles=[float(q) for q in k.quantile([.25, .75])], within_two_of_1_5=float((np.abs(np.log2(k / 1.5)) <= 1).mean()),
                             median_wind=float(t.multiple_wind.median()), median_first=float(t.multiple_first.median())),
               barometer=dict(comparisons=len(less), lower=float(np.mean(less))), opened=dict(comparisons=len(better), lower=float(np.mean(better))))
    s = [out['winner']['right'] >= .9, out['turning_point']['within_one_and_a_half'] >= .8, 1.2 <= out['multiple']['median'] <= 2.1 and out['multiple']['within_two_of_1_5'] >= .8,
         out['multiple']['median'] < out['multiple']['median_wind'], out['barometer']['lower'] >= 2 / 3, out['opened']['lower'] >= .9]
    return t, out | dict(statements={str(i): bool(v) for i, v in enumerate(s, 1)})


def exchange(m, j=BOTH, against=WIND):
    """Stations with prediction `against` that reach the error of prediction j, per station; nan outside the curve"""
    e, c = np.log(m[:, j]), np.minimum.accumulate(np.log(m[:, against]))
    n = np.exp(np.interp(-e, -c, np.log(N))) / N
    return np.where((e <= c[0]) & (e >= c[-1]), n, np.nan)


if __name__ == '__main__':
    if sys.argv[1] == 'expect':
        (OUT / 'expected-2022.json').write_text(json.dumps(forecast(), indent=1) + '\n')
    else:
        t, out = verdict(second.seen(sys.argv[1]), json.loads((OUT / 'expected-2022.json').read_text()))
        pd.set_option('display.width', 200)
        print(t.round(2).to_string(index=False))
        print(json.dumps(out, indent=1))
        t.to_csv(OUT / f'{sys.argv[1]}-turns.csv', index=False)
        (OUT / f'{sys.argv[1]}-verdict.json').write_text(json.dumps(out, indent=1) + '\n')
