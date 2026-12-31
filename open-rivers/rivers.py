"""Rain, weather and flow of 536 rivers in the United States, day by day (CAMELS-US, NCAR, CC BY 4.0), and what the climate lets them keep.

python rivers.py choose     which rivers: from published areas alone, no flow is read. -> basins.txt
python rivers.py            reads weather and flow -> store/rivers.npz; only after the rules are fixed
"""
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'open-systems'))
import places                                                                                        # noqa: E402

HOME, STORE = places.DATA / 'camels-us', places.DATA / 'camels-us' / 'store'
ARCHIVES = ('camels-daymet-flow.zip', 'basin_timeseries_v1p2_metForcing_obsFlow.zip')                # the first holds only the files that are read here
ROOT = 'basin_dataset_public_v1p2/'
DAYS = np.arange('1980-01-01', '2009-01-01', dtype='datetime64[D]')
WEATHER = ('prcp', 'srad', 'tmax', 'tmin', 'vp')                                                     # mm a day, W per square metre, degrees, degrees, Pa
STATIC = {'clim': ('p_mean', 'pet_mean', 'p_seasonality', 'frac_snow', 'aridity', 'high_prec_freq', 'high_prec_dur', 'low_prec_freq', 'low_prec_dur'),
          'topo': ('elev_mean', 'slope_mean', 'area_gages2'),
          'vege': ('frac_forest', 'lai_max', 'lai_diff', 'gvf_max', 'gvf_diff'),
          'soil': ('soil_depth_pelletier', 'soil_depth_statsgo', 'soil_porosity', 'soil_conductivity', 'max_water_content', 'sand_frac', 'silt_frac', 'clay_frac'),
          'geol': ('carbonate_rocks_frac', 'geol_permeability')}                                      # the 27 that the published networks were given; none is made from flow
STARTS = 5
BLOCKS = {9: ((2000, 2008),) * STARTS, 3: ((2006, 2008), (2003, 2005), (2000, 2002), (2005, 2007), (2001, 2003)), 1: ((2008, 2008), (2006, 2006), (2004, 2004), (2002, 2002), (2000, 2000))}
CHOICE, TEST = ('1981-01-01', '1989-09-30'), ('1989-10-01', '1999-09-30')


def archive():
    for a in ARCHIVES:
        if (HOME / a).exists():
            return zipfile.ZipFile(HOME / a)
    raise SystemExit('no river archive in %s' % HOME)


def names(z, what):
    """-> {gauge: file}"""
    pattern = {'weather': r'basin_mean_forcing/daymet/\d\d/(\d{8})_lump_cida_forcing_leap\.txt$', 'flow': r'usgs_streamflow/\d\d/(\d{8})_streamflow_qc\.txt$'}[what]
    return {m.group(1): n for n in z.namelist() for m in [re.search(pattern, n)] if m}


def table(part):
    return pd.read_csv(HOME / ('camels_%s.txt' % part), sep=';', dtype={'gauge_id': str}).set_index('gauge_id')


def choose():
    """Rivers of at most 2,000 square kilometres whose four published areas agree within 10 per cent. The usual list of 531 was made in the same way."""
    z, topo = archive(), table('topo')
    info = {p[1].strip(): float(p[-1]) for p in (line.split('\t') for line in z.read(ROOT + 'basin_metadata/gauge_information.txt').decode().splitlines()[1:]) if len(p) >= 6}
    day = {g: float(z.open(n).read(200).decode().splitlines()[2]) / 1e6 for g, n in names(z, 'weather').items() if g in topo.index}
    a = pd.DataFrame({'gages2': topo.area_gages2, 'fabric': topo.area_geospa_fabric, 'information': pd.Series(info), 'daymet': pd.Series(day)}).reindex(topo.index)
    return sorted(a.index[(a.max(axis=1) / a.min(axis=1) <= 1.1) & (a.gages2 <= 2000)])


def weather(text):
    """-> area in square metres, weather on DAYS, number of days that had to be filled"""
    head = text.split('\n', 3)
    t = pd.read_csv(io.StringIO(text), sep=r'\s+', skiprows=4, header=None, names=['y', 'm', 'd', 'h', 'dayl', 'prcp', 'srad', 'swe', 'tmax', 'tmin', 'vp'])
    t.index = pd.to_datetime(dict(year=t.y, month=t.m, day=t.d)).values.astype('datetime64[D]')
    t = t[list(WEATHER)].reindex(DAYS)
    gaps = int(t.isna().any(axis=1).sum())
    t['prcp'] = t['prcp'].fillna(0.)
    return float(head[2]), t.interpolate(limit_direction='both').to_numpy(np.float32), gaps


def flow(text, area):
    """Millimetres a day over the river's area; missing days are NaN"""
    t = pd.read_csv(io.StringIO(text), sep=r'\s+', header=None, names=['gauge', 'y', 'm', 'd', 'cfs', 'flag'], dtype={'gauge': str})
    q = pd.Series(t.cfs.to_numpy(float), pd.to_datetime(dict(year=t.y, month=t.m, day=t.d)).values.astype('datetime64[D]')).reindex(DAYS)
    return (q.where(q >= 0) * .028316846592 * 86400 / area * 1000).to_numpy(np.float32)


def build(where=STORE / 'rivers.npz'):
    places.ready('rivers')
    z, gauges = archive(), (HERE / 'basins.txt').read_text().split()
    w, q, W, Q, A, filled = names(z, 'weather'), names(z, 'flow'), [], [], [], 0
    for g in gauges:
        area, a, gaps = weather(z.read(w[g]).decode())
        W.append(a), Q.append(flow(z.read(q[g]).decode(), area)), A.append(area)
        filled += gaps
    s = pd.concat([table(k)[list(v)] for k, v in STATIC.items()], axis=1).reindex(gauges).astype(float)
    where.parent.mkdir(parents=True, exist_ok=True)
    tmp = where.with_name('tmp-' + where.name)
    np.savez(tmp, gauges=np.array(gauges), weather=np.array(W), flow=np.array(Q), area=np.array(A), static=s.fillna(s.median()).to_numpy(np.float32), pet=s.pet_mean.to_numpy(np.float32))
    tmp.rename(where)
    print('%d rivers, %d days; %d days of weather filled, %d attributes filled, %.1f %% of the flow missing' % (len(gauges), len(DAYS), filled, int(s.isna().sum().sum()), 100 * np.isnan(np.array(Q)).mean()))


def load(where=STORE / 'rivers.npz'):
    if not where.exists():
        raise SystemExit('%s is missing: python rivers.py first' % where)
    with np.load(where) as z:
        return {k: z[k] for k in z.files}


def within(first, last):
    """Positions of the days from first to last"""
    return np.flatnonzero((DAYS >= np.datetime64(first)) & (DAYS <= np.datetime64(last)))


def training(years, start):
    """Water years begin in October"""
    a, b = BLOCKS[years][start]
    return within('%d-10-01' % (a - 1), '%d-09-30' % b)


def kept(dryness):
    """Share of the rain that a climate gives back to the air (Budyko's curve). dryness: water the air could take up, divided by the rain"""
    f = np.asarray(dryness, float)
    return np.sqrt(f * np.tanh(1 / f) * (1 - np.exp(-f)))


def balance(d, days):
    """Two numbers per river, before any training.

    water    share of the rain that ran off in these days, minus the share the climate leaves for the river. Above zero: more water leaves than rain and climate explain. Below: water is lost.
    strain   the same, divided by the share the climate gives back to the air: how much of its evaporation a model must switch off to close the books without that water. From one on it cannot.
    NaN if a fifth of the days is missing."""
    q, p = d['flow'][:, days].astype(float), d['weather'][:, days, 0].astype(float)
    ok = np.isfinite(q)
    ran, air = np.where(ok, q, 0).sum(1) / np.where(ok, p, 0).sum(1).clip(1e-9), kept(d['pet'] / p.mean(1))
    water = np.where(ok.mean(1) >= .8, ran - (1 - air), np.nan)
    return water, water / air


if __name__ == '__main__':
    if sys.argv[1:] == ['choose']:
        g = choose()
        (HERE / 'basins.txt').write_text('\n'.join(g) + '\n')
        print(len(g), 'rivers')
    else:
        build()
