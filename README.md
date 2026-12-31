# A conservation law replaces a predictable number of sensors when physics and measurements are fused


- **Code archive (Zenodo):** https://doi.org/10.5281/zenodo.25826695
- **Results and source data (Figshare):** https://doi.org/10.6084/m9.figshare.35527249

Code, numbers and figures of the paper "A conservation law replaces a predictable number of sensors when physics and measurements are fused".

A model that obeys a conservation law by construction has less to learn, so it needs fewer sensors. These programs compute how many fewer, and up to which size of the network, before a sensor is installed.

**What it gives**

1. **A formula for the worth of a law in sensors.** Laws that leave u of the c components of a field free are worth c/u times the sensors in a dense network, and they pay as long as a model without them errs by more than about two to three times what they leave out ([THEORY.md](THEORY.md), `ceiling.py`). In small networks the worth is computed from covariances: a law of the wind is worth 1.2 to 1.3 times the stations in networks of up to 18. The wave equation doubles the microphones of a room at 500 Hz, and with the loudspeaker found it multiplies them by four. For wind the computed worth is within a factor of 1.5 of the measured one in 99% of 555 comparisons.
2. **The number of sensors up to which an exact law pays, from covariances alone.** It is within a factor of two of the measured number in 96% of 51 cases of wind, and again in 96% for neural networks on two other years. For 420 real weather-balloon stations the calculation names the better model in 98% of 228 clear comparisons.
3. **A second instrument.** The balance of wind and pressure ties barometers to a map of the wind, and the calculation gives their worth beforehand: in a network of five stations, one with a barometer beside the anemometer does the work of 1.3 without.
4. **An opened law for larger networks.** A term for what the law leaves out is added, and the same calculation gives its size. In neural networks it improves on the exact law at every number of stations, by a factor of five at 135. In transformers that have read 12 days to 18 years of maps, where the exact law has little left to add, the opened law still lowers the error by 1 to 4%.
5. **An alarm from the readings.** The expected evidence for a leak grows at least as fast as the error that the leak adds ([THEORY.md](THEORY.md)). Where the law pays up to 40 stations or more, the alarm came before the turning point in all 26 cases.
6. **A decision.** Building the law in up to the computed number keeps the error on average within 0.9% of the better choice in hindsight for wind, 0.2% for balloons and 1.4% for neural networks. Three days of archived maps are enough for it.

**For your own field:** a few archived maps in, the worth of the law and the number of sensors up to which it pays out.

```bash
python pays.py maps.npz
```

`python pays.py --example` shows the format and takes three seconds; `pays()` takes the covariances of other laws.

## The systems

| System | Law | What the law leaves out | Data | Result | Shown in |
|---|---|---|---|---|---|
| Wind maps, 17 heights | air neither spreads nor gathers | rising and sinking air | NCEP-DOE Reanalysis 2: computed from 2022, tested on 2020, 2021 and 2023 | At 500 hPa in the north the law pays up to 73 stations (computed: 68) | Figs. 1, 2, 3, 8, S2 |
| Weather balloons, 420 stations | the same | the same, and the error of the instruments | IGRA 2.2: computed from the odd months of 2026, tested on the even ones | The law pays in 50 of 60 cases with today's stations, as computed | Fig. 5 |
| Neural networks | the same law, built in, as a penalty, opened, or absent | rising and sinking air | the wind maps of 2018 to 2023 | The law built in pays up to 33 stations in the middle case, a penalty up to 99; the opened law lowers the error by 9 to 24% up to 90 stations | Figs. 4, 6 |
| Transformers that have read an archive | the same law, built in, opened, or absent | rising and sinking air | daily maps of 1999 to 2016, tested on 2024 and 2025 | After 12 days of maps the exact law gains at most 0.7%; the opened law stays within 0.1% of the better alternative or ahead of it | Fig. 6 |
| Wind and height | balance of wind and pressure, with barometers beside the anemometers | wind across the balance | the same reanalysis, winds and heights: maps of 2022, tested on 2020, 2021 and 2023 | Turning point within a factor of 1.5 in 82% of 34 cases, winner right in 98%. In a network of five, a station with a barometer does the work of 1.3 without one | Fig. 7 |
| Furnished room | wave equation without a source | a loudspeaker | Real Acoustic Fields, 21 positions | The loudspeaker is found to about 10 cm, and exact physics then leads by 2.1 to 3.1 dB | Figs. 4, 9 |
| Empty room | the same | the same | the same source, 54 positions | Three microphones per cube of half a wavelength give the number within a factor of two in 85% of 216 cases | Fig. 4 |
| Two freeways | vehicles neither join nor leave | ramps | NGSIM US-101 and I-80 | Conservation of vehicles lowers the error by 24 and 11% with 400 sensors | Fig. S1 |
| Catchments, 535 rivers (temporal boundary test) | daily water-balance conservation | groundwater exchange and unmeasured storage | CAMELS-US, 1989 to 2008 | Free recurrent model (median NSE 0.752) leads exact (0.728) and opened (0.727) water-balance models | Scope, Supplement |

[CRITERIA.md](CRITERIA.md) gives the data, the definitions and the criterion of every test with its result; Table S1 of the paper shows the same list.

## Data

The results of every run lie on Figshare (`results.zip`). Unpacked in this folder they give Figures 3, 9 and S2 and Table 3 again. The other figures also show the data themselves: the wind maps and a coastline (Figs. 2, 4, 6 and 8), with them the heights (Fig. 7) or the balloons (Fig. 5), the freeways (Fig. S1), and all of these together (Fig. 1). To draw these or to compute a test again, name a folder for the downloads in `DATA_FOLDER`:

| Folder in it | Source | How to get it |
|---|---|---|
| `ncep-reanalysis2-wind` | NCEP-DOE Reanalysis 2 (35 MB a year) | `python winds.py fetch 2022`, and 2018 to 2021 and 2023 |
| `ncep-reanalysis2-heights` | heights of the pressure surfaces, same source | `python heights.py 2022 2020 2021 2023` |
| `ncep-reanalysis2-daily` | the same reanalysis, daily means of 1999 to 2017, 2024 and 2025 (7 GB), only for the transformers | `python archive_maps.py fetch go`, then `read` |
| `igra-2026` | Integrated Global Radiosonde Archive 2.2 (580 MB) | `python balloons.py fetch` |
| `raf-geometry` | Real Acoustic Fields: `all_rx_pos.txt` and `all_tx_pos.txt` of both rooms (9 MB) | from the metadata of the archive, named as in `enclosed-source-rooms/rooms.py` |
| `raf-furnished`, `raf-empty` | recordings of the two rooms (0.7 and 5.2 GB) | `python enclosed-source-rooms/rooms.py fetch furnished --go`, the same with `empty` |
| `ngsim` | Next Generation Simulation, US-101 and I-80 (54 MB) | `python roads.py fetch us-101`, the same with `i-80` |
| `camels` | CAMELS-US catchment dataset (535 basins) | https://gdex.ucar.edu/dataset/camels.html |
| `natural-earth` | coastline 1:110m | `ne_110m_coastline.geojson` of Natural Earth |

## Programs

| File | What it does |
|---|---|
| `pays.py` | **for readers:** the worth of a law and the number up to which to build it in, from a few maps |
| `laws.py` | the laws as Gaussian priors, each with its leak |
| `turning.py` | expected and measured learning curves, evidence, turning point |
| `ceiling.py` | the formula for dense networks: simulated networks, and all systems on one line |
| `heights.py`, `second.py`, `secondjudge.py` | the balance of wind and pressure, with barometers: download; `share`, `try`, `run`; the criteria |
| `shows.py` | the bound on the evidence and the alarm |
| `winds.py`, `windtest.py`, `windjudge.py` | wind: download; `fit`, `expect`, `run`; the criteria |
| `balloons.py`, `balloontest.py`, `balloonjudge.py` | balloons: download and reader; `fit`, `expect`, `run`; the criteria |
| `nets.py`, `netjudge.py` | hundreds of small networks at once: law built in, as a penalty, opened, absent; the criteria |
| `maps.py`, `nets_years.py`, `mapsjudge.py` | the forecast for networks from last year's maps, the networks on given years, the criteria |
| `days/archive.py` | how many days of maps the calculation needs |
| `paths.py` | where the air of a rebuilt wind map goes in twelve hours, with the law and without: `run`, `show` |
| `curves.py`, `expect.py`, `turns.py`, `turns_show.py`, `worth.py`, `judge.py`, `compare.py`, `fields.py` | rooms: learning curves, pilot of 24 microphones, the found source, the criteria; `enclosed-source-rooms` fetches the rooms and searches for the source |
| `roads.py`, `roadtest.py` | freeways |
| `open-rivers/` | temporal water-balance boundary test on 535 CAMELS-US catchments (`rivers.py`, `cells.py`, `train.py`, `judge.py`) |
| `map.py` | simulated wind: up to where the law pays and where a leak is noticed, by the share of the leak |
| `archive_maps.py`, `fieldformer.py`, `formerjudge.py` | transformers trained on up to 18 years of maps |
| `places.py` | where data lie; set `DATA_FOLDER` to your folder |
| `figures/` | one program for each figure, `decisions.py` for the numbers of Table 3, and `recheck.py`, which works out the quoted numbers a second time from the raw results with separate code |
| `tests/` | the laws hold to rounding, the bound of `shows.py` holds for random models |

Python 3.13 with NumPy, SciPy, pandas and matplotlib; the networks also need PyTorch and a graphics card. The wind test takes about an hour and a half on eight cores, the balloons ten minutes:

```bash
python -W ignore windtest.py run && python -W ignore windjudge.py measured
```

All figures and their numbers, about half a minute (set `FONTS` to a folder with the Arial files):

```bash
cd figures && printf '%s\n' overview effect worth_shown formula "atmosphere measured" foreseen networks "ladder measured" "alarm measured" "room furnished" decisions "gallery measured" freeways | xargs -P 5 -I{} sh -c 'set -- {}; f=$1; shift; python -W ignore $f.py "$@"' ; python -W ignore recheck.py
```

**A fault in PyTorch worth knowing.** In version 2.12, the gradient of a loss that contains a forward derivative (`torch.func.jvp`) through `nn.LayerNorm` is silently wrong. `fieldformer.py` therefore has its own `Norm`; a test compares its gradients with numerical differences.
