# Definitions, criteria and results

Every number is computed on one set of data and tested on another. This page gives the split, the definitions and the criterion of each test with its result; Table 2 of the article shows the same criteria.

## Definitions

- **Error**: mean squared error at places without a sensor, relative to the strength of the field there.
- **Leak**: the share of the field's strength that the law leaves out.
- **Turning point**: the first number of sensors from which the model with the exact law stays behind the model without it, log-linear between the sizes tested. Values outside the tested range count as the nearest tested size.
- **Clear comparison**: the 95% bootstrap interval of the ratio of the two errors (over fields, days or draws) does not contain one.
- **Within a factor of two**: the computed number lies between half and twice the measured one.
- **Alarm**: the Bayes factor for a leak of any size against none, with all settings averaged, exceeds 20.
- **Opened law**: the exact law plus a term for the leak, whose size is fitted together with the other numbers.

## Data and split

| Test | Computed from | Tested on |
|---|---|---|
| Wind maps, 17 heights in three belts (51 cases) | five numbers fitted to the year 2022 | every other one of 75 days of 2020, 2021 and 2023, three regions each: 114 fields per case, 5 to 300 stations |
| Wind and height, balance of wind and pressure (34 cases) | the leak and the mean errors of 2022 | the same days, 5 to 200 stations with an anemometer, a barometer or both |
| Weather balloons, four regions (60 cases) | five numbers fitted to the odd months of 2026 | every fourth day of the even months, 8 to 90 stations, three draws per day |
| Neural networks: two hidden layers of 96 units | the five numbers of 2022 | ten fields per case of 2020, 2021 and 2023, 8 to 135 stations |
| Neural networks: the same, and three hidden layers of 256 units | the maps of 2022 with the kernel of the network at its start | 2018 and 2019: 20 fields per case, and 5 for the larger networks |
| Transformers, 2.7 million weights, two starts | archives of 12 days to 18 years (1999 to 2016), with 2017 for all choices | 2024 and 2025: 40 fields per case, 8 to 135 stations |
| Empty room, 54 loudspeaker positions, four bands (216 cases) | a pilot of 24 microphones; the constant of the rule of three from the furnished room | the other microphones, 6 to 256 of them |

## Criteria and results

| Quantity | Target | Result |
| --- | --- | --- |
| **Wind maps, 2020, 2021 and 2023** |  |  |
| Turning point within a factor of two (rank correlation) | at least 80% of cases (at least 0.70) | 96% (0.83) |
| Computed winner right in clear comparisons | at least 90% | 95% |
| Alarm before a turning point at 40 stations or more | at least 80% of fields | 87% |
| Alarm before a turning point below 20 stations | below 20% of fields | 2% |
| **Wind and height, 2020, 2021 and 2023** |  |  |
| Computed winner right in clear comparisons | at least 90% | 98% |
| Turning point within a factor of 1.5 | at least 80% of cases | 82% |
| Error without a law at the turning point, in units of the leak (within a factor of two of 1.5) | 1.2 to 2.1 (at least 80%) | 1.5 (97%) |
| The same multiple for the wind alone | larger | 2.4 |
| Barometers lower the error, 5 to 18 stations | at least 67% of comparisons | 81% |
| Opened balance ahead of no law, up to 60 stations | at least 90% of comparisons | 98% |
| **Weather balloons, even months** |  |  |
| Computed winner right in clear comparisons | at least 90% | 98% |
| Ratio of the two errors: rank correlation (median distance) | at least 0.60 (at most 10%) | 0.88 (4%) |
| Law helps or hurts as computed at the largest size | at least 80% of cases | 90% |
| Opened law against the better of the two others, up to 27 stations | at most 3% more error | 1.3% more |
| The same from 40 stations on | less error | 0.1 to 3.0% less |
| **Neural networks, wind of 2020, 2021 and 2023** |  |  |
| Turning point within a factor of two, from the five numbers (rank correlation) | at least 70% of cases (at least 0.60) | 67% (0.62) |
| Penalty pays longer than the law built in (behind no law at 135 stations) | at least 75% of cases (at least 60%) | 100% (78%) |
| Opened law ahead of the exact law | at every size | at 8 of 8 sizes |
| Opened law ahead of no law up to 60 stations (at 135 stations) | at every size (at most 15% behind) | at 6 of 6 sizes (7% behind) |
| **Neural networks, wind of 2018 and 2019** |  |  |
| Turning point within a factor of two, from maps and kernel (rank correlation) | at least 80% of cases (at least 0.75) | 96% (0.92) |
| Extra error of the computed decision | at most 5% | 1.4% |
| Turning point within a factor of two, networks of three layers | at least 70% of cases | 94% |
| Opened law against the better of the two others | no more error | 3.3% less |
| **Transformers, wind of 2024 and 2025** |  |  |
| Gain of the exact law at any size, after 3 or 18 years of maps | at most 2% | none |
| Exact law behind no law from 40 stations on, after 3 and 18 years | at least 90% of cases | 87 and 88% |
| Extra error at 135 stations within a factor of two of the computed one (rank correlation) | at least 70% of cases (at least 0.80) | 0% (0.95) |
| Opened law against the better of the two others | at most 5% more error | 0.1% more |
| **Empty room** |  |  |
| Turning point within a factor of two, from a pilot of 24 microphones (rank correlation) | at least 75% of cases (at least 0.70) | 53% (0.79) |
| Turning point within a factor of two, from three microphones per cube | at least 75% of cases | 85% |
| Exact physics with the source found ahead of both others | in four bands | in 2 (250 and 500 Hz) |
| Whole placements held out, 125 Hz: exact physics without a source against the smooth model | more error | 2.5 dB more |
| The same with the source found | less error | 1.8 dB less |
| Loudspeakers found by a threshold on the evidence per microphone (false alarms) | at least 80% (at most 5%) | 39% (1%) |

Results that stay below their target:

- **Neural networks from five numbers.** The turning point is within a factor of two in 67% of the cases, against 70%. The maps of 2022 with the kernel of the network carry more information than five numbers and give 96% on 2018 and 2019, against 80%.
- **Transformers.** From 40 stations on the exact law is behind in 87 and 88% of the cases, against 90%. The extra error at 135 stations keeps the computed order of the cases (rank correlation 0.95), at more than twice the computed size.
- **Empty room.** The pilot of 24 microphones gives the turning point within a factor of two in 53% of the cases, against 75%; three microphones per cube of half a wavelength give 85%. With the loudspeaker found, exact physics leads in the bands of 250 and 500 Hz. A threshold on the evidence per microphone finds 39% of the loudspeakers, against 80%; the alarm of the article is the Bayes factor above, whose limit needs no other data.

`windjudge.py`, `secondjudge.py`, `balloonjudge.py`, `netjudge.py`, `mapsjudge.py`, `formerjudge.py`, `judge.py` and `enclosed-source-rooms/score.py` apply the criteria to the results and write the `*-verdict.*` files.
