# Two measured rooms: recordings, source search, scores

Part of "A conservation law replaces a predictable number of sensors when physics and measurements are fused". A prior that obeys the wave equation exactly needs a source as soon as one stands inside the measured region. These programs fetch the recordings, find the source from the recordings alone, and score every prior.

| File | What it does |
|---|---|
| `rooms.py` | plans or fetches the recordings of either room; `--go` starts the download |
| `run.py` | predicts held-out microphones with every prior; also runs on made-up sound at the real positions (`sim-…`) |
| `scan.py` | finds a source from the recordings alone and says whether it stands among the microphones |
| `score.py` | tables, alarm thresholds, and the three criteria below |
| `test_rooms.py` | 6 tests: download with damaged answers, agreement with `first-room`, source search, threshold |

```bash
python rooms.py plan empty
```

```bash
python -W ignore run.py score furnished
```

**The empty room** (54 positions, whole placements held out; `results/empty-verdict.txt`)

| Criterion | Measured | |
|---|---|---|
| With one source, found from the recordings alone, exact physics beats both other priors | −1.8 dB [−2.3, −1.3] and −4.3 dB [−5.2, −3.3] | met |
| Without a source it has a larger error than the generic prior | +2.5 dB [1.8, 3.3] | met |
| The alarm finds 80% of the enclosed loudspeakers with at most 5% false alarms, at the threshold of the furnished room | 39% [28, 49], 1% false alarms | below 80% |

The threshold (evidence per microphone) comes from the furnished room, and every room has its own; the best one for this room finds 74%. The article uses the alarm of the wind test, a Bayes factor with a limit that needs no other data.
A source term beside an exact prior is known from [Albert and Rath 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7516566/).
