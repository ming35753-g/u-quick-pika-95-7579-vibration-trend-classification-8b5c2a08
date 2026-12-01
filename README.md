# u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ming35753-g/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ming35753-g/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation for a single sensor series: given timestamps (elapsed days) and amplitudes, report one of `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, plus the onset time of the change when there is one.

## How it works

`main.py` is Python 3.13, standard library only, deterministic, no network. It works in log-amplitude space and proceeds in stages:

1. **Floor separation.** Inactive floor readings are a tight cluster 5x or more below the active level (the largest adjacent gap in the dev cases is 0.19 dex without a floor and 0.73 dex or more with one), so they are split off and excluded from shape analysis. Rules A (<15 active readings) and B (active span <14 days) are decided on the active readings.
2. **Glitch removal.** An isolated reading far from both neighbours (while the neighbours agree) is a sensor glitch — unless its value recurs elsewhere in the series, in which case it is a real operating level, however far it sits from its immediate neighbours.
3. **Departure scan.** A growing baseline window sets the bar from its upper quartile, so a mere change in the mix of recurring operating levels never triggers. A departure needs the 3-reading median above the bar, the upper envelope of the next 7 readings above the baseline's upper envelope, and at least 3 readings above the bar in the next 12. A departure that returns to baseline becomes a *bump*; one that never returns is the change.
4. **Return and regime checks.** A return is judged on the 90th percentile over a window spanning at least 10 days, so a chance run of low-mode readings in a dense series cannot fake a recovery. A departure that only revisits an earlier high regime, or a bump whose level recurs later, is a recurring operating level, not a change.
5. **Shape.** A non-returning departure is a rise when the second half of the post-onset stretch sits clearly above the first half (the first 3 days are skipped, so a step's finite ramp does not count), otherwise a step. For a rise the onset is walked back to where the level first left the baseline envelope.
6. **Spike validation.** A bump counts as a spike only if it is multi-reading and multi-day, clearly elevated, still elevated near its end (a decaying restart transient is not a spike), and its level recurs neither before nor after.
7. **Model fallback.** If the scan finds nothing, whole-distribution step / rise / spike models (every quantile must move together, so a mix change does not count) catch a step masked by a level-mix change or a rise too gradual for a growing baseline window to notice.
8. **Rule C.** A short elevated tail (2–5 readings, under 7 days) is `insufficient_data`, unless it is a decaying transient or a return to an earlier regime.

## Validation (measured)

- Kit dev examples: **8/8 pass** with the reference checker (onsets: dev-1 41.27 vs true 42.09, dev-4 74.09 vs 74.09, dev-6 49.89 vs 50.99, dev-7 38.22 vs 38.99).
- Synthetic suite (150 cases, 30 per label, generated to the brief's "judgeable" standard — ambiguous cases excluded): **110/150 (73%)** — sustained_rise 15/30, step_stable 19/30, spike_recovery 21/30, no_change 25/30, insufficient_data 30/30. The main residual errors are onset localisation on the slowest rises (label right, onset >4 days off) and sparse spikes with too few clearly-elevated readings.
- Performance: 0.23 s for a 30000-reading series (cap 1.2 s per case); ~0.3 s for the 8 dev examples together.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=path/to/input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

Each `.in` file is one JSON line `{"timestamps": [...], "values": [...]}`; the matching `.out` file is written as `{"label": ..., "onset_time": ...}`. A single input file can also be passed as an argument.

---

<sub>Entered on [make.fun](https://make.fun/?ref=z4yv0914&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
