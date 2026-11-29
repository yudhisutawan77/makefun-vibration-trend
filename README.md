# Vibration Trend Classification and Onset Estimation

[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/yudhisutawan77/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/yudhisutawan77/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty on make.fun. A single-file Python 3.13 (standard library only) classifier that reads one JSON line per `.in` file (`timestamps` + `values`) and writes one JSON line per case (`label` + `onset_time`).

## How it works

Everything is done in log10 space, so the classifier is scale-invariant across the wide range of baselines (0.26 to 15.8 in the dev examples). It first splits off low "floor" readings logged while the sensor is inactive (largest gap in the sorted log-values, accepted only when the low cluster is sandwiched in time, huge, or tiny in absolute terms), then applies the insufficient-data rules A (fewer than 15 active readings) and B (active span under 14 days), removes isolated one-reading glitches, and compares robust early-baseline, late-level and peak quantiles to tell spike, step, rise and flat apart. Onset is the first sustained departure from the early baseline; for a slow rise a flat-then-linear kink fit pulls the onset back from its late level-crossing, and rule C (a short elevated tail at the very end) is applied explicitly before falling back to `no_change`. Temporary effects are handled as the rules require: restart transients, returns to an earlier high regime, recurring operating levels, gaps of days to weeks, and heavy-tail noise with daily/weekly cycles.

## Local results

- Dev examples: 8/8 (label correct and onset within the checker's tolerance on every case).
- Synthetic suite (270 generated cases with known ground truth, three seeds): about 66% fully correct, strongest on `no_change` and `insufficient_data`, weakest on slow/accelerating rises whose onset lags the level crossing by days.
- Robustness: a 30,000-reading case runs in ~0.3 s (limit 1.2 s), 4-element input and constant/all-floor inputs do not crash, and repeated runs are byte-identical.
