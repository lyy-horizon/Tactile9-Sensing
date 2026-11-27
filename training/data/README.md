# Dataset guide / 采样数据说明

All eight static sessions have both original window summaries and individual sensor frames. Paths below are relative to this directory. The [manifest](manifest.csv) records source session IDs, record counts, archived file hashes and uncompressed CSV hashes. Read static frames with `pandas.read_csv(path)` (gzip detected automatically).

| Acquisition | Window summary | Unique XY | Windows | Frame source |
| --- | --- | ---: | ---: | --- |
| Grid, five Y rows | points1.csv through points5.csv | 25 | 1,400 | static_sessions/points1 through points5 |
| Random positions | points6.csv | 200 | 2,000 | static_sessions/points6 |
| Supplemental batch A | points7.csv | 100 | 1,000 | static_sessions/points7 |
| Supplemental batch B | points8.csv | 100 | 1,000 | static_sessions/points8 |
| Continuous staircase | [staircase/points.csv](staircase/points.csv) | 25 | 300 | [raw.csv](raw.csv), 174,639 frames |

## Coordinates and timing

`dx_mm,dy_mm` are offsets from the array centre (160.90, 134.10 mm in the recorded machine frame). For the recorded zero-slope surface, X = 160.90 + dx, Y = 134.10 + dy, Z = 18.10 − depth. Depth measures commanded platform travel. Stage coordinates are open-loop. Each session.json records the operator reference and calibration. The grid uses 56 depths from 0 to 5.5 mm at each position. Consult static_split.csv for every other measured combination. CSV mode uses per-row settle and duration from the resolved plan, overriding GUI defaults. The formal plans use 3 s settling and 6 s acquisition at a nominal 50 Hz. Motion-phase targets and host receive timestamps do not establish exact physical contact onset.

## Fields and provenance

| Fields / file | Meaning |
| --- | --- |
| point_id, frames, first_seq, last_seq | Within-session window identifier, contributing frame count and sequence limits |
| x_mm, y_mm, z_mm, surface_z_mm | Machine coordinates and local surface reference (mm) |
| s1_mean…s9_mean, s1_std…s9_std | Window statistics in ADC counts |
| quality, source_line, repeat_index | Acquisition validity and optional imported plan row/repetition |
| static_sessions/*/raw.csv.gz | One row per sampled frame, S1–S9 in 12-bit ADC counts, sequence, board milliseconds and host clocks |
| raw.csv | Staircase frames, phase, label validity, session/trial/point IDs, host receive time (s), board time (ms), target and reported coordinates |
| staircase/ | Executed plan, motion events, holding frames, window statistics and session configuration. Holding frames overlap raw.csv. |
| [static_split.csv](static_split.csv) | Measured XY and depth for every window, source filename, zero-based source row, v11 partition and fixed gate result |
| [Sampler plans](../../sampler/plans) | Planned coordinates, including diagnostic and zero-reference plans. Only session-linked measurements count as observations. |

## Preprocessing and partitions

Calculate a mean and sample SD for each channel from the 25 zero-depth windows in the original training grid. Retain a window when depth > 0 and at least one channel exceeds its baseline by more than max(6 × SD, 1 ADC count). Scale inputs and targets using the original retained grid; supplemental rows add measured positions. The seeds 42–44 control model initialization and training. The original fixed XY split is stored in the v01 checkpoint. v11 uses both supplements for training. v13 fits all accepted records.

| v11 augmented partition | XY positions | Raw windows | Accepted |
| --- | ---: | ---: | ---: |
| Train | 225 | 3,400 | 2,683 |
| Validation | 50 | 500 | 361 |
| Test | 150 | 1,500 | 1,079 |

The 300 staircase segments form a separate five-fold experiment. See [spatial fold assignments](../outputs/tcn_v01/run_20261119_181242_693184/spatial_fold_groups.csv). Run `python training/verify_release.py` from the repository root to reproduce the frame and model checks.

Files ending in `_design.csv` preserve the original proposed timing. The same basename without this suffix matches the acquisition session SHA-256. The 80/20 roles in the supplement design describe its planning stage. The actual v11 split is in static_split.csv.
