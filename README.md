# Tactile9 Sensing

[中文](README_CN.md)

Nine piezoresistive sensors beneath a silicone sheet share the load of a single touch. A neural network decodes this pattern into two surface coordinates and nominal indentation depth. On held-out positions, mean XY error was **1.417 mm** across three seeds, at **71.93%** test-window retention.

## Demonstration

The Windows viewer follows contact in real time, groups points into strokes and renders each character. The image is an actual saved trace. Optional letter recognition sends the rendered character to an external API on request. Character accuracy has yet to be measured against independent labels.

![Recorded trajectory](assets/demo/preview.png)

![Live recognition interface](assets/images/software/locator_recognition.png)

<!-- After uploading release assets, insert links to hello_world.mp4, live_pressure_position.mp4 and writing_materials.mp4. -->

## Apparatus and acquisition

A 6 mm Shore A5 silicone sheet covers a 3 × 3 RP-C7.6-LT array with a 2 mm sensitive-edge gap. A printed housing holds the array against an acrylic base. Nine independent voltage dividers feed a 12-bit STM32F103 ADC, scanned sequentially at a nominal 50 frames/s. The modified i3 stage moves a probe to a known XY offset and commands a displacement relative to the reference surface. Labels are in mm. Download the complete CAD folder to preserve component names. The parts were printed on a Bambu Lab X1 Carbon with a 0.4 mm nozzle. The second 3MF contains an A1 preset. [Hardware and print projects](hardware/README.md) · [Pin map and firmware build](firmware/README.md)

![Nine-channel tactile sensing apparatus](assets/images/apparatus.jpg)

[Hardware photographs and acquisition software screenshots](assets/images/README.md)

```mermaid
flowchart TD
  A["XYZ stage"] --> B["Silicone and sensor array"]
  A --> C["Position and depth labels"]
  B --> D["STM32 ADC and USB"]
  D --> E["Window means"]
  C --> F["Supervised training"]
  E --> F
  F --> G["MLP checkpoint"]
  E --> H["Live inference"]
  G --> H
  H --> I["Stroke reconstruction and letter recognition"]
```

## Dataset

The eight static sessions contain 5,400 windows at 425 positions. Each window can be traced to its original sensor frames. An independent staircase session contains 174,639 frames across the run, including baseline, motion and 300 measurement segments. Source hashes, coordinates, timing and field definitions accompany the data. [Dataset guide](training/data/README.md)

![Sampling positions](assets/figures/sampling.png)

## Methods and results

Nine window means enter a 9–64–32–3 ReLU MLP. A fixed gate compares channel responses with the original grid's zero-depth baseline. Input and target scaling use the original retained training grid. Supplemental measurements expand spatial coverage. The six v11 checkpoints compare training with and without the second supplement across seeds 42–44.

| Evaluation | Mean XY error | Depth MAE |
|---|---:|---:|
| v12 held-out, grid + points7 | 1.498 mm | 0.264 mm |
| v12 held-out, grid + points7 + points8 | 1.417 mm | 0.240 mm |
| v13 deployment, all 4,123 accepted windows, training fit | 1.239 mm | 0.208 mm |
| Staircase, five spatial folds, mean-input MLP | 3.842 mm | 0.624 mm |
| Staircase, same folds, TCN | 5.068 mm | 0.822 mm |

Both static comparisons reserve points6 for evaluation, including 1,079 accepted test windows at 150 positions. Targeted sampling used development feedback. The first chart below compares models trained before points8. The histograms and depth intervals use the augmented v11 seed-42 checkpoint. [Per-seed holdout metrics](training/outputs/holdout_v12/run_20261121_131011_576758/test_all_models.csv) · [Temporal experiment](training/outputs/tcn_v01/run_20261119_181242_693184)

![Model comparison](assets/figures/models.png)

![Held-out errors](assets/figures/errors.png)

![Centre staircase](assets/figures/staircase.png)

## Reproduce

The repository includes the data and weights in ordinary Git. Use a Python installation with Tk on Windows for the device interfaces.

```powershell
git clone https://github.com/yygxdyxn-coder/Tactile9-Sensing.git
cd Tactile9-Sensing
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python training/verify_release.py
.\.venv\Scripts\python training/plot_release.py
```

Optional training and evaluation commands follow. Each writes a new timestamped run. The v12 and v13 scripts select the archived v11 reference run by ID, which keeps the published comparison reproducible when new training runs exist.

```powershell
.\.venv\Scripts\python training/train_multitask_v11.py
.\.venv\Scripts\python training/evaluate_holdout_v12.py
.\.venv\Scripts\python training/train_full_v13.py
.\.venv\Scripts\python training/train_tcn_v01.py --raw-csv training/data/raw.csv --device cpu
```

Launch the viewer with `.\.venv\Scripts\python viewer/viewer.py` and select the STM32 serial port. For stage acquisition run `.\.venv\Scripts\python sampler/sampler.pyw`. Set the machine reference, surface height and travel limits for the actual fixture before movement. [Sampling procedure](sampler/README.md)

## Repository

| Directory | Contents |
| --- | --- |
| [hardware](hardware) and [firmware](firmware) | CAD, 3MF projects, ADC mapping, USB firmware and serial monitor |
| [sampler](sampler) | Static and staircase acquisition, CSV plans, timestamp formats |
| [training/data](training/data) | Source frames, measured windows, sessions and split manifest |
| [training](training) and [outputs](training/outputs) | Filtering, training, evaluation, checkpoints and predictions |
| [viewer](viewer) and [assets](assets) | Live application, saved trace, figures and demonstration media |

## Reference and citation

The design draws on [Lu et al., *A Low-Cost Super-Resolution Tactile Sensor: Design, Fabrication, and Validation*, IEEE Sensors Journal (2024)](https://doi.org/10.1109/JSEN.2024.3467254). Cite this repository by URL and commit for reproducibility. The project has no specified license for original material. Third-party firmware terms are supplied in [firmware/licenses](firmware/licenses).
