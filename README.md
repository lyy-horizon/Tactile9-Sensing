# Tactile9 Sensing

[中文](README_CN.md) · [Experimental media](assets/images/README.md) · [Dataset](training/data/README.md) · [Video releases](https://github.com/yygxdyxn-coder/Tactile9-Sensing/releases)

**From nine pressure signals to continuous touch localization and handwritten text.** A 3 × 3 piezoresistive sensor array beneath a soft silicone layer captures spatially coupled responses. A neural network jointly estimates contact coordinates and nominal indentation depth.

![Nine-channel tactile sensing system](assets/images/apparatus.jpg)

| Sensors | Target sampling rate | Held-out mean XY error | Depth MAE |
|---:|---:|---:|---:|
| 3 × 3 | 50 Hz | **1.417 mm** | **0.240 mm** |

Results are averaged over three random seeds, with 71.93% test-window retention.

## 1. Demonstrations: from touch to text

### HELLO WORLD handwriting

The live viewer estimates XY coordinates and indentation depth, separates strokes by contact state, and reconstructs trajectories. An optional external visual recognition service converts rendered letters into text. The letter E below is extracted from the actual recorded demonstration.

<img src="assets/demo/letter_e.png" alt="Recorded letter E" width="560">

![HELLO WORLD handwriting animation](assets/demo/hello_world_preview.gif)

[Watch or download full video (80 seconds)](https://github.com/yygxdyxn-coder/Tactile9-Sensing/releases/download/media-20261128/hello_world.mp4)

### Real-time contact and position prediction

![Live position prediction](assets/demo/live_pressure_position_preview.gif)

[Watch or download full video (101 seconds)](https://github.com/yygxdyxn-coder/Tactile9-Sensing/releases/download/media-20261128/live_pressure_position.mp4)

### Writing with a probe and fingertip

![Probe and fingertip writing](assets/demo/writing_materials_preview.gif)

[Watch or download full video (36 seconds)](https://github.com/yygxdyxn-coder/Tactile9-Sensing/releases/download/media-20261128/writing_materials.mp4)

The GIFs are excerpts from the real recordings and play directly in this README. Full MP4s accompany the `media-20261128` release. Letter recognition is demonstrated as an application; accuracy has not been evaluated against an independent labeled set.

## 2. Hardware and acquisition electronics

| Assembled skin | 3 × 3 sensor array |
|:---:|:---:|
| <img src="assets/images/assembled_skin.jpg" width="340" alt="Assembly"> | <img src="assets/images/sensor_array.jpg" width="340" alt="Array"> |
| STM32 acquisition circuit | Sensor numbering and wiring |
| <img src="assets/images/divider_circuit_detail.jpg" width="340" alt="Voltage dividers"> | <img src="assets/images/sensor_numbering_wiring.jpg" width="340" alt="Numbering"> |

| Component | Specification and function |
|---|---|
| Piezoresistive sensors | RP-C7.6-LT, 3 × 3 array, 2 mm sensitive-edge gap |
| Soft cover | 6 mm silicone, Shore A5 |
| Mechanical assembly | 3D-printed housing and acrylic base |
| Electronics | Nine independent voltage dividers, STM32F103, sequential 12-bit ADC scan |
| Fabrication | Bambu Lab X1 Carbon, 0.4 mm nozzle; second 3MF includes A1 preset |

[CAD and print projects](hardware/README.md) · [Firmware and pin mapping](firmware/README.md) · [All apparatus photos](assets/images/README.md)

## 3. Automated experimental platform

A modified i3 printer serves as an XYZ stage. A spherical probe scans the silicone surface while logging XY offsets, nominal indentation depth and nine sensor responses. An independent displacement–force experiment explores load changes.

| Automated platform | Probe contact | Displacement–force experiment |
|:---:|:---:|:---:|
| <img src="assets/images/sampling_contact.jpg" width="230"> | <img src="assets/images/probe_contact_detail.jpg" width="230"> | <img src="assets/images/displacement_force_experiment.jpg" width="230"> |

![Automated sampling software](assets/images/software/xyz_sampler.png)

```mermaid
flowchart TD
 A[XYZ stage] --> B[Position and depth labels]
 A --> C[Silicone and sensor array]
 C --> D[STM32 nine-channel acquisition]
 D --> E[Window features and selection]
 B --> F[Supervised training]
 E --> F
 F --> G[Position and depth MLP]
 E --> H[Live inference]
 G --> H
 H --> I[Stroke reconstruction and recognition]
```

## 4. Dataset and sampling design

Eight static sessions include 5,400 windows at 425 distinct XY positions, with original frames, coordinates, depth and session records preserved. A separate staircase run contains 174,639 frames and 300 measurement segments. Training, validation and testing are split by spatial position.

![Sampling distribution](assets/figures/sampling.png)

[Dataset, frame definitions and split manifest](training/data/README.md)

## 5. Models and experimental results

A 9–64–32–3 ReLU MLP maps nine window means to X, Y and indentation depth. The fixed signal gate uses zero-depth records from the original grid; input and target scaling use retained original-grid training samples. Supplemental measurements expand spatial coverage, evaluated over seeds 42–44.

| Evaluation | Mean XY error | Depth MAE |
|---|---:|---:|
| v12 held-out, grid + points7 | 1.498 mm | 0.264 mm |
| v12 held-out, grid + points7 + points8 | **1.417 mm** | **0.240 mm** |
| v13 deployment, all 4,123 retained windows (training fit) | 1.239 mm | 0.208 mm |
| Staircase, five spatial folds, mean-input MLP | 3.842 mm | 0.624 mm |
| Staircase, same folds, TCN | 5.068 mm | 0.822 mm |

Both static comparisons reserve points6 for evaluation (150 positions, 1,079 accepted windows). Targeted sampling used development feedback. The model comparison predates points8; the error histograms and depth intervals use augmented v11 seed-42.

![Model comparison](assets/figures/models.png)

![Held-out errors](assets/figures/errors.png)

![Centre staircase](assets/figures/staircase.png)

[Per-seed metrics](training/outputs/holdout_v12/run_20261121_131011_576758/test_all_models.csv) · [Temporal experiment](training/outputs/tcn_v01/run_20261119_181242_693184)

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
| [viewer](viewer) and [assets](assets) | Live application, real-time demonstration media, figures and demonstration media |

## Reference and citation

The design draws on [Lu et al., *A Low-Cost Super-Resolution Tactile Sensor: Design, Fabrication, and Validation*, IEEE Sensors Journal (2024)](https://doi.org/10.1109/JSEN.2024.3467254). Cite this repository by URL and commit for reproducibility. The project has no specified license for original material. Third-party firmware terms are supplied in [firmware/licenses](firmware/licenses).
