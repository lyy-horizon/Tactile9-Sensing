# 九通道电子皮肤 | Tactile9 Sensing

[English](README.md) · [完整实验素材](assets/images/README.md) · [数据集](training/data/README.md) · [演示视频发布页](https://github.com/yygxdyxn-coder/Tactile9-Sensing/releases)

**从九路压力信号到连续触觉定位，再到手写文字。** 本项目在柔性硅胶层下布置 3×3 薄膜压敏传感器阵列，利用载荷在相邻传感器之间的空间耦合与神经网络，实现接触位置和名义下压深度的联合推断。

![九通道电子皮肤完整系统](assets/images/apparatus.jpg)

| 九路传感器 | 采样频率（目标） | 留出位置平均误差 | 深度 MAE |
|---:|---:|---:|---:|
| 3×3 | 50 Hz | **1.417 mm** | **0.240 mm** |

测试窗口保留率 71.93%；定位和深度结果为三个随机种子的均值。

## 1. 应用演示：从触觉到文字

### HELLO WORLD 手写识别

上位机实时预测 XY 坐标和深度，依据接触状态区分笔画并重建轨迹，再通过外部视觉识别服务将字母转换为文字。下方是实际录制视频中的字母 E，而非示意图或人工绘制。

<img src="assets/demo/letter_e.png" alt="实测字母 E 轨迹" width="560">

![HELLO WORLD 手写识别动态展示](assets/demo/hello_world_preview.gif)

[观看或下载完整版视频（80 秒）](https://github.com/yygxdyxn-coder/Tactile9-Sensing/releases/download/media-20261128/hello_world.mp4)

### 实时按压与位置预测

![实时定位动态展示](assets/demo/live_pressure_position_preview.gif)

[观看或下载完整版视频（101 秒）](https://github.com/yygxdyxn-coder/Tactile9-Sensing/releases/download/media-20261128/live_pressure_position.mp4)

### 不同书写方式：压头与手指

![不同书写方式动态展示](assets/demo/writing_materials_preview.gif)

[观看或下载完整版视频（36 秒）](https://github.com/yygxdyxn-coder/Tactile9-Sensing/releases/download/media-20261128/writing_materials.mp4)

以上 GIF 为真实视频片段，可直接在 GitHub 首页观看；完整 MP4 随 `media-20261128` Release 发布。字符识别属于应用演示，尚未建立独立标注集评测其准确率。

## 2. 硬件设计与信号采集

| 电子皮肤装配 | 3×3 传感器阵列 |
|:---:|:---:|
| <img src="assets/images/assembled_skin.jpg" width="340" alt="装配实物"> | <img src="assets/images/sensor_array.jpg" width="340" alt="压敏阵列"> |
| STM32 采集电路 | 编号及接线示意 |
| <img src="assets/images/divider_circuit_detail.jpg" width="340" alt="分压电路"> | <img src="assets/images/sensor_numbering_wiring.jpg" width="340" alt="编号和接线"> |

| 部件 | 规格与作用 |
|---|---|
| 压敏传感器 | RP-C7.6-LT，3×3 阵列，敏感区边缘间距 2 mm |
| 柔性覆盖层 | 6 mm 硅胶，Shore A5 |
| 机械结构 | 3D 打印外壳及亚克力底板 |
| 采集电路 | 九路独立分压，STM32F103，12 位 ADC，顺序扫描 |
| 制造 | Bambu Lab X1 Carbon，0.4 mm 喷嘴；第二个 3MF 保存 A1 预设 |

[机械结构与打印文件](hardware/README.md) · [固件与引脚定义](firmware/README.md) · [全部实物图](assets/images/README.md)

## 3. 自动化实验平台

将改装 i3 打印机作为 XYZ 位移平台，通过球形触头在硅胶表面执行自动采样，记录相对阵列中心的 XY 偏移、名义下压深度及九路响应。独立的位移与接触力实验用于观察载荷变化。

| 自动采样装置 | 球形触头接触特写 | 位移与接触力实验 |
|:---:|:---:|:---:|
| <img src="assets/images/sampling_contact.jpg" width="230"> | <img src="assets/images/probe_contact_detail.jpg" width="230"> | <img src="assets/images/displacement_force_experiment.jpg" width="230"> |

![自动采样软件](assets/images/software/xyz_sampler.png)

```mermaid
flowchart TD
 A[XYZ 位移平台] --> B[位置与深度标签]
 A --> C[硅胶及压敏阵列]
 C --> D[STM32 九通道采集]
 D --> E[窗口统计及筛选]
 B --> F[监督训练]
 E --> F
 F --> G[MLP 位置与深度模型]
 E --> H[实时推断]
 G --> H
 H --> I[轨迹重建与字符识别]
```

## 4. 数据集与采样设计

八批静态采样共 5,400 个窗口、425 个不同 XY 位置，保存原始九路帧、坐标、深度及会话信息；连续阶梯实验另保存 174,639 帧及 300 个测量段。按位置划分训练、验证与测试样本，避免同位置泄漏。

![采样点空间分布](assets/figures/sampling.png)

[数据集结构、原始帧、字段说明与划分](training/data/README.md)

## 5. 预测模型与实验结果

静态模型采用 9–64–32–3 ReLU MLP，由九路窗口均值联合预测 X、Y 与下压深度。固定信号阈值筛选依据原始网格零深度记录建立，输入与目标缩放采用原始保留网格训练集。通过补采扩展空间覆盖，比较随机种子 42–44 的结果。

| 实验 | 平均定位误差 | 深度 MAE |
|---|---:|---:|
| v12 留出测试，规则网格 + points7 | 1.498 mm | 0.264 mm |
| v12 留出测试，规则网格 + points7 + points8 | **1.417 mm** | **0.240 mm** |
| v13 全量部署，4,123 个保留窗口（训练内拟合） | 1.239 mm | 0.208 mm |
| 阶梯实验，空间五折，均值 MLP | 3.842 mm | 0.624 mm |
| 阶梯实验，相同五折，TCN | 5.068 mm | 0.822 mm |

两组静态比较均以 points6 作为留出测试（150 位置、1,079 个保留窗口），补采选择参考开发阶段反馈。下图模型对照为 points8 补采前结果；误差直方图和深度分段为补采 v11 seed-42 权重结果。

![模型对比](assets/figures/models.png)

![留出测试误差](assets/figures/errors.png)

![中心位置阶梯响应](assets/figures/staircase.png)

[逐种子评估结果](training/outputs/holdout_v12/run_20261121_131011_576758/test_all_models.csv) · [时序实验](training/outputs/tcn_v01/run_20261119_181242_693184)

## 安装和复现

数据和权重随 Git 仓库提供。设备界面使用 Windows 和带 Tk 的 Python。先校验原始数据并重放模型预测。

```powershell
git clone https://github.com/yygxdyxn-coder/Tactile9-Sensing.git
cd Tactile9-Sensing
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python training/verify_release.py
.\.venv\Scripts\python training/plot_release.py
```

下列命令分别运行增量训练、留出评估、全量训练和时序实验。每次生成新的运行目录。v12 和 v13 按运行编号读取随仓库保存的 v11 参考模型。

```powershell
.\.venv\Scripts\python training/train_multitask_v11.py
.\.venv\Scripts\python training/evaluate_holdout_v12.py
.\.venv\Scripts\python training/train_full_v13.py
.\.venv\Scripts\python training/train_tcn_v01.py --raw-csv training/data/raw.csv --device cpu
```

运行 `.\.venv\Scripts\python viewer/viewer.py` 打开实时定位界面并选择 STM32 串口。运行 `.\.venv\Scripts\python sampler/sampler.pyw` 打开采样界面，先按实物装配校准参考点、表面高度和行程范围。[采样程序说明](sampler/README.md)

## 目录

| 目录 | 内容 |
| --- | --- |
| [hardware](hardware)、[firmware](firmware) | 装配与打印工程、引脚、USB 固件与串口监视器 |
| [sampler](sampler) | 静态与阶梯采集程序、CSV 计划及时间戳定义 |
| [training/data](training/data) | 原始帧、窗口均值、会话配置与逐行划分 |
| [training](training)、[outputs](training/outputs) | 筛选、训练、评估、模型权重及逐条预测 |
| [viewer](viewer)、[assets](assets) | 实时程序、实际轨迹、研究图表及演示素材 |

## 参考与引用

结构设计参考 [Lu et al., *A Low-Cost Super-Resolution Tactile Sensor: Design, Fabrication, and Validation*, IEEE Sensors Journal (2024)](https://doi.org/10.1109/JSEN.2024.3467254)。引用本项目时可注明仓库地址和提交号。项目自有内容尚未指定许可证。第三方固件许可见 [firmware/licenses](firmware/licenses)。
