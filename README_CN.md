# 九通道电子皮肤

[English](README.md)

手指按压硅胶时，载荷分散到相邻的薄膜传感器。系统利用九路响应估计接触点的平面坐标和名义下压深度。在按位置留出的测试集上，三个随机种子的平均定位误差为 **1.417 mm**，测试窗口保留率为 **71.93%**。

## 手写演示

上位机实时显示接触位置，按起落笔重建轨迹，并保存字符图像。下图是一次实际保存的轨迹。点击识别可将字符图像发送给外部识别服务。字符识别尚缺独立标注集评测。

![Recorded trajectory](assets/demo/preview.png)

![实时识别界面](assets/images/software/locator_recognition.png)

<!-- After uploading release assets, insert links to hello_world.mp4, live_pressure_position.mp4 and writing_materials.mp4. -->

## 硬件与采集

3×3 的 RP-C7.6-LT 压敏阵列覆盖 6 mm 厚、邵氏硬度 5A 的硅胶层。相邻敏感区边缘相距 2 mm，打印外壳和亚克力底板固定阵列。各通道经独立分压送入 STM32F103，12 位 ADC 顺序扫描，目标帧率 50 Hz。改装 i3 平台控制压头相对阵列中心的 XY 偏移和相对表面的名义下压位移，单位为 mm。下载完整 CAD 目录以保留装配引用。结构件使用 Bambu Lab X1 Carbon、0.4 mm 喷嘴打印，第二个 3MF 保存了 A1 预设。[机械结构与打印配置](hardware/README.md) · [引脚与固件构建](firmware/README.md)

![九通道电子皮肤硬件系统总览](assets/images/apparatus.jpg)

[实物照片与采集软件截图](assets/images/README.md)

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

## 数据集

八批静态采样覆盖 425 个位置，共 5,400 条窗口记录，每个窗口都可追溯到九通道逐帧读数。独立的连续阶梯会话保存了包含基线、运动过程和 300 个测量段的 174,639 帧。[采样清单、字段、坐标与划分](training/data/README.md)

![Sampling positions](assets/figures/sampling.png)

## 方法与结果

九路窗口均值输入 9–64–32–3 的 ReLU 多层感知机。原规则网格的零深度数据用于估计基线和通道阈值，原训练网格的有效记录用于拟合标准化参数。两批补采扩大了空间覆盖范围。v11 的六份权重以 42、43、44 三个种子比较加入第二批补采前后的结果。

| 实验 | 平均定位误差 | 深度 MAE |
| --- | ---: | ---: |
| v12 固定留出，补采至 points7 | 1.498 mm | 0.264 mm |
| v12 固定留出，补采至 points8 | 1.417 mm | 0.240 mm |
| v13 部署模型，4,123 条有效样本的训练内拟合 | 1.239 mm | 0.208 mm |
| 连续阶梯，空间五折，均值 MLP | 3.842 mm | 0.624 mm |
| 连续阶梯，相同五折，TCN | 5.068 mm | 0.822 mm |

两组静态留出实验均将 points6 用于验证与测试，150 个测试位置共有 1,079 条保留记录。补采位置参考了开发阶段的误差分布。下列模型对比图采用加入 points8 前的同条件结果，误差分布图采用补采后的 v11、种子 42。[逐种子留出指标](training/outputs/holdout_v12/run_20261121_131011_576758/test_all_models.csv) · [时序实验结果](training/outputs/tcn_v01/run_20261119_181242_693184)

![Model comparison](assets/figures/models.png)

![Held-out errors](assets/figures/errors.png)

![Centre staircase](assets/figures/staircase.png)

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
