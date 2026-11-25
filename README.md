# Tactile9 Sensing：九通道电子皮肤实验

使用 3×3 压敏传感器阵列、硅胶覆盖层与 STM32 采集九路信号，通过 XYZ 平台提供位置和下压深度标签，训练 MLP 并显示实时接触轨迹。

## 内容

| 目录 | 内容 |
|---|---|
| firmware/ | STM32F103 USB 九通道采集固件、显示程序及第三方许可 |
| sampler/ | XYZ 连续阶梯采样 v1.1.2；等待 3 秒，采样 6 秒 |
| training/ | 多任务训练基线 v02 |
| viewer/ | 实时定位程序 v1.2.1、对应示例权重 |
| docs/ | 增量训练与留出评估实验报告 v14 |

## 运行

Windows，Python 3.10+（含 tkinter）。采样程序使用 Windows 串口 API，不支持直接在 Linux 上连接串口。

```powershell
py -m pip install -r requirements.txt
cd viewer
py -X utf8 viewer.py
```

采样程序在 sampler 目录执行 `py -X utf8 sampler.pyw`。连接运动设备前，按 sampler/README.md 核对中心、表面高度和安全抬升参数；示例坐标不能直接当作另一台设备的校准值。固件构建方法见 firmware/README.md。

## 复现范围

- 示例权重来自定位程序 v1.2.1 原包，是早期增量模型；不是报告 v14 中的 v11/v13 最终模型。
- 训练基线为 v02；报告中提到的 v03/v10/v11/v12/v13 脚本及完整实测数据目前未随本包发布，不能据此完整复现报告中的全部结果。
- sampler/plans 中的 CSV 是运动计划，不是实测传感器数据。训练输入格式及文件要求见 training/train_multitask_v02.py。
- depth_mm 是平台相对参考面的下压位移，不是力、压强，也不一定等于硅胶局部形变。静态验证精度不能直接作为手指滑动时的精度。
- 软件版本沿用原编号；上传整理不表示模型或算法升级。

## 许可

第三方固件驱动保留原版权声明，相关许可见 firmware/licenses/。本项目自编代码尚未选择开源许可证；公开可见不等于授予任意复用许可。

## 隐私

此目录由明确选择的源码和文档组成，不包含工作区配置、传输凭证、文献数据库、连接日志或原始对话。文档中的个人本机路径已替换为相对路径，启动脚本不再引用作者的 Python 环境。
