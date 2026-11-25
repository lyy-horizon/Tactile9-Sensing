# 九路触觉阵列：STM32F103 USB 采集程序

历史调试记录（2026-11-08，非当前状态）：已烧录到用户的 STM32，并通过 CubeProgrammer 下载校验。通过 SWD 读到固件诊断区：错误码 0，已完成 4573 次扫描，九路原始值为 2、3、3、2、3、3、3、3、4。Windows 已将开发板识别为 COM8（0483:5740，usbser.inf）。自动启动的显示程序打开串口时出现 WinError 5 拒绝访问，连续 USB 上传速率与按压响应仍待实测。可由用户双击 START_VIEWER.cmd 在普通桌面环境启动；若仍拒绝访问，需检查是否有其他程序占用端口。

后续实验已经完成九路串口采集。上述拒绝访问是早期调试记录。发布包只包含源码，build/ 下的烧录文件需运行构建脚本生成。

## 电脑实时显示

双击 `START_VIEWER.cmd`，或在本目录执行 `py viewer.py`。需要 Windows 和带 Tkinter 的 Python 3，无需安装额外 Python 库。

1. 用支持数据传输的线连接 STM32 板上的 Type-C 接口与电脑。ST-LINK 的 USB 连接只用于烧录。
2. 点击“刷新端口”，选择开发板的 COM 端口，点击“连接”。
3. 窗口显示九路 ADC 数字、估算电压和最近 10 秒曲线；“曲线自动缩放”可放大空载附近的小变化。
4. 点击“开始记录 CSV”，文件保存在程序旁的 `data` 文件夹；再次点击停止。文件含电脑时间、帧序号、板上毫秒时间和九路原始值。
5. 数据停止超过 2 秒会明确提示停更。序号缺口表示没有收到的采样序号，不直接等同于 USB 丢包。

阵列显示按已有编号排列：第一行 S7/S4/S1，第二行 S8/S5/S2，第三行 S9/S6/S3。实物方向需逐点按压核对，必要时修改 `viewer.py` 的 `GRID`。

`py test_viewer.py` 使用测试数据检查分包处理、范围校验、序号缺口、CSV 记录及停更提示；不连接硬件，也不证明真实 USB 上传成功。当前这些检查通过。

Windows 串口配置参考：[Microsoft BuildCommDCBW](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-buildcommdcbw)。

## 硬件与数据

- 适用：STM32F103C8T6 / CBT6、8 MHz 外部晶振、20 KB SRAM 的 Blue Pill 类开发板。
- 固件限制在 64 KB Flash 内，兼容此前 C8T6 工程的容量。
- 目标为每秒 50 组数据。每路切换后丢弃一次采样，再对四次 ADC 结果求平均；九路按顺序采集，非同时采样。
- 数据为 12 位 ADC 原始读数，范围 0～4095，不是牛顿或帕斯卡。
- USB 使用 PA11/PA12，SWD 使用 PA13/PA14；采集引脚为 PA0～PA7、PB0。
- 使用开发板自带的 USB D+ 上拉。上电时会将 PA12 拉低 100 ms 以重新枚举。
- PC13 作为运行指示，正常时每 500 ms 翻转一次；报错时快速翻转。部分板的 LED 硬件可能不同。

| 传感器编号 | 引脚 | ADC 通道 |
|---|---|---|
| 1 | PB0 | 8 |
| 2 | PA7 | 7 |
| 3 | PA6 | 6 |
| 4 | PA5 | 5 |
| 5 | PA4 | 4 |
| 6 | PA3 | 3 |
| 7 | PA2 | 2 |
| 8 | PA1 | 1 |
| 9 | PA0 | 0 |

以上编号将用户所说的“正好相反”解释为九路完全倒序。烧录后应逐个按压确认实际空间编号；需要时只调整 `Src/main.c` 中的 `adc_channels`。

每颗电阻式传感器一端接 3.3 V，另一端与对应 ADC 引脚、该路分压电阻相连；电阻另一端接 GND。输入电压不得超过 ADC 供电范围。九路供电和地可以共用，九路采样点必须独立。

## 文件与烧录

- `build/tactile9_usb.hex`：用于 STM32CubeProgrammer 的烧录文件，自带地址。
- `build/tactile9_usb.bin`：原始二进制，起始地址为 `0x08000000`。
- `build/tactile9_usb.elf`：带调试信息的 ELF。
- `build/build_report.json`：编译器、大小、SHA-256、启动向量和实物验证状态。
- `Src/`、`Inc/`、`vendor/`、`linker.ld`：可重建源码及所用驱动。

烧录前先备份当前程序。用户截图报告 Flash 为 128 KB，可在连接状态下从 `0x08000000` 读取 `0x20000` 字节，另存为二进制备份。备份是原有程序，不包含选项字节；本流程不修改选项字节或读保护。

在 STM32CubeProgrammer 的下载页面选择 HEX 文件，勾选烧录后校验，执行下载；成功后复位运行。只进行新程序所需的页擦除，不执行整片擦除。BOOT0 保持 0。

ST-LINK 负责烧录。USB 数据通过开发板的 Type-C 数据线送到电脑，普通 ST-LINK/V2 本身不提供该虚拟串口。若使用开发板 Type-C 供电，ST-LINK 只接 SWDIO、SWCLK、GND。

## 读取与记录

固件枚举名称为 `Tactile9 USB ADC`，沿用 ST CDC 示例的测试 VID/PID `0483:5740`。这一标识只用于该实验原型，不表示已获得商业产品 USB 标识授权。

数据格式：

```text
seq,t_ms,s1,s2,s3,s4,s5,s6,s7,s8,s9
```

`seq` 为采样序号，`t_ms` 为本次扫描开始的上电毫秒数。串口需要打开 DTR；固件不会在串口关闭时积压数据，因此序号可能跳过未发送的帧。首次打开串口会发送表头。

用 Windows PowerShell 在本目录运行（把 COM5 换成实际端口）：

```powershell
.\read_data.ps1 -Port COM5
```

脚本使用 Windows 自带的串口功能，不依赖 pyserial；以 115200、8N1 打开端口并启用 DTR。CSV 保存到本目录 `data/`，控制台每 10 帧显示一次九路读数。已有文件不会被覆盖。按 Ctrl+C 停止并关闭端口。

若 Windows 的脚本执行策略禁止该脚本，不要更改系统安全策略，可以改用已有串口终端查看数据，并启用 DTR。

建议先记录空载读数，再依次轻按 1～9 号位置，确认每个位置对应的主要响应通道。硅胶会导致相邻通道一起响应，不能仅据邻路变化判定接线错误。

## 重建

在此目录执行：

```powershell
py build.py
```

默认使用 `C:\Program Files\LLVM\bin` 的 Clang / LLD / llvm-objcopy；可通过 `--llvm` 指定另一个安装目录。无需联网。构建脚本使用四个编译进程并行处理源码，链接时检查 64 KB Flash / 20 KB SRAM 上限，验证启动地址并生成 HEX、BIN、ELF。

驱动来自本机官方 STM32Cube_FW_F1_V1.8.7。USB 底层与描述符以 STM3210E_EVAL CDC_Standalone 为起点，已移除评估板的 PB14 USB 控制，修改为 Blue Pill 的固定上拉方式；产品字符串已改为实验名称。第三方许可与版权保留在各文件及 `licenses/` 中。

## SWD 排障信息

`0x20000000` 起始处是 15 个 32 位诊断字段：magic、version、error、sequence、milliseconds、usb_state，随后九个按传感器编号排列的 ADC 读数。magic 为 `0x39544354`，正常 error 为 0。

错误码：1 外部晶振/PLL；2 系统时钟切换；3 USB/ADC 分频；10 ADC 初始化；11 ADC 校准；12 ADC 通道配置；13 ADC 启动；14 ADC 转换超时；15 ADC 停止；20～23 USB 初始化流程；90 HardFault。

官方参考：[STM32F103 数据手册](https://www.st.com/resource/en/datasheet/stm32f103c8.pdf)、[STM32CubeF1](https://github.com/STMicroelectronics/STM32CubeF1)。
