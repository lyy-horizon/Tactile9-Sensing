## v1.2.1 绘图更新

轨迹只绘制实心圆点，不连接相邻坐标。默认点直径 0.8 mm，最小显示直径 6 像素；可在笔头直径框调整。相邻点自然重叠，距离较远时保留空隙。模型、采集与记录逻辑不变。

# Tactile9 Locator v1.2.1

新版独立目录，接续本项目 v1.1.2 版本号。复用原 viewer.py 的 Win32 串口、帧解析、传感器布局，原程序保存为 viewer_legacy.py。本程序仅连接 STM32，不连接/控制打印机，不修改固件，不训练模型。

## 默认模型已确认

用户确认选用 augmented_seed44.pt，来自 multitask_v03/run_20261117_211048_734670。验证集 XY 平均误差 1.507 mm，深度 MAE 0.246 mm；这是既有验证结果，不是实时运动精度。模型内部版本 multitask_v02，网络 9→64→32→3，ReLU，输出 dx_mm/dy_mm/depth_mm。

检查发现 predict_v01.py 和 predict_v02.py 都指向旧 tactile_mlp_v01.pt（双输出），不可用于本模型。今日 TCN 实验的 mlp_mean_fold* 为折内评估模型，本版没有擅自选用。train_multitask_v03.py 明确复用 v02 的 make_model/predict_raw；本包 offline_predict.py 原样提取这两个函数，测试比较 AST 确认一致。

加载时使用 weights_only=True，检查版本、特征顺序、目标顺序、参数形状、有限性、正尺度与网络权重形状。旧双输出/TCN checkpoint 明确拒绝，不猜测。模型只在后台加载一次，CPU 推理，torch 单线程。

## 启动

进入本仓库的 viewer 目录，双击 START_VIEWER.cmd；启动脚本使用 py 命令。

```powershell
cd ".\viewer"
py -X utf8 viewer.py
```

依赖：Windows、Python 3.10+（含 Tkinter）、numpy、torch。使用别的 Python 时：

```powershell
py -m pip install -r requirements.txt
py -X utf8 viewer.py
```

原独立采集程序可用 START_VIEWER_LEGACY.cmd 打开。两者不能同时占用 STM32 串口；也请断开采样平台软件的传感器串口。

## 使用步骤

1. 等待模型加载完成，选择 STM32 COM 端口，点击连接。启动本身不打开串口。
2. 左侧九路分别显示原始值与平均值，3×3 排列沿用原 GRID，不改变输入 S1～S9 顺序。
3. 默认平均 5 帧，先比较 3、5、10 帧。每帧更新一次完整滑动窗口，未满不预测；切换时清空窗口并重新接触确认，开始新轨迹段。
4. 按压后超过原信号门槛连续 3 帧才进入接触中。低于原门槛立即停止绘制并显示释放中；低于 0.7 倍门槛连续 3 帧变为未接触。重新满足进入条件时新建轨迹段。滞回不降低模型本身的门槛。
5. X/Y 图轴等比例；虚线方框 ±9.6 mm，视图 ±12 mm。预测坐标不硬裁剪，超出视图仍保留 CSV。笔头直径参数 0 为默认圆点，正值按 mm 转换为圆点直径；仅为显示，不是接触面积或预测修正。
6. 开始记录生成独立 data/live_日期时间 文件夹。停止记录会排空写盘队列。保存轨迹 CSV 导出当前未清空的所有有效预测点；清空只影响显示/轨迹导出，不删除正在记录的 CSV。
7. 松开、切换窗口、数据不连续、清空或重连后均不跨段连线。画布只渲染最近 5000 个点以控制绘图开销；导出仍保留当前轨迹的全部点。

## 预处理严格一致

九路分别滑动平均 → 减 checkpoint.baseline → any(delta > signal_threshold) → (delta−input_mean)/input_scale → 原 MLP → prediction×target_scale+target_mean。不重新估算任何参数，不改变顺序，不截断负的基线差。不使用未知真实深度作在线筛选条件。

额外接触状态机用 max(delta/threshold) 作比较，但有效预测仍调用原 predict_raw。释放中不预测、不添加坐标。深度是训练中的平台名义下压量，不是实际力值，也不能保证是手指的局部压入深度。

## 输出

- raw.csv：原格式 pc_time,seq,t_ms,s1～s9，不破坏原分析格式。
- predictions.csv：pc_time,pc_monotonic_s,seq,t_ms,s1_raw～s9_raw,s1_avg～s9_avg,contact_state,pred_x_mm,pred_y_mm,pred_depth_mm,window_size,segment_id,prediction_status。未满窗口均值为空，无有效预测时坐标为空。
- metadata.json：模型来源、SHA256、CPU、状态机参数及时钟说明。
- recording_status.json：正常停止后记录是否成功完成；缺失表示未正常完成关闭。
- 轨迹导出：仅有效接触预测行，segment_id 区分不同笔画和连接会话。

pc_time 是主机接收日期时间；pc_monotonic_s 是主机单调接收时间；t_ms 为原板端计时，二者未硬件同步。FPS 由最近 100 个有效帧的接收时间测量，不假定 50 FPS。窗口平均额外群延迟约 (N−1)/(2×FPS)，不包括 USB、推理和刷新延迟。

## 稳定性与限制

独立串口接收线程、有界输入队列、平均/推理处理线程、记录写盘线程、GUI 队列；Tk 主线程不推理、不串口读取、不批量写盘。约每秒 flush/fsync。推理积压超过 0.5 秒、队列满、串口停更超过 1 秒或串口错误会停采并提示；异常帧/序号或时间不连续会清空平均和接触状态。重复序号不用于推理。异常字节无法作为九路有效 ADC 保存；界面会显示异常提示。

原始采集格式保留，但不保证 USB 之前固件未漏发。发生硬件断电、磁盘错误或队列过载时数据可能不完整，不能把报错会话视为完整记录。先做短时间记录和导出检查，再长时间操作。

训练输入来自静态保持均值，3/5/10 帧短平均及移动过程存在分布差异；没有重新训练。请先用同一探头在已知位置验证，再尝试手指。手指面积、按压方式和硅胶回弹可能导致偏差；信号门槛不保证定位准确。建议先验证未接触、固定中心、左右移动、松开重按，再检查 CSV 是否分段。

## 离线测试（无真实设备）

```powershell
py -X utf8 -m unittest discover -v
```

测试含平均值、checkpoint 兼容性、原离线函数及结果一致性、接触滞回、释放分段、等比例坐标映射、串口异常和停更。尚未连接真实 STM32 验证实时轨迹精度。
