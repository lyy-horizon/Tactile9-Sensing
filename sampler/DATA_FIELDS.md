# v1.1.2 数据字段说明

CSV 为 UTF-8 BOM、逗号分隔。位移单位 mm；电脑时间单位 s；板端时间单位 ms；九路数值为 ADC 原始计数 0～4095，不是牛顿。

## raw.csv

| 字段 | 定义 |
|---|---|
| session_id | 会话目录名，跨表会话键 |
| trial_id | 同 XY 的一轮阶梯；卸载重压开始新编号；起始参考为 0 |
| point_id | repeats 展开后的保持段编号；baseline 为 0 |
| frame_seq | STM32 原始 uint32 帧序号，不重新编号 |
| pc_receive_timestamp | 电脑解析完整有效帧时的单调时间减会话原点；不是 ADC 时间 |
| stm32_t_ms | 原协议 t_ms。所存固件在九路依次扫描前取 HAL_GetTick，独立板端时钟 |
| s1～s9 | 原九路 ADC 值，保持协议顺序 |
| phase | 下表阶段，按电脑接收时刻分配 |
| label_valid | 1 为允许使用名义深度的保持段；0 时 nominal_depth_mm 为空 |
| nominal_depth_mm | 有效保持段的计划几何深度；不是实测深度、接触状态或力 |
| planned_depth_mm | 当前关联计划行的保持目标；移动时也可能存在，不能当标签 |
| target_x_mm / target_y_mm / target_z_mm | 当前阶段目标绝对 XYZ；不是实时位置，无目标时为空 |
| target_depth_mm | 局部表面高度−当前目标 Z；抬到表面上方时为负数 |
| reported_x_mm / reported_y_mm / reported_z_mm | 该阶段确认后的 M114 坐标，运动段留空；不是每帧的独立位置测量 |
| seq_delta | 与上一收到帧的序号差，按 uint32 回绕；首帧为空 |
| device_dt_ms | 与上一收到帧的板端时间差，按 uint32 回绕；首帧为空 |
| frame_quality | first_frame、valid、sequence_gap_or_reset、device_timing_gap_or_reset、host_timing_gap |

| phase | 含义 | 标签 |
|---|---|---|
| baseline | 首次运动前约 3 s 背景 | 无效 |
| positioning | Z=25 时横移 | 无效 |
| loading | 下压和等待 G1/M400/M114 确认 | 无效 |
| settling | 确认后的 3 s 停稳 | 无效 |
| holding | 随后的 6 s 保持 | 有效；异常帧无效；静态表面上方参考不赋深度 |
| transition | 保持结束至下一阶段，包括汇总落盘 | 无效 |
| unloading | 升到 20/25/41 及等待确认 | 无效 |
| recovery | 卸载后约 3 s 恢复 | 无效 |
| error / finished | 异常/结束边界，可能无帧 | 无效 |

阶段和标签以电脑接收时刻为依据，3 s 等待不能消除所有 USB 堆积、调度与材料回弹影响。设备时间与电脑时间无共同零点，不直接相减，也不按指令速度给运动帧插值造标签。

跳号/计时异常帧保留并标记，不插值补帧。保持段质量失败会停止后续点；其他阶段的跳号也保留并由检查器指出。原固件 seq 按采集循环递增，USB 忙时可能未发该帧，跳号不一定是电脑丢帧。

## motion_events.csv

| 字段 | 定义 |
|---|---|
| session_id / trial_id / point_id / phase | 所属会话和当时阶段 |
| event_id | 事件入队顺序；跨线程分析结合 pc_timestamp 排序 |
| pc_timestamp | 与 raw.csv 相同单调时钟、相同会话原点 |
| event | 事件名，见下文 |
| command_id | 连接内指令编号，同一发送/逐行应答共享；非指令事件为空 |
| command | 原始指令文本，如 G1、M400、M114 |
| response | 原始逐行回复或异常/结束原因 |
| target_* / target_depth_mm / planned_depth_mm | 与 raw.csv 同义 |
| reported_* | 从本次回复解析的位置或确认的位置 |
| label_valid / nominal_depth_mm | 当时阶段标签，不能用于给运动段插值 |

command_send 时间取串口 write 调用前，是电脑提交时刻；reply_receive 是逐行完整应答的解析时刻。通过 command_id 匹配发送/回复，它们均不代表线路上的精确传输时刻。

事件：command_send、reply_receive、command_ack、planner_drained（M400 的 ok）、motion_complete（之后 M114 完整且目标误差≤0.03 mm）、stationary_confirmed（不移动记录的确认）、phase_change、command_error、emergency、run_error、retract_skipped、session_end。

**G1 command_ack 不表示到位。** motion_complete 表示固件确认链完成；开环坐标不能排除失步、触头变形。trial 的加载/保持固定 XY；横移前的卸载属于下一计划段的准备过程。

## points.csv / hold_samples.csv

points.csv 保留原列：point_id、x_mm/y_mm/z_mm（确认返回坐标）、dx_mm/dy_mm、depth_mm（计划名义深度）、quality、frames、first_seq、last_seq、s1_mean～s9_mean、s1_std～s9_std、surface_z_mm、source_line、repeat_index。std 是总体标准差 statistics.pstdev。

统计帧与 raw.csv 中同 point_id 的 holding 帧一致；取消/异常保持段保留部分帧，quality 不为 valid，不能只看 depth_mm 就拿去训练。

hold_samples.csv 保留旧 raw.csv 格式。旧 host_time 是本地日期时间；host_monotonic_s 是同一单调时钟的绝对值，与新表对齐要减 session.json 的 host_monotonic_origin_s。不要用旧 host_time 计算阶段间隔。

推荐训练筛选：会话 outcome=completed 且 raw_complete=true；points.csv 的 quality=valid；raw.csv 的 phase=holding、label_valid=1 且 frame_quality 合格。同一 XY 的全部深度、trial 和重复归入同一训练/验证集合，避免泄漏。

## session.json / resolved_plan.csv

session.json 保存 app_version、session_id、session_start_datetime（带本机时区）、host_monotonic_origin_s、校准、中心、安全高度、端口、固件 M115 回复、坐标基准来源、计划快照、时长、时间/标签/到位语义、outcome、finished_at、raw_frames_written、sequence_issues、logger_error、pending_records、raw_complete。

outcome 包括 completed、stopped、error:...、cleanup_error:...、logging_error:...；异常终止可能仍为 running。raw_complete 只说明日志排空，不代表序号无缺帧或物理到位已验证。

resolved_plan.csv 保存实际验证后的 point_id、dx/dy、depth、目标 X/Y/Z、surface_z。CSV 计划还带 source_line、repeat_index、settle_s=3、duration_s=6。固定 Y 模式统一时长也在 session.json 中。

数据中没有实时编码器深度、绝对受力、每路精确 ADC 时刻、运动段可靠深度或 MCU/电脑硬件同步。label_valid=1 仅说明流程满足固件确认后停稳 3 s，再进入名义深度保持段。
