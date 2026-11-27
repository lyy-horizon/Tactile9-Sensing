# Tactile9 Locator v1.2.4

在仓库根目录安装 requirements.txt 后运行 `python viewer/viewer.py`，选择 STM32 串口。上位机读取九路 ADC，平滑并检测接触，使用全量 v13 模型估计 XY 和名义下压位移。字符轨迹保存在 viewer/data/letters。手写识别由用户点击触发，向配置的外部服务发送字符图像。可在界面输入凭证或配置 DEEPSEEK_API_KEY 环境变量。早期 augmented_seed44.pt 用于历史对照测试。运行 `python -m unittest discover -s viewer` 可离线检查推理与轨迹处理。
