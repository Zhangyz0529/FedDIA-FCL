# 文件用途与运行范围

|目录|内容|
|---|---|
|snapshots/|历史模型/训练快照的公开路径清理副本，包括确认性、资源敏感性与固定曝光|
|data_preparation/|CIC、USTC观察会话/窗口构建、分组划分、冻结导出|
|scripts/train/|H/M4冻结数据运行入口；其他方法保留原始调度代码|
|scripts/prepare_data/|可移植重建与冻结人口导出入口|
|scripts/plot/|本地已有框架图、旧完整图组与12月10日样式代码|
|jnsm/reproduce.py|不依赖服务器路径的CSV复算及4幅汇总图生成|
|jnsm/confirmatory/|306运行、98配对、冻结计划、执行前修订和统计代码|
|jnsm/resource_sensitivity/|120次资源敏感性，含15前缀/105续训关系|
|jnsm/fixed_exposure/|40配置，30新增续训、10复用，及复用证明|
|jnsm/controls/、server/|组件/缓存控制、GPU板级测量程序及记录|
|jnsm/diagnostics/|B/C统计输入与完整双输入Friday按日联合变化分别记录|
|metadata/|93/306/120/40执行绑定及公开副本hash|
|results/original_93/|原始93运行、1674告警点等紧凑CSV|
|third_party/|上游获取与许可边界，不含未获明确再分发依据的vendor树|

未附最新BE外部工程的实际绘图源码，不将本地历史脚本改称最新BE成品。源码足以检查实现，但原始输入、部分上游组件和历史执行工作目录仍需自行取得。路径占位需显式配置，非自动一键恢复。
