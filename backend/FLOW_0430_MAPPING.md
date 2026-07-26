# `flow_0430` 代码对应关系

本后端以毕业设计源码 `src/flow_0430` 为方法基线。原脚本中的个人电脑和
Google Drive 绝对路径已改为相对于 `backend/` 的路径，重复的模型定义和预处理逻辑
已抽为公共模块。

| 原始脚本 | 当前项目代码 | 职责 |
| --- | --- | --- |
| `1_preprocess_satellite.py` | `src/preprocess_satellite.py` | 卫星 NetCDF 读取、上海边界裁剪与缺失值填补 |
| `2_preprocess_chinavis.py` | `src/preprocess_station.py` | 上海监测站筛选与站点信息合并 |
| `3_alignment.py` | `src/align_data.py` | 站点与周边卫星网格的空间对齐 |
| 中间合并/字段筛选步骤 | `src/merge_aligned_csv.py`、`src/select_model_columns.py` | 生成统一模型输入 |
| `4_model.py` | `src/train_models.py`、`src/model_architecture.py` | 四个基模型训练、Ridge 融合与评估 |
| `5_predict.py` | `src/predict.py` | 加载训练产物并批量预测 |
| `6_pic*.py`、`pic_0528-*.py` | `src/generate_visualizations.py` | 生成前端使用的统计图表 |

训练和预测共同使用 `src/model_config.py` 与 `src/model_preprocessing.py`。模型目录中的
`model_manifest.json` 固化特征顺序、目标字段、基模型顺序和数据切分方式，以避免模型
文件和代码更新后发生不易察觉的不兼容。

算法层面保留参考流程：使用气象、气压、卫星 PM2.5 和海拔共 7 个特征，分别训练
XGBoost、LightGBM、随机森林和残差全连接网络，再以 Ridge 回归融合四组预测结果。
