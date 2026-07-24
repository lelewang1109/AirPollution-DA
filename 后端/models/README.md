# 最终模型文件

本目录仅保留 `predict.py` 实际加载的模型：

- `scaler.pkl`：特征标准化器
- `xgboost_model.pkl`：XGBoost 基模型
- `lightgbm_model.pkl`：LightGBM 基模型
- `random_forest_model.pkl`：随机森林基模型
- `dl_model.pth`：深度学习基模型参数与结构配置
- `meta_model.pkl`：融合四个基模型结果的岭回归元模型

模型由 `src/train_models.py` 生成，预测入口为 `src/predict.py`。整体模型和重复预测文件未保留，避免与上述唯一模型集产生版本冲突。
