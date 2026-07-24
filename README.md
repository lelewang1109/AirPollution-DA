# 面向多源空气污染数据对齐的 PM2.5 偏差预测可视分析软件

本目录是可直接交付的精简版工程，包含最终前端、离线后端、训练模型和展示结果。前端不再保存结果副本，而是直接使用 `后端/results/frontend/` 中的唯一一份数据与图表。

## 克隆说明

模型文件使用 Git LFS 管理。首次克隆前请安装 Git LFS，并执行：

```bash
git lfs install
git clone <仓库地址>
```

## 快速运行前端

```bash
cd 前端
npm install
npm run dev
```

浏览器打开终端显示的地址（通常为 `http://localhost:5173/`）。生产构建使用 `npm run build`。

## 最终流程

```text
原始卫星/站点数据
  → 数据预处理与时空对齐
  → 后端/data/model_input.csv
  → 模型训练（后端/models）
  → 批量预测（后端/results/frontend/data/final_predictions.csv）
  → 图表生成（后端/results/frontend/visualizations）
  → Vite 前端展示
```

已有模型和结果均已放入对应目录。通常只需运行前端；需要重算预测或图表时，请按 `后端/README.md` 操作。

## 目录

```text
.
├── 前端/                       # Vite 页面源码
├── 后端/
│   ├── src/                    # 数据、训练、预测和图表脚本
│   ├── config/                 # 上海边界与站点配置
│   ├── data/model_input.csv    # 最终模型输入
│   ├── models/                 # 最终标准化器和五个模型文件
│   └── results/
│       ├── frontend/           # 前端直接加载的最终结果
│       ├── metrics/            # 统计与评估指标
│       └── training_evaluation/# 训练/验证/测试结果图
└── README.md
```

## 软件著作权名称

推荐全称：

> 面向多源空气污染数据对齐的 PM2.5 偏差预测可视分析软件

这个名称同时体现了多源数据对齐、偏差预测和可视分析三项核心能力，适合与界面、说明文档及申请材料统一使用。
