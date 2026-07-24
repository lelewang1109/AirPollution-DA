# 前端运行说明

本目录是软件的 Vite 前端，包含总览、数据分析、模型评估、预测分析和空间分布五个模块。

## 运行

需要 Node.js 20.19+ 或 22.12+：

```bash
npm install
npm run dev
```

生产构建：

```bash
npm run build
```

## 精简后的数据关系

前端只保留页面源码，不再维护重复的 `public/` 数据。`vite.config.js` 将后端最终结果目录配置为静态资源目录：

```text
前端/src/main.js
  └─ /data、/visualizations
       └─ 后端/results/frontend/
```

因此，重新运行后端预测或图表脚本后，刷新前端即可读取新结果。

## 源码

```text
前端/
├── index.html
├── src/main.js
├── src/style.css
├── vite.config.js
├── package.json
└── package-lock.json
```

地图使用 Mapbox GL JS，预测折线图使用 Chart.js，预生成分析图使用 Plotly。Mapbox 公共访问令牌位于 `src/main.js` 的 `MAPBOX_TOKEN` 常量中。
