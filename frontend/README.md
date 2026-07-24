# Frontend

The Vite frontend provides five modules: Overview, Data Analysis, Model Evaluation, Prediction Analysis, and Spatial Distribution.

## Run

Node.js 20.19+ or 22.12+ is required.

```bash
npm install
npm run dev
```

Production build:

```bash
npm run build
```

## Data flow

The frontend contains only application source and does not maintain a duplicate `public/` result directory. `vite.config.js` serves the backend's generated output as static assets:

```text
frontend/src/main.js
  └─ /data and /visualizations
       └─ backend/results/frontend/
```

After rerunning the backend prediction or visualization scripts, refresh the page to load the updated results.

## Source layout

```text
frontend/
├── index.html
├── src/
│   ├── main.js
│   └── style.css
├── package.json
└── vite.config.js
```

The map uses Mapbox GL JS, the prediction chart uses Chart.js, and the pre-generated analysis charts use Plotly. The public Mapbox access token is stored in the `MAPBOX_TOKEN` constant in `src/main.js`.
