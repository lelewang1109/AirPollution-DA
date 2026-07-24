const MAPBOX_TOKEN = "pk.eyJ1IjoiZGVkZWtha2EiLCJhIjoiY2xpaTdhdjUyMW4yYjNmcWZ1a2NyMzNsOSJ9.oZ7c1bEvyVeNaA2-j9DU6g";

const numericColumns = new Set([
  "lat", "lon", "elevation", "U(m/s)", "V(m/s)", "TEMP(K)", "RH(%)", "PSFC(Pa)",
  "PM2.5_station(ug/m3)", "PM2.5_satellite(ug/m3)",
  "PM2.5_diff(ug/m3)", "pred_ensemble", "pred_xgboost",
  "pred_lightgbm", "pred_random_forest", "pred_deep_learning", "PM2.5"
]);

const modelMeta = {
  pred_ensemble: ["Ensemble", "#4285f4"],
  pred_xgboost: ["XGBoost", "#db4437"],
  pred_lightgbm: ["LightGBM", "#0f9d58"],
  pred_random_forest: ["Random Forest", "#f4a000"],
  pred_deep_learning: ["Deep Learning", "#ab47bc"]
};

let predictionData = [];
let predictionChart;
let map;
let mapLoading = false;

document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initTabs();
  initSidebar();
  initFullscreen();
  initImageModal();
  loadPredictionData();
});

function initNavigation() {
  const items = document.querySelectorAll(".nav-item");
  const sections = document.querySelectorAll(".section");

  items.forEach((item) => {
    item.addEventListener("click", () => {
      const sectionId = item.dataset.section;
      items.forEach((navItem) => navItem.classList.toggle("active", navItem === item));
      sections.forEach((section) => section.classList.toggle("active", section.id === sectionId));

      if (sectionId === "spatial") {
        if (map) {
          requestAnimationFrame(() => map.resize());
        } else {
          loadMap();
        }
      }
    });
  });
}

function initTabs() {
  document.querySelectorAll(".tabs").forEach((tabs) => {
    tabs.addEventListener("click", (event) => {
      const selected = event.target.closest(".tab");
      if (!selected) return;

      const section = tabs.closest(".section");
      section.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab === selected));
      section.querySelectorAll(".tab-content").forEach((content) => {
        content.classList.toggle("active", content.id === `${selected.dataset.tab}-content`);
      });
    });
  });
}

function initSidebar() {
  const sidebar = document.querySelector(".sidebar");
  const content = document.querySelector(".main-content");
  const toggle = document.createElement("button");
  toggle.className = "sidebar-toggle";
  toggle.title = "Collapse sidebar";
  toggle.innerHTML = '<i class="fas fa-chevron-left"></i>';
  sidebar.append(toggle);

  toggle.addEventListener("click", () => {
    const collapsed = sidebar.classList.toggle("collapsed");
    content.classList.toggle("expanded", collapsed);
    toggle.title = collapsed ? "Expand sidebar" : "Collapse sidebar";
    toggle.innerHTML = `<i class="fas fa-chevron-${collapsed ? "right" : "left"}"></i>`;
  });
}

function initFullscreen() {
  document.querySelectorAll(".analysis-card").forEach((card) => {
    const button = document.createElement("button");
    button.className = "fullscreen-button";
    button.title = "View fullscreen";
    button.innerHTML = '<i class="fas fa-expand"></i>';
    card.append(button);

    button.addEventListener("click", async () => {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await card.requestFullscreen();
      }
    });
  });

  document.addEventListener("fullscreenchange", () => {
    document.querySelectorAll(".fullscreen-button").forEach((button) => {
      button.innerHTML = `<i class="fas fa-${document.fullscreenElement ? "compress" : "expand"}"></i>`;
    });
  });
}

function initImageModal() {
  const dialog = document.querySelector("#image-modal");
  const modalImage = dialog.querySelector("img");
  let zoom = 1;

  const setZoom = (value) => {
    zoom = Math.min(3, Math.max(0.5, value));
    modalImage.style.transform = `scale(${zoom})`;
  };

  document.querySelector(".image-button").addEventListener("click", (event) => {
    modalImage.src = event.currentTarget.querySelector("img").src;
    setZoom(1);
    dialog.showModal();
  });

  dialog.querySelector(".modal-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  dialog.querySelector(".modal-controls").addEventListener("click", (event) => {
    const action = event.target.closest("button")?.dataset.zoom;
    if (action === "in") setZoom(zoom + 0.2);
    if (action === "out") setZoom(zoom - 0.2);
    if (action === "reset") setZoom(1);
  });
}

async function loadPredictionData() {
  const status = document.querySelector("#prediction-status");

  try {
    predictionData = parseCsv(await fetchText("/data/final_predictions.csv"));
    const stationIds = [...new Set(predictionData.map((row) => row.id))].sort((a, b) => Number(a) - Number(b));
    const dates = predictionData.map((row) => row.date).filter(Boolean).sort();

    document.querySelector("#station-select").innerHTML = stationIds
      .map((id) => `<option value="${id}">Station ${id}</option>`)
      .join("");

    const startInput = document.querySelector("#start-date");
    const endInput = document.querySelector("#end-date");
    startInput.min = startInput.value = dates[0];
    startInput.max = dates.at(-1);
    endInput.min = dates[0];
    endInput.max = endInput.value = dates.at(-1);

    document.querySelector("#update-chart").addEventListener("click", updatePredictionChart);
    status.textContent = "";
    updatePredictionChart();
  } catch (error) {
    showError(status, `Failed to load prediction data: ${error.message}`);
  }
}

function updatePredictionChart() {
  const stationId = document.querySelector("#station-select").value;
  const startDate = document.querySelector("#start-date").value;
  const endDate = document.querySelector("#end-date").value;
  const selectedModel = document.querySelector("#model-select").value;
  const status = document.querySelector("#prediction-status");

  if (startDate > endDate) {
    showError(status, "The start date cannot be later than the end date.");
    return;
  }

  const rows = predictionData
    .filter((row) => row.id === stationId && row.date >= startDate && row.date <= endDate)
    .sort((a, b) => a.date.localeCompare(b.date));

  if (!rows.length) {
    showError(status, "No data is available for the selected filters.");
    return;
  }

  status.classList.remove("error");
  status.textContent = `Showing ${rows.length.toLocaleString()} records`;

  const datasets = [{
    label: "PM2.5 Difference",
    data: rows.map((row) => row["PM2.5_diff(ug/m3)"]),
    borderColor: "#ff6384",
    backgroundColor: "rgba(255, 99, 132, 0.1)"
  }];

  const modelKeys = selectedModel === "all" ? Object.keys(modelMeta) : [selectedModel];
  modelKeys.forEach((key) => {
    datasets.push({
      label: modelMeta[key][0],
      data: rows.map((row) => row[key]),
      borderColor: modelMeta[key][1],
      backgroundColor: `${modelMeta[key][1]}18`
    });
  });

  datasets.forEach((dataset) => Object.assign(dataset, {
    borderWidth: 1.7,
    pointRadius: 0,
    pointHoverRadius: 3,
    tension: 0.22
  }));

  predictionChart?.destroy();
  predictionChart = new Chart(document.querySelector("#prediction-chart"), {
    type: "line",
    data: { labels: rows.map((row) => row.date), datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        title: { display: true, text: `Station ${stationId} PM2.5 Prediction Comparison` },
        legend: { position: "top", labels: { usePointStyle: true, pointStyle: "circle" } },
        tooltip: {
          callbacks: {
            label: (context) => `${context.dataset.label}: ${Number(context.parsed.y).toFixed(2)} μg/m³`
          }
        }
      },
      scales: {
        x: { title: { display: true, text: "Date" }, ticks: { maxTicksLimit: 14 }, grid: { display: false } },
        y: { title: { display: true, text: "PM2.5 Difference (μg/m³)" } }
      }
    }
  });
}

async function loadMap() {
  if (mapLoading) return;
  mapLoading = true;
  const status = document.querySelector("#map-status");
  status.textContent = "Loading the map and spatial data…";

  try {
    if (!window.mapboxgl) throw new Error("Mapbox GL failed to load");

    mapboxgl.accessToken = MAPBOX_TOKEN;
    map = new mapboxgl.Map({
      container: "map",
      style: "mapbox://styles/mapbox/light-v11",
      center: [121.4737, 31.2304],
      zoom: 9,
      pitch: 45,
      bearing: -17.6,
      antialias: true
    });

    wireMapControls();
    await once(map, "load");

    const [grid, pm25Rows, stations] = await Promise.all([
      fetchJson("/data/generated_grid_with_elevation.json"),
      fetchText("/data/satellite_shanghai_pm25_20181231.csv").then(parseCsv),
      fetchText("/data/station_info_with_elevation.csv").then(parseCsv)
    ]);

    addSpatialLayers(grid, pm25Rows, stations);
    status.textContent = "";
  } catch (error) {
    showError(status, `Failed to load spatial data: ${error.message}`);
    mapLoading = false;
  }
}

function wireMapControls() {
  document.querySelector("#zoom-in").addEventListener("click", () => map.zoomIn());
  document.querySelector("#zoom-out").addEventListener("click", () => map.zoomOut());
  document.querySelector("#reset-view").addEventListener("click", () => {
    map.flyTo({ center: [121.4737, 31.2304], zoom: 9, pitch: 45, bearing: -17.6 });
  });
  document.querySelector("#toggle-3d").addEventListener("click", () => {
    const is3d = map.getPitch() > 0;
    map.easeTo({ pitch: is3d ? 0 : 45, bearing: is3d ? 0 : -17.6 });
  });
}

function addSpatialLayers(grid, pm25Rows, stations) {
  const pm25ByGrid = new Map(pm25Rows.map((row) => [row.id, row["PM2.5"]]));
  const values = [...pm25ByGrid.values()].filter(Number.isFinite);
  const min = Math.min(...values);
  const max = Math.max(...values);

  grid.features.forEach((feature) => {
    const pm25 = pm25ByGrid.get(String(feature.properties.id)) ?? 0;
    feature.properties.pm25 = pm25;
    feature.properties.height = Number(feature.properties.elevation || 0) * 10 + pm25 * 2;
  });

  map.addSource("pm25-grid", { type: "geojson", data: grid });
  map.addLayer({
    id: "pm25-grid",
    type: "fill-extrusion",
    source: "pm25-grid",
    paint: {
      "fill-extrusion-color": [
        "interpolate", ["linear"], ["get", "pm25"],
        min, "#30123b",
        min + (max - min) * 0.25, "#28bbec",
        min + (max - min) * 0.5, "#a2fc3c",
        min + (max - min) * 0.75, "#fb9b06",
        max, "#7a0403"
      ],
      "fill-extrusion-height": ["get", "height"],
      "fill-extrusion-opacity": 0.72
    }
  });

  const stationGeoJson = {
    type: "FeatureCollection",
    features: stations.map((station) => ({
      type: "Feature",
      geometry: { type: "Point", coordinates: [station.lon, station.lat] },
      properties: station
    }))
  };

  map.addSource("stations", { type: "geojson", data: stationGeoJson });
  map.addLayer({
    id: "stations",
    type: "circle",
    source: "stations",
    paint: {
      "circle-radius": 7,
      "circle-color": "#2989d8",
      "circle-stroke-width": 2,
      "circle-stroke-color": "#fff"
    }
  });
  map.addLayer({
    id: "station-labels",
    type: "symbol",
    source: "stations",
    layout: { "text-field": ["get", "station_name"], "text-size": 11, "text-offset": [0, 1.3] },
    paint: { "text-color": "#263238", "text-halo-color": "#fff", "text-halo-width": 1 }
  });

  map.on("click", "stations", (event) => {
    const station = event.features?.[0]?.properties;
    if (!station) return;
    showStation(station);
    map.setPaintProperty("stations", "circle-color", [
      "case", ["==", ["get", "id"], station.id], "#e53935", "#2989d8"
    ]);
  });
  map.on("mouseenter", "stations", () => { map.getCanvas().style.cursor = "pointer"; });
  map.on("mouseleave", "stations", () => { map.getCanvas().style.cursor = ""; });

  document.querySelector("#pm25-legend").innerHTML = `
    <strong>PM2.5 (μg/m³)</strong>
    <div class="legend-gradient"></div>
    <div class="legend-values"><span>${min.toFixed(1)}</span><span>${max.toFixed(1)}</span></div>
  `;
}

function showStation(station) {
  const fields = {
    "station-id": station.id,
    "station-name": station.station_name,
    "station-wind-u": unit(station["U(m/s)"], "m/s"),
    "station-wind-v": unit(station["V(m/s)"], "m/s"),
    "station-temp": unit(station["TEMP(K)"], "K", 1),
    "station-rh": unit(station["RH(%)"], "%", 1),
    "station-psfc": unit(station["PSFC(Pa)"], "Pa", 0),
    "station-pm25-value": unit(station["PM2.5_station(ug/m3)"], "μg/m³"),
    "satellite-pm25": unit(station["PM2.5_satellite(ug/m3)"], "μg/m³"),
    "pm25-diff": unit(station["PM2.5_diff(ug/m3)"], "μg/m³"),
    "pred-ensemble": unit(station.pred_ensemble, "μg/m³"),
    "pred-xgboost": unit(station.pred_xgboost, "μg/m³"),
    "pred-lightgbm": unit(station.pred_lightgbm, "μg/m³"),
    "pred-random-forest": unit(station.pred_random_forest, "μg/m³"),
    "pred-deep-learning": unit(station.pred_deep_learning, "μg/m³")
  };

  Object.entries(fields).forEach(([id, value]) => {
    document.getElementById(id).textContent = value;
  });
}

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines.shift().split(",").map((value) => value.trim());

  return lines.filter(Boolean).map((line) => {
    const values = line.split(",");
    return Object.fromEntries(headers.map((header, index) => {
      const value = values[index]?.trim() ?? "";
      return [header, numericColumns.has(header) ? Number(value) : value];
    }));
  });
}

async function fetchText(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.text();
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}

function once(target, eventName) {
  return new Promise((resolve, reject) => {
    target.once(eventName, resolve);
    target.once("error", (event) => reject(new Error(event.error?.message || "The map service is unavailable")));
  });
}

function unit(value, suffix, precision = 2) {
  const number = Number(value);
  return Number.isFinite(number) ? `${number.toFixed(precision)} ${suffix}` : "-";
}

function showError(element, message) {
  element.classList.add("error");
  element.textContent = message;
}
