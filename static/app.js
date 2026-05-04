const form = document.getElementById("processForm");
const imageInput = document.getElementById("imageInput");
const dropzone = document.getElementById("dropzone");
const fileName = document.getElementById("fileName");
const loading = document.getElementById("loading");
const statusTitle = document.getElementById("statusTitle");
const statusText = document.getElementById("statusText");

const dashboard = document.getElementById("dashboard");
const results = document.getElementById("results");
const inspector = document.getElementById("inspector");
const downloads = document.getElementById("downloads");
const metricStrip = document.getElementById("metricStrip");
const lossChart = document.getElementById("lossChart");
const resultGrid = document.getElementById("resultGrid");
const inspectTabs = document.getElementById("inspectTabs");
const inspectorLayout = document.getElementById("inspectorLayout");
const downloadGrid = document.getElementById("downloadGrid");

let latestPayload = null;
let activeInspectorKey = "daqc";

const rangeBindings = [
  ["colours", "coloursValue", value => value],
  ["max_side", "maxSideValue", value => `${value} px`],
  ["palette_rounds", "paletteRoundsValue", value => value],
  ["diffusion_strength", "diffusionStrengthValue", value => Number(value).toFixed(2)],
  ["edge_guard", "edgeGuardValue", value => Number(value).toFixed(2)],
  ["blue_noise", "blueNoiseValue", value => Number(value).toFixed(2)],
  ["residual_compensation", "residualValue", value => Number(value).toFixed(2)]
];

for (const [name, targetId, formatter] of rangeBindings) {
  const input = form.elements[name];
  const target = document.getElementById(targetId);
  const update = () => {
    target.textContent = formatter(input.value);
  };
  input.addEventListener("input", update);
  update();
}

dropzone.addEventListener("dragover", event => {
  event.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", event => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
  if (event.dataTransfer.files.length > 0) {
    imageInput.files = event.dataTransfer.files;
    updateFileName();
  }
});

imageInput.addEventListener("change", updateFileName);

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!imageInput.files.length) {
    setStatus("Image required", "Please choose an image before running the comparison.");
    return;
  }

  loading.classList.remove("hidden");
  setStatus("Processing", "Generating quantized, dithered, and DAQC outputs.");

  try {
    const formData = new FormData(form);
    const response = await fetch("/api/process", {
      method: "POST",
      body: formData
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Processing failed.");
    }
    latestPayload = payload;
    activeInspectorKey = "daqc";
    renderPayload(payload);
    setStatus("Results ready", `Processed ${payload.size.width} x ${payload.size.height}px image with ${payload.params.colours} target colours.`);
    document.getElementById("dashboard").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    setStatus("Processing failed", error.message);
  } finally {
    loading.classList.add("hidden");
  }
});

function updateFileName() {
  if (imageInput.files.length) {
    fileName.textContent = imageInput.files[0].name;
  } else {
    fileName.textContent = "PNG, JPG, WEBP, or BMP up to 200MB";
  }
}

function setStatus(title, text) {
  statusTitle.textContent = title;
  statusText.textContent = text;
}

function renderPayload(payload) {
  for (const section of [dashboard, results, inspector, downloads]) {
    section.classList.remove("hidden");
  }
  renderMetricStrip(payload);
  renderLossChart(payload.methods);
  renderResults(payload.methods);
  renderInspector(payload.methods);
  renderDownloads(payload);
}

function renderMetricStrip(payload) {
  const summary = payload.summary;
  metricStrip.innerHTML = [
    metricCard("DAQC loss", fixed(summary.daqc_loss, 3), "Lower is better"),
    metricCard("Best baseline", fixed(summary.best_baseline_loss, 3), summary.best_baseline_name),
    metricCard("Gain vs dithering", signed(summary.gain_vs_dither), "Compared with Floyd-Steinberg"),
    metricCard("Gain vs best baseline", signed(summary.gain_vs_best), "Positive means DAQC wins"),
    metricCard("DAQC SSIM", fixed(summary.daqc_ssim, 4), "Higher is better")
  ].join("");
}

function metricCard(label, value, note) {
  return `
    <article class="metric-card">
      <span>${escapeHtml(label)}</span>
      <strong>${escapeHtml(value)}</strong>
      <small>${escapeHtml(note)}</small>
    </article>
  `;
}

function renderLossChart(methods) {
  const rows = methods.filter(method => method.metrics);
  const maxLoss = Math.max(...rows.map(method => method.metrics.perceptual_loss));
  lossChart.innerHTML = rows.map(method => {
    const percent = Math.max(4, (method.metrics.perceptual_loss / maxLoss) * 100);
    const className = method.key === "daqc" ? "bar-fill" : "bar-fill baseline";
    return `
      <div class="bar-row">
        <div class="bar-label">${escapeHtml(method.title)}</div>
        <div class="bar-track"><div class="${className}" style="width:${percent}%"></div></div>
        <div class="bar-value">${fixed(method.metrics.perceptual_loss, 3)}</div>
      </div>
    `;
  }).join("");
}

function renderResults(methods) {
  resultGrid.innerHTML = methods.map(method => `
    <article class="result-card">
      <img class="result-image" src="${imageSrc(method)}" alt="${escapeHtml(method.title)} output">
      <div class="result-body">
        <div class="result-top">
          <span class="method-number">${escapeHtml(method.number)}</span>
          <span class="pill">${escapeHtml(method.badge)}</span>
        </div>
        <h2>${escapeHtml(method.title)}</h2>
        <p>${escapeHtml(method.short)}</p>
        ${metricsHtml(method)}
        ${paletteHtml(method)}
        ${method.key === "original" ? "" : downloadButtonHtml(method)}
      </div>
    </article>
  `).join("");
  attachDownloadButtons();
}

function renderInspector(methods) {
  inspectTabs.innerHTML = methods.map(method => `
    <button class="inspect-tab ${method.key === activeInspectorKey ? "active" : ""}" type="button" data-key="${method.key}">
      ${escapeHtml(method.number)} ${escapeHtml(method.title)}
    </button>
  `).join("");

  for (const button of inspectTabs.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      activeInspectorKey = button.dataset.key;
      renderInspector(methods);
    });
  }

  const method = methods.find(item => item.key === activeInspectorKey) || methods[0];
  inspectorLayout.innerHTML = `
    <img src="${imageSrc(method)}" alt="${escapeHtml(method.title)} large preview">
    <div class="inspector-side">
      <div class="method-card ${method.key}">
        <div class="method-top">
          <span class="method-number">${escapeHtml(method.number)}</span>
          <span class="pill">${escapeHtml(method.badge)}</span>
        </div>
        <h2>${escapeHtml(method.title)}</h2>
        <h3>${escapeHtml(method.short)}</h3>
        <p>${escapeHtml(method.detail)}</p>
      </div>
      ${metricsHtml(method)}
      ${paletteHtml(method)}
      ${method.key === "original" ? "" : downloadButtonHtml(method)}
    </div>
  `;
  attachDownloadButtons();
}

function renderDownloads(payload) {
  const methods = payload.methods.filter(method => method.key !== "original");
  downloadGrid.innerHTML = methods.map(method => `
    <article class="download-card">
      <div class="download-top">
        <span class="method-number">${escapeHtml(method.number)}</span>
        <span class="pill">${escapeHtml(method.badge)}</span>
      </div>
      <h2>${escapeHtml(method.title)}</h2>
      <p>${escapeHtml(method.short)}</p>
      ${downloadButtonHtml(method)}
    </article>
  `).join("") + `
    <article class="download-card">
      <div class="download-top">
        <span class="method-number">ZIP</span>
        <span class="pill">All outputs</span>
      </div>
      <h2>Complete Export</h2>
      <p>Downloads colour quantized, normal dithering, and DAQC output together.</p>
      <button class="button primary full" type="button" data-zip-download>Download ZIP</button>
    </article>
  `;
  attachDownloadButtons();
  const zipButton = downloadGrid.querySelector("[data-zip-download]");
  zipButton.addEventListener("click", () => {
    downloadBase64(payload.zip.filename, payload.zip.base64, "application/zip");
  });
}

function metricsHtml(method) {
  if (!method.metrics) {
    return `
      <div class="metrics-list">
        <div class="metric-mini">
          <span>Unique colours</span>
          <strong>${method.unique_colours}</strong>
        </div>
      </div>
    `;
  }
  return `
    <div class="metrics-list">
      <div class="metric-mini"><span>Loss</span><strong>${fixed(method.metrics.perceptual_loss, 3)}</strong></div>
      <div class="metric-mini"><span>Low-freq DeltaE</span><strong>${fixed(method.metrics.lowfreq_delta_e00, 3)}</strong></div>
      <div class="metric-mini"><span>Mean DeltaE</span><strong>${fixed(method.metrics.mean_delta_e00, 3)}</strong></div>
      <div class="metric-mini"><span>RMSE</span><strong>${fixed(method.metrics.rmse_255, 2)}</strong></div>
      <div class="metric-mini"><span>PSNR</span><strong>${fixed(method.metrics.psnr, 2)} dB</strong></div>
      <div class="metric-mini"><span>SSIM</span><strong>${fixed(method.metrics.ssim, 4)}</strong></div>
    </div>
  `;
}

function paletteHtml(method) {
  if (!method.palette.length) {
    return `
      <div class="palette-block">
        <div class="palette-title">Palette</div>
        <p>Original image contains ${method.unique_colours} unique RGB colours after resizing.</p>
      </div>
    `;
  }
  return `
    <div class="palette-block">
      <div class="palette-title">Palette: ${method.palette.length} target colours, ${method.unique_colours} used</div>
      <div class="swatches">
        ${method.palette.map(colour => `<span class="swatch" title="${escapeHtml(colour)}" style="background:${escapeHtml(colour)}"></span>`).join("")}
      </div>
    </div>
  `;
}

function downloadButtonHtml(method) {
  return `
    <button class="button secondary full" type="button" data-download="${escapeHtml(method.key)}">
      Download ${escapeHtml(method.title)} PNG
    </button>
  `;
}

function attachDownloadButtons() {
  if (!latestPayload) {
    return;
  }
  for (const button of document.querySelectorAll("[data-download]")) {
    if (button.dataset.bound === "true") {
      continue;
    }
    button.dataset.bound = "true";
    button.addEventListener("click", () => {
      const method = latestPayload.methods.find(item => item.key === button.dataset.download);
      downloadBase64(method.filename, method.image_base64, "image/png");
    });
  }
}

function downloadBase64(filename, base64, mime) {
  const link = document.createElement("a");
  link.href = `data:${mime};base64,${base64}`;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

function imageSrc(method) {
  return `data:image/png;base64,${method.image_base64}`;
}

function fixed(value, digits) {
  return Number(value).toFixed(digits);
}

function signed(value) {
  const number = Number(value);
  return `${number >= 0 ? "+" : ""}${number.toFixed(1)}%`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
