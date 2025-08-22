console.log("[UI] app.js loaded");

const API_BASE_URL = "/api";

// DOM refs
const form = document.getElementById("analyze-form");
const textEl = document.getElementById("text");
const urlEl = document.getElementById("url");
const imageEl = document.getElementById("image");
const submitBtn = document.getElementById("submit-btn");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");

const healthBtn = document.getElementById("check-health");
const healthEl = document.getElementById("health");

const fakeTh = document.getElementById("fake-th");
const fakeThVal = document.getElementById("fake-th-val");
const disTh = document.getElementById("dis-th");
const disThVal = document.getElementById("dis-th-val");

const fakeVerdictEl = document.getElementById("fake-verdict");
const infoVerdictEl = document.getElementById("info-verdict");
const humVerdictEl  = document.getElementById("hum-verdict");
const damVerdictEl  = document.getElementById("dam-verdict");

// Bar containers
const fakeBarsEl = document.getElementById("fake-bars");
const infoBarsEl = document.getElementById("info-bars");
const humBarsEl  = document.getElementById("hum-bars");
const damBarsEl  = document.getElementById("dam-bars");

// Utilities
function toNum(x, d = null) {
  const n = typeof x === "number" ? x : parseFloat(x);
  return Number.isFinite(n) ? n : d;
}
function pct(x) { return Math.max(0, Math.min(100, Math.round(x * 100))); }

function setStatus(msg, isError = false) {
  statusEl.textContent = msg || "";
  statusEl.classList.toggle("error", !!isError);
}
function showJSON(targetEl, obj) {
  try { targetEl.textContent = JSON.stringify(obj, null, 2); }
  catch { targetEl.textContent = String(obj); }
}

function updateThDisplay() {
  fakeThVal.textContent = Number(fakeTh.value).toFixed(2);
  disThVal.textContent  = Number(disTh.value).toFixed(2);
}
fakeTh.addEventListener("input", () => { updateThDisplay(); reapplyThresholdsFromResult(); });
disTh.addEventListener("input", () => { updateThDisplay(); reapplyThresholdsFromResult(); });
updateThDisplay();

// ---- Response interpreters (matches your backend) ----
function extractFake(pred) {
  if (!pred || !pred.probs) return { pFake: null, label: pred?.label ?? "unknown", probs: {} };
  const pf = toNum(pred.probs.fake, null);
  const pr = toNum(pred.probs.real, null);
  const pFake = pf != null ? pf : (pr != null ? (1 - pr) : null);
  const label = pred.label || (pFake != null ? (pFake >= 0.5 ? "fake" : "real") : "unknown");
  return { pFake, label, probs: pred.probs };
}
function topFromProbs(obj) {
  if (!obj || typeof obj !== "object") return { label: "unknown", score: null };
  let bestL = "unknown", best = -1;
  for (const [k, v] of Object.entries(obj)) {
    const n = toNum(v, -1);
    if (n > best) { best = n; bestL = k; }
  }
  return { label: bestL, score: best >= 0 ? best : null };
}
function extractDisaster(disObj) {
  const P = disObj?.predictions || {};
  const inf  = P.informative || {};
  const hum  = P.humanitarian || {};
  const dam  = P.damage || {};
  const infTop = inf.probs ? topFromProbs(inf.probs) : { label: inf.label ?? "unknown", score: null };
  const humTop = hum.probs ? topFromProbs(hum.probs) : { label: hum.label ?? "unknown", score: null };
  const damTop = dam.probs ? topFromProbs(dam.probs) : { label: dam.label ?? "unknown", score: null };
  return { infTop, humTop, damTop, infProbs: inf.probs || {}, humProbs: hum.probs || {}, damProbs: dam.probs || {} };
}

// ---- Bars renderer ----
function renderBars(container, probs, threshold = 0.5, { sort = "desc" } = {}) {
  if (!container) return;
  container.innerHTML = "";

  // entries: [{label, value}]
  const entries = Object.entries(probs).map(([k,v]) => ({ label: k, value: toNum(v, 0) }));
  if (sort === "desc") entries.sort((a,b) => b.value - a.value);

  for (const { label, value } of entries) {
    const row = document.createElement("div");
    row.className = "bar-row";

    const name = document.createElement("div");
    name.className = "bar-name";
    name.textContent = label;

    const meter = document.createElement("div");
    meter.className = "bar";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = pct(value) + "%";

    // threshold marker
    const mark = document.createElement("div");
    mark.className = "bar-threshold";
    mark.style.left = pct(threshold) + "%";

    const val = document.createElement("div");
    val.className = "bar-value";
    val.textContent = (value != null ? value.toFixed(2) : "—");

    if (value >= threshold) row.classList.add("over"); else row.classList.add("under");

    meter.appendChild(fill);
    meter.appendChild(mark);

    row.appendChild(name);
    row.appendChild(meter);
    row.appendChild(val);

    container.appendChild(row);
  }
}

// ---- Apply thresholds + draw bars ----
function applyAll(raw) {
  // Bail if empty
  if (!raw || !raw.predictions) {
    [fakeVerdictEl, infoVerdictEl, humVerdictEl, damVerdictEl].forEach(el => { el.textContent = "—"; el.className = "badge"; });
    [fakeBarsEl, infoBarsEl, humBarsEl, damBarsEl].forEach(el => el.innerHTML = "");
    return;
  }

  const fth = toNum(fakeTh.value, 0.5);
  const dth = toNum(disTh.value, 0.5);

  // Fake
  const { pFake, label: fakeLabel, probs: fakeProbs } = extractFake(raw.predictions.fake_news);
  if (pFake == null) {
    fakeVerdictEl.textContent = `Fake: Unknown (label=${fakeLabel})`;
    fakeVerdictEl.className = "badge";
  } else {
    const isFake = pFake >= fth;
    fakeVerdictEl.textContent = `Fake: ${isFake ? "FAKE" : "REAL"} (p=${pFake.toFixed(2)} ≥ th=${fth.toFixed(2)}?)`;
    fakeVerdictEl.className = "badge " + (isFake ? "bad" : "good");
  }
  // Bars for Fake/Real
  renderBars(fakeBarsEl, fakeProbs, fth);

  // Disaster
  const { infTop, humTop, damTop, infProbs, humProbs, damProbs } = extractDisaster(raw.predictions.disaster);

  infoVerdictEl.textContent = `Informative: ${infTop.label}` + (infTop.score!=null ? ` (p=${infTop.score.toFixed(2)} ≥ th=${dth.toFixed(2)}?)` : "");
  infoVerdictEl.className = "badge " + (infTop.score != null && infTop.score >= dth ? "info" : "");

  humVerdictEl.textContent = `Humanitarian: ${humTop.label}` + (humTop.score!=null ? ` (p=${humTop.score.toFixed(2)} ≥ th=${dth.toFixed(2)}?)` : "");
  humVerdictEl.className = "badge " + (humTop.score != null && humTop.score >= dth ? "info" : "");

  damVerdictEl.textContent = `Damage: ${damTop.label}` + (damTop.score!=null ? ` (p=${damTop.score.toFixed(2)} ≥ th=${dth.toFixed(2)}?)` : "");
  damVerdictEl.className = "badge " + (damTop.score != null && damTop.score >= dth ? "info" : "");

  // Bars for informative, humanitarian, damage
  renderBars(infoBarsEl, infProbs, dth);
  renderBars(humBarsEl,  humProbs, dth);
  renderBars(damBarsEl,  damProbs, dth);
}

// re-apply thresholds from the last result without calling backend
function reapplyThresholdsFromResult() {
  try { applyAll(JSON.parse(resultEl.textContent)); } catch {}
}

// ---- API helpers ----
async function postForm(url, formData) {
  const resp = await fetch(url, { method: "POST", body: formData, cache: "no-store" });
  const text = await resp.text();
  let data; try { data = JSON.parse(text); } catch { data = { nonJSON: text }; }
  if (!resp.ok) throw new Error((data && data.detail) || `${resp.status} ${resp.statusText}`);
  return data;
}

// ---- Listeners ----
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = (textEl.value || "").trim();
  const urlVal = (urlEl.value || "").trim();
  const file   = imageEl.files && imageEl.files[0] ? imageEl.files[0] : null;

  if (!text) return setStatus("Please enter text.", true);

  setStatus("Analyzing...");
  submitBtn.disabled = true;

  try {
    const fd = new FormData();
    fd.append("text", text);
    if (urlVal) fd.append("url", urlVal);
    if (file)   fd.append("image", file);

    const res = await postForm(`${API_BASE_URL}/analyze`, fd);
    showJSON(resultEl, res);
    applyAll(res);
    setStatus("Done.");
  } catch (err) {
    setStatus(err.message || "Something went wrong", true);
    showJSON(resultEl, { error: err.message || String(err) });
    // Clear bars on error
    [fakeBarsEl, infoBarsEl, humBarsEl, damBarsEl].forEach(el => el.innerHTML = "");
  } finally {
    submitBtn.disabled = false;
  }
});

// Health
healthBtn.addEventListener("click", async () => {
  healthEl.textContent = "Checking...";
  try {
    const resp = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
    const data = await resp.json().catch(() => ({}));
    showJSON(healthEl, data);
  } catch (err) {
    showJSON(healthEl, { error: err.message || String(err) });
  }
});

// Auto-check health once
window.addEventListener("DOMContentLoaded", () => healthBtn.click());

console.log("[UI] listeners attached");
