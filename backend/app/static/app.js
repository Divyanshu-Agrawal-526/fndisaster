console.log("[UI] app.js (full4) loaded");
const API_BASE_URL = "/api";
const LS = { fakeTh:"ui_fake_th", disTh:"ui_dis_th", history:"ui_history_v1" };

/* ---------- DOM ---------- */
const form = document.getElementById("analyze-form");
const textEl = document.getElementById("text");
const urlEl = document.getElementById("url");
const imageEl = document.getElementById("image");
const submitBtn = document.getElementById("submit-btn");
const statusEl = document.getElementById("status");

const fakeTh = document.getElementById("fake-th");
const fakeThVal = document.getElementById("fake-th-val");
const disTh = document.getElementById("dis-th");
const disThVal = document.getElementById("dis-th-val");

const previewWrap = document.getElementById("preview-wrap");
const previewImg = document.getElementById("preview");

const fakeVerdictEl = document.getElementById("fake-verdict");
const infoVerdictEl = document.getElementById("info-verdict");
const humVerdictEl  = document.getElementById("hum-verdict");
const damVerdictEl  = document.getElementById("dam-verdict");

const fakeBarsEl = document.getElementById("fake-bars");
const infoBarsEl = document.getElementById("info-bars");
const humBarsEl  = document.getElementById("hum-bars");
const damBarsEl  = document.getElementById("dam-bars");

const resultEl = document.getElementById("result");
const healthBtn = document.getElementById("check-health");
const healthEl = document.getElementById("health");
const copyBtn = document.getElementById("copy-json");

const histList = document.getElementById("history-list");
const clearHistBtn = document.getElementById("clear-history");
const toastEl = document.getElementById("toast");

/* Credibility (dashboard) */
const credBadge   = document.getElementById("cred-badge");
const credMeter   = document.getElementById("cred-meter");
const credMeterVal= document.getElementById("cred-meter-val");
const credDomain  = document.getElementById("cred-domain");
const credRep     = document.getElementById("cred-rep");

/* Tabs + Report DOM */
const tabDash   = document.getElementById("tab-dashboard");
const tabReport = document.getElementById("tab-report");
const viewDash  = document.getElementById("view-dashboard");
const viewReport= document.getElementById("view-report");

const rHeadline = document.getElementById("r-headline");
const rDatetime = document.getElementById("r-datetime");
const rStamp    = document.getElementById("r-stamp");
const rOverall  = document.getElementById("r-overall");
const rMeterFake= document.getElementById("r-meter-fake");
const rMeterFakeVal = document.getElementById("r-meter-fake-val");
const rMeterDis = document.getElementById("r-meter-dis");
const rMeterDisVal  = document.getElementById("r-meter-dis-val");
const rMeterCred = document.getElementById("r-meter-cred");
const rMeterCredVal = document.getElementById("r-meter-cred-val");
const rFindings = document.getElementById("r-findings");
const rImageWrap= document.getElementById("r-image-wrap");
const rImage    = document.getElementById("r-image");
const rThFake   = document.getElementById("r-th-fake");
const rThDis    = document.getElementById("r-th-dis");
const rDomain   = document.getElementById("r-domain");
const rDomainRep= document.getElementById("r-domain-rep");

/* Map controls */
const mapEnabled   = document.getElementById("map-enabled");
const epsKmEl      = document.getElementById("eps-km");
const minSamplesEl = document.getElementById("min-samples");
const mapInfoEl    = document.getElementById("map-info");

/* Alerts DOM */
const alForm    = document.getElementById("alert-form");
const alRefresh = document.getElementById("al-refresh");
const alList    = document.getElementById("al-list");
/*Explain DOM*/
const btnExplain = document.getElementById("btn-explain");
const limeTextEl = document.getElementById("lime-text");
const limeJsonEl = document.getElementById("lime-json");

/* ---------- Utils ---------- */
function toast(msg){ toastEl.textContent=msg; toastEl.classList.add("show"); setTimeout(()=>toastEl.classList.remove("show"),1500); }
function setStatus(msg, isError=false){ statusEl.textContent=msg||""; statusEl.classList.toggle("error", !!isError); }
function toNum(x, d=null){ const n=typeof x==="number"?x:parseFloat(x); return Number.isFinite(n)?n:d; }
function pct(x){ return Math.max(0, Math.min(100, Math.round(x*100))); }
function showJSON(el, obj){ try{ el.textContent = JSON.stringify(obj, null, 2); } catch { el.textContent=String(obj); } }
function setLoading(on){ submitBtn.disabled=on; submitBtn.textContent=on?"Analyzing…":"Analyze"; document.body.classList.toggle("loading", on); }

/* ---------- Thresholds ---------- */
fakeTh.value = localStorage.getItem(LS.fakeTh) ?? fakeTh.value;
disTh.value  = localStorage.getItem(LS.disTh)  ?? disTh.value;
function updateThDisplay(){ fakeThVal.textContent=Number(fakeTh.value).toFixed(2); disThVal.textContent=Number(disTh.value).toFixed(2); }
updateThDisplay();
fakeTh.addEventListener("input", ()=>{ localStorage.setItem(LS.fakeTh, fakeTh.value); updateThDisplay(); reapply(); });
disTh.addEventListener("input",  ()=>{ localStorage.setItem(LS.disTh,  disTh.value);  updateThDisplay(); reapply(); });

/* ---------- Image preview ---------- */
imageEl.addEventListener("change", ()=>{
  const f=imageEl.files?.[0];
  if (!f) { previewWrap.hidden=true; previewImg.src=""; return; }
  previewImg.src = URL.createObjectURL(f);
  previewWrap.hidden=false;
});

/* ---------- Bars ---------- */
function renderBars(container, probs, threshold=0.5, {sort="desc"}={}){
  if (!container) return;
  container.innerHTML="";
  const entries = Object.entries(probs||{}).map(([k,v]) => ({label:k, value:toNum(v,0)}));
  if (sort==="desc") entries.sort((a,b)=> b.value - a.value);
  for (const {label, value} of entries){
    const row=document.createElement("div"); row.className="bar-row";
    const name=document.createElement("div"); name.className="bar-name"; name.textContent=label;
    const bar=document.createElement("div"); bar.className="bar";
    const fill=document.createElement("div"); fill.className="bar-fill"; fill.style.width=pct(value)+"%";
    const mark=document.createElement("div"); mark.className="bar-threshold"; mark.style.left=pct(threshold)+"%";
    const val=document.createElement("div"); val.className="bar-value"; val.textContent=value.toFixed(2);
    if (value < threshold) row.classList.add("under");
    bar.appendChild(fill); bar.appendChild(mark);
    row.appendChild(name); row.appendChild(bar); row.appendChild(val);
    container.appendChild(row);
  }
}

/* ---------- Interpreters ---------- */
function extractFake(pred){
  if (!pred || !pred.probs) return { pFake:null, label: pred?.label ?? "unknown", probs:{} };
  const pf=toNum(pred.probs.fake,null); const pr=toNum(pred.probs.real,null);
  const pFake = pf!=null? pf : (pr!=null? 1-pr : null);
  const label = pred.label || (pFake!=null? (pFake>=0.5?"fake":"real") : "unknown");
  return { pFake, label, probs: pred.probs };
}
function topFromProbs(obj){
  if (!obj || typeof obj!=="object") return {label:"unknown", score:null};
  let best="unknown", val=-1;
  for (const [k,v] of Object.entries(obj)) { const n=toNum(v,-1); if (n>val){ val=n; best=k; } }
  return { label:best, score: val>=0? val:null };
}
function extractDisaster(disObj){
  const P = (disObj && disObj.predictions) || {};
  const inf = P.informative||{}, hum=P.humanitarian||{}, dam=P.damage||{};
  return {
    infTop: inf.probs? topFromProbs(inf.probs) : {label:inf.label??"unknown", score:null},
    humTop: hum.probs? topFromProbs(hum.probs) : {label:hum.label??"unknown", score:null},
    damTop: dam.probs? topFromProbs(dam.probs) : {label:dam.label??"unknown", score:null},
    infProbs: inf.probs||{}, humProbs: hum.probs||{}, damProbs: dam.probs||{}
  };
}

/* ---------- Apply (Dashboard) ---------- */
function applyAll(raw){
  if (!raw || !raw.predictions){
    ["fake","info","hum","dam"].forEach(id=>{
      const el = document.getElementById(id+"-verdict"); if (el){ el.textContent="—"; el.className="badge"; }
    });
    [fakeBarsEl, infoBarsEl, humBarsEl, damBarsEl].forEach(el=>el.innerHTML="");
    if (credBadge){ credBadge.textContent="—"; credBadge.className="badge"; }
    if (credMeter){ credMeter.style.width="0%"; }
    if (credMeterVal){ credMeterVal.textContent="0"; }
    if (credDomain){ credDomain.textContent="—"; }
    if (credRep){ credRep.textContent="—"; }
    return;
  }
  const fth = toNum(fakeTh.value, 0.5);
  const dth = toNum(disTh.value, 0.5);

  const { pFake, label: fakeLabel, probs: fakeProbs } = extractFake(raw.predictions.fake_news);
  if (pFake==null){ fakeVerdictEl.textContent=`Unknown (label=${fakeLabel})`; fakeVerdictEl.className="badge"; }
  else {
    const isFake = pFake >= fth;
    fakeVerdictEl.textContent = (isFake ? "FAKE" : "REAL") + ` (p=${pFake.toFixed(2)} ≥ th=${fth.toFixed(2)}?)`;
    fakeVerdictEl.className = "badge " + (isFake ? "bad" : "good");
  }
  renderBars(fakeBarsEl, fakeProbs, fth);

  const { infTop, humTop, damTop, infProbs, humProbs, damProbs } = extractDisaster(raw.predictions.disaster);
  infoVerdictEl.textContent = `${infTop.label}` + (infTop.score!=null? ` (p=${infTop.score.toFixed(2)} ≥ th=${dth.toFixed(2)}?)`:"");
  infoVerdictEl.className = "badge " + (infTop.score!=null && infTop.score>=dth ? "info" : "");
  humVerdictEl.textContent  = `${humTop.label}` + (humTop.score!=null? ` (p=${humTop.score.toFixed(2)} ≥ th=${dth.toFixed(2)}?)`:"");
  humVerdictEl.className  = "badge " + (humTop.score!=null && humTop.score>=dth ? "info" : "");
  damVerdictEl.textContent  = `${damTop.label}` + (damTop.score!=null? ` (p=${damTop.score.toFixed(2)} ≥ th=${dth.toFixed(2)}?)`:"");
  damVerdictEl.className  = "badge " + (damTop.score!=null && damTop.score>=dth ? "info" : "");

  renderBars(infoBarsEl, infProbs, dth);
  renderBars(humBarsEl,  humProbs, dth);
  renderBars(damBarsEl,  damProbs, dth);

  // Credibility
  const cred = raw.credibility || {};
  const score = typeof cred.score === "number" ? Math.max(0, Math.min(100, cred.score)) : null;
  const domain = cred.domain || "—";
  const rep = (typeof cred.domain_reputation === "number") ? cred.domain_reputation : "—";

  if (score == null) {
    if (credBadge){ credBadge.textContent = "—"; credBadge.className="badge"; }
    if (credMeter){ credMeter.style.width = "0%"; }
    if (credMeterVal){ credMeterVal.textContent = "0"; }
  } else {
    if (credBadge){
      credBadge.textContent = `${Math.round(score)}/100`;
      let cls = "badge";
      if (score >= 70) cls += " good";
      else if (score < 40) cls += " bad";
      else cls += " warn";
      credBadge.className = cls;
    }
    if (credMeter) credMeter.style.width = `${Math.round(score)}%`;
    if (credMeterVal) credMeterVal.textContent = Math.round(score);
  }
  if (credDomain) credDomain.textContent = domain;
  if (credRep)    credRep.textContent    = (rep === "—" ? "—" : Math.round(rep));
}

/* ---------- Report ---------- */
function renderReport(text, res){
  rHeadline.textContent = (text || "—").trim();
  rDatetime.textContent = new Date().toLocaleString();

  const fth = toNum(fakeTh.value, 0.5);
  const dth = toNum(disTh.value, 0.5);
  if (rThFake) rThFake.textContent = fth.toFixed(2);
  if (rThDis)  rThDis.textContent  = dth.toFixed(2);

  if (!res || !res.predictions){
    rStamp.className = "stamp unclear"; rStamp.textContent = "NO DATA";
    rOverall.textContent = "Run an analysis to generate a report.";
    if (rMeterFake) { rMeterFake.style.width="0%"; rMeterFakeVal.textContent="0%"; }
    if (rMeterDis)  { rMeterDis.style.width="0%";  rMeterDisVal.textContent ="0%"; }
    if (rMeterCred) { rMeterCred.style.width="0%"; rMeterCredVal.textContent="0%"; }
    rFindings.innerHTML = "<li>No findings yet.</li>";
    rImageWrap.hidden = true;
    if (rDomain) rDomain.textContent = "—";
    if (rDomainRep) rDomainRep.textContent = "—";
    return;
  }

  const fk = extractFake(res.predictions.fake_news);
  const isFake = fk.pFake != null ? fk.pFake >= fth : null;
  const dz = extractDisaster(res.predictions.disaster);
  const bestScore = Math.max(dz.infTop.score ?? 0, dz.humTop.score ?? 0, dz.damTop.score ?? 0);

  if (isFake === null){
    rStamp.className = "stamp unclear"; rStamp.textContent = "UNCLEAR";
    rOverall.textContent = "Insufficient signal to confidently determine fake/real.";
  } else if (isFake){
    rStamp.className = "stamp fake"; rStamp.textContent = "FAKE";
    rOverall.textContent = `High likelihood of misleading content (p_fake=${fk.pFake.toFixed(2)}).`;
  } else {
    rStamp.className = "stamp real"; rStamp.textContent = "REAL";
    rOverall.textContent = `Signal consistent with real reporting (p_fake=${fk.pFake.toFixed(2)}).`;
  }

  const fakePct = fk.pFake != null ? pct(fk.pFake) : 0;
  if (rMeterFake) { rMeterFake.style.width = fakePct + "%"; rMeterFakeVal.textContent = fakePct + "%"; }
  const disPct = pct(bestScore || 0);
  if (rMeterDis)  { rMeterDis.style.width  = disPct + "%"; rMeterDisVal.textContent  = disPct + "%"; }

  const cred = (res && res.credibility) || {};
  const cScore = typeof cred.score === "number" ? Math.max(0, Math.min(100, cred.score)) : 0;
  if (rMeterCred)    rMeterCred.style.width = `${Math.round(cScore)}%`;
  if (rMeterCredVal) rMeterCredVal.textContent = `${Math.round(cScore)}%`;
  if (rDomain)       rDomain.textContent = cred.domain || "—";
  if (rDomainRep)    rDomainRep.textContent = (typeof cred.domain_reputation === "number" ? Math.round(cred.domain_reputation) : "—");

  const items = [];
  if (fk.pFake != null){
    items.push(`Fake likelihood ${fk.pFake.toFixed(2)} (threshold ${fth.toFixed(2)}) → ${isFake ? "FAKE" : "REAL"}.`);
  } else {
    items.push("Fake/Real score unavailable.");
  }
  items.push(`Informative: ${dz.infTop.label} (${(dz.infTop.score??0).toFixed(2)})`);
  items.push(`Humanitarian focus: ${dz.humTop.label} (${(dz.humTop.score??0).toFixed(2)})`);
  items.push(`Damage assessment: ${dz.damTop.label} (${(dz.damTop.score??0).toFixed(2)})`);
  if ((dz.infTop.score??0) < dth && (dz.humTop.score??0) < dth && (dz.damTop.score??0) < dth){
    items.push("Overall disaster confidence is below threshold.");
  }
  rFindings.innerHTML = items.map(s=>`<li>${s}</li>`).join("");

  if (previewImg && previewImg.src){
    rImage.src = previewImg.src;
    rImageWrap.hidden = false;
  } else {
    rImageWrap.hidden = true;
  }
}

/* ---------- History ---------- */
function loadHistory(){ try { return JSON.parse(localStorage.getItem(LS.history)||"[]"); } catch { return []; } }
function saveHistory(arr){ localStorage.setItem(LS.history, JSON.stringify(arr.slice(0,10))); }
function addHistoryItem(entry){ const hist=loadHistory(); hist.unshift(entry); saveHistory(hist); renderHistory(); }
function renderHistory(){
  const items = loadHistory();
  histList.innerHTML = "";
  if (!items.length){ histList.innerHTML = `<li class="muted">No history yet.</li>`; return; }
  for (const item of items){
    const li=document.createElement("li"); li.className="history-item";
    const head=document.createElement("div"); head.className="history-head";
    const badge=document.createElement("span"); badge.className="hist-badge"; badge.textContent=item.fakeVerdict || "—";
    if (typeof item.credScore === "number"){
      const b2=document.createElement("span"); b2.className="hist-badge"; b2.textContent=`Cred ${item.credScore}`;
      head.appendChild(b2);
    }
    const time=document.createElement("span"); time.className="muted"; time.style.fontSize="11px"; time.textContent=new Date(item.ts).toLocaleString();
    head.appendChild(badge); head.appendChild(time);
    const txt=document.createElement("div"); txt.className="history-text"; txt.textContent=item.text;
    const acts=document.createElement("div"); acts.className="history-actions";
    const rerun=document.createElement("button"); rerun.className="outline"; rerun.textContent="Load";
    rerun.addEventListener("click", ()=>{
      textEl.value = item.text;
      applyAll(item.response);
      showJSON(resultEl, item.response);
      renderReport(item.text, item.response);
      toast("Loaded from history");
      if (mapEnabled && mapEnabled.checked) requestGeotag(item.text);
      switchTo(tabReport.classList.contains("active") ? "report" : "dashboard");
    });
    const copy=document.createElement("button"); copy.className="ghost"; copy.textContent="Copy JSON";
    copy.addEventListener("click", ()=>{ navigator.clipboard.writeText(JSON.stringify(item.response, null, 2)); toast("Copied JSON"); });
    acts.appendChild(rerun); acts.appendChild(copy);
    li.appendChild(head); li.appendChild(txt); li.appendChild(acts);
    histList.appendChild(li);
  }
}
clearHistBtn.addEventListener("click", ()=>{ localStorage.removeItem(LS.history); renderHistory(); toast("History cleared"); });

/* ---------- API helpers ---------- */
async function postForm(url, fd){
  const resp = await fetch(url, { method:"POST", body:fd, cache:"no-store" });
  const text = await resp.text();
  let data; try{ data=JSON.parse(text); } catch { data = { nonJSON:text }; }
  if (!resp.ok) throw new Error((data && data.detail) || `${resp.status} ${resp.statusText}`);
  return data;
}
async function postJSON(url, payload){
  const resp = await fetch(url, { method:"POST", headers:{ "Content-Type":"application/json" }, body: JSON.stringify(payload), cache:"no-store" });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data?.detail || `${resp.status} ${resp.statusText}`);
  return data;
}

/* ---------- Submit ---------- */
form.addEventListener("submit", async (e)=>{
  e.preventDefault();
  const text=(textEl.value||"").trim();
  const url=(urlEl.value||"").trim();
  const file=imageEl.files?.[0] || null;
  if (!text){ setStatus("Please enter text.", true); return; }
  setLoading(true); setStatus("Analyzing…");

  try{
    const fd=new FormData();
    fd.append("text", text);
    if (url) fd.append("url", url);
    if (file) fd.append("image", file);

    const res = await postForm(`${API_BASE_URL}/analyze`, fd);
    showJSON(resultEl, res);
    applyAll(res);
    renderReport(text, res);
    setStatus("Done."); toast("Analysis complete");

    const pFake = res?.predictions?.fake_news?.probs?.fake;
    const verdict = typeof pFake==="number" ? (pFake >= toNum(fakeTh.value,0.5) ? "FAKE" : "REAL") : "—";
    const cScore = res?.credibility?.score;
    addHistoryItem({ ts: Date.now(), text, response:res, fakeVerdict: verdict, credScore: (typeof cScore==="number"?Math.round(cScore):null) });

    if (mapEnabled && mapEnabled.checked){
      await requestGeotag(text);
    }

    // refresh trends after each analysis
    await loadTrends();
  } catch(err){
    console.error(err);
    setStatus(err.message || "Something went wrong", true);
    toast("Error");
  } finally {
    setLoading(false);
  }
});

/* ---------- Health + Copy ---------- */
healthBtn.addEventListener("click", async ()=>{
  healthEl.textContent="Checking…";
  try{ const resp=await fetch(`${API_BASE_URL}/health`, { cache:"no-store" }); const data=await resp.json().catch(()=>({})); showJSON(healthEl, data); toast("Health OK"); }
  catch(err){ showJSON(healthEl, { error: err.message||String(err) }); toast("Health check failed"); }
});
copyBtn.addEventListener("click", async ()=>{ await navigator.clipboard.writeText(resultEl.textContent || ""); toast("Copied JSON"); });

/* ---------- Reapply thresholds ---------- */
function reapply(){ try { const last=JSON.parse(resultEl.textContent); applyAll(last); renderReport(textEl.value || "", last); } catch{} }

/* ---------- Map (Leaflet) — NULL-SAFE ---------- */
let map, markersLayer, clustersLayer;
function ensureMap(){
  if (map) return;
  const el = document.getElementById("map");
  if (!el) return;
  map = L.map(el).setView([20, 0], 2);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom:18, attribution:'&copy; OpenStreetMap' }).addTo(map);
  markersLayer = L.layerGroup().addTo(map);
  clustersLayer = L.layerGroup().addTo(map);
}
function drawMap(geo){
  ensureMap();
  if (!map) return;

  // Null-safe reads
  const markers  = geo?.result?.markers ?? [];
  const clusters = geo?.result?.dbscan?.clusters ?? [];

  markersLayer.clearLayers();
  clustersLayer.clearLayers();

  let bounds = [];

  for (const m of markers){
    const lat = typeof m?.lat === "number" ? m.lat : null;
    const lon = typeof m?.lon === "number" ? m.lon : null;
    if (lat==null || lon==null) continue;
    L.marker([lat, lon])
      .addTo(markersLayer)
      .bindPopup(`<b>${m?.name ?? "?"}</b><br>${lat.toFixed(4)}, ${lon.toFixed(4)}`);
    bounds.push([lat, lon]);
  }

  for (const c of clusters){
    const lat = typeof c?.centroid?.lat === "number" ? c.centroid.lat : null;
    const lon = typeof c?.centroid?.lon === "number" ? c.centroid.lon : null;
    if (lat==null || lon==null) continue;
    const html = `<div style="width:34px;height:34px;" class="cluster-marker">${c?.count ?? "?"}</div>`;
    const icon = L.divIcon({ className: "cluster-marker", html, iconSize: [34,34] });
    L.marker([lat, lon], { icon })
      .addTo(clustersLayer)
      .bindPopup(`<b>Cluster #${c?.label ?? "?"}</b><br>Count: ${c?.count ?? "?"}<br>${lat.toFixed(4)}, ${lon.toFixed(4)}`);
    bounds.push([lat, lon]);
  }

  if (bounds.length){ map.fitBounds(bounds, { padding:[20,20] }); }
  showJSON(mapInfoEl, geo ?? { note: "No geotag data" });
}
async function requestGeotag(text){
  if (!mapEnabled) return;
  mapInfoEl.textContent = "Geotagging (NER + Geocode + DBSCAN)…";
  try{
    const eps_km = toNum(epsKmEl.value, 75) ?? 75;
    const min_samples = Math.max(1, parseInt(minSamplesEl.value || "2", 10));
    const geo = await postJSON(`${API_BASE_URL}/geotag`, { text, eps_km, min_samples });

    // If backend sent an error or empty, don’t crash the UI
    if (!geo || typeof geo !== "object" || !("result" in geo)) {
      showJSON(mapInfoEl, geo || { error: "Empty geotag response" });
      toast("Map: no result from geotag");
      // Still clear/refresh layers
      drawMap(geo || null);
      return;
    }

    drawMap(geo);
    toast("Map updated");
  } catch(err){
    showJSON(mapInfoEl, { error: err.message || String(err) });
    drawMap(null); // clear
    toast("Map error");
  }
}

/* ---------- Tabs ---------- */
function switchTo(which){
  if (which === "report"){
    tabReport.classList.add("active"); tabDash.classList.remove("active");
    viewReport.hidden = false; viewDash.hidden = true;
  } else {
    tabDash.classList.add("active"); tabReport.classList.remove("active");
    viewDash.hidden = false; viewReport.hidden = true;
  }
}
tabDash.addEventListener("click", ()=> switchTo("dashboard"));
tabReport.addEventListener("click", ()=> switchTo("report"));

/* ---------- Alerts ---------- */
async function refreshAlerts(){
  try{
    const resp = await fetch("/api/alerts", {cache:"no-store"});
    const data = await resp.json();
    if (alList) alList.textContent = JSON.stringify(data, null, 2);
  }catch(e){ if (alList) alList.textContent = JSON.stringify({error:String(e)}, null, 2); }
}
if (alRefresh) alRefresh.addEventListener("click", refreshAlerts);

if (alForm) alForm.addEventListener("submit", async (e)=>{
  e.preventDefault();
  const payload = {
    name: document.getElementById("al-name").value.trim(),
    target: document.getElementById("al-target").value.trim(),
    must_contain: document.getElementById("al-keywords").value.trim() || null,
    disaster_contains: document.getElementById("al-dis").value.trim() || null,
    min_fake_prob: parseFloat(document.getElementById("al-minfake").value || "NaN"),
    min_disaster_conf: parseFloat(document.getElementById("al-minconf").value || "NaN"),
    channel: document.getElementById("al-channel").value,
    active: true,
  };
  if (!Number.isFinite(payload.min_fake_prob)) payload.min_fake_prob = null;
  if (!Number.isFinite(payload.min_disaster_conf)) payload.min_disaster_conf = null;

  const resp = await fetch("/api/alerts", {
    method:"POST", headers:{ "Content-Type":"application/json" }, body: JSON.stringify(payload)
  });
  const data = await resp.json();
  if (!resp.ok){ setStatus(data.detail || "Failed to save alert", true); return; }
  setStatus("Alert saved"); refreshAlerts();
});

/* ---------- Trends ---------- */
let tsChart;
async function loadTrends(){
  try{
    const [tsResp, sumResp] = await Promise.all([
      fetch("/api/stats/timeseries", {cache:"no-store"}),
      fetch("/api/stats/summary",    {cache:"no-store"}),
    ]);
    const ts = await tsResp.json();
    const sum = await sumResp.json();

    const summaryEl = document.getElementById("summary");
    if (summaryEl) summaryEl.textContent = JSON.stringify({sum, ts}, null, 2);

    const canvas = document.getElementById("ts-chart");
    if (!canvas) return;

    // Explicitly size the canvas so layout can’t run away
    canvas.height = 260; // px (matches CSS)

    // If there’s no data, clear any existing chart and bail gracefully
    if (!Array.isArray(ts) || ts.length === 0){
      if (tsChart) { tsChart.destroy(); tsChart = null; }
      return;
    }

    const labels = ts.map(x=>String(x.date));
    const total  = ts.map(x=>Number(x.count||0));
    const fake   = ts.map(x=>Number(x.fake||0));

    if (tsChart) tsChart.destroy();
    const ctx = canvas.getContext("2d");
    tsChart = new Chart(ctx, {
      type: "line",
      data: {
        labels,
        datasets: [
          { label: "Total", data: total, pointRadius: 3, spanGaps: true },
          { label: "Fake",  data: fake,  pointRadius: 3, spanGaps: true },
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,   // honor our fixed height
        animation: false,
        scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
        plugins: { legend: { display: true } }
      }
    });
  } catch (e){
    console.error("loadTrends error", e);
    const summaryEl = document.getElementById("summary");
    if (summaryEl) summaryEl.textContent = JSON.stringify({ error: String(e) }, null, 2);
    if (tsChart) { tsChart.destroy(); tsChart = null; }
  }
}
/* ---------- LIME Explain ---------- */
if (btnExplain) btnExplain.addEventListener("click", async ()=>{
  const text = (textEl?.value || "").trim();
  if (!text){ setStatus("Enter text first to explain.", true); return; }
  setStatus("Explaining…");
  try{
    const resp = await fetch("/api/explain", {
      method:"POST",
      headers:{ "Content-Type":"application/json" },
      body: JSON.stringify({ text, num_features: 12 }),
      cache:"no-store"
    });
    const data = await resp.json();
    if (!resp.ok){ throw new Error(data?.detail || `${resp.status} ${resp.statusText}`); }
    if (limeTextEl) limeTextEl.innerHTML = data?.highlight_html || "(no highlights)";
    if (limeJsonEl) limeJsonEl.textContent = JSON.stringify(data, null, 2);
    setStatus("Explanation ready");
    toast("LIME ready");
  } catch(err){
    if (limeTextEl) limeTextEl.textContent = "(explain error)";
    if (limeJsonEl) limeJsonEl.textContent = JSON.stringify({ error: err.message || String(err) }, null, 2);
    setStatus("Explain failed", true);
  }
});

/* ---------- UX ---------- */
textEl.addEventListener("keydown", (e)=>{ if ((e.metaKey||e.ctrlKey) && e.key==="Enter") form.requestSubmit(); });
window.addEventListener("DOMContentLoaded", ()=>{ textEl.focus(); renderHistory(); refreshAlerts(); loadTrends();ensureMap();});
