"use strict";

import "dotenv/config"

/* =========================================================
   PneumoScan — คัดกรองปอดอักเสบจากภาพ X-ray
   Teachable Machine (tfjs) + Gemini Analyze Image
   ========================================================= */

const LS_KEY = "pneumoscan.settings";

const state = {
  settings: {
    apiKey: process.env.GEMINI_API_KEY ?? "",
    model: "gemini-3.5-flash",
    tmUrl: "mo",
    pneumoClasses: "PNEUMONIA, Pneumonia, ปอดอักเสบ",
  },
  tmModel: null,
  tmLabels: [],
  imageDataUrl: null,
  imageMime: null,
};

/* ---------- DOM ---------- */
const $ = (id) => document.getElementById(id);
const dropzone = $("dropzone");
const fileInput = $("fileInput");
const dzEmpty = $("dzEmpty");
const preview = $("preview");
const analyzeBtn = $("analyzeBtn");
const clearBtn = $("clearBtn");

const resultEmpty = $("resultEmpty");
const resultLoading = $("resultLoading");
const resultContent = $("resultContent");
const loadingText = $("loadingText");
const riskBanner = $("riskBanner");
const riskText = $("riskText");
const riskScore = $("riskScore");
const tmBars = $("tmBars");
const geminiOut = $("geminiOut");

const tmDot = $("tmDot"), tmStateEl = $("tmState");
const gmDot = $("gmDot"), gmStateEl = $("gmState");

const settingsModal = $("settingsModal");
const apiKeyInput = $("apiKeyInput");
const modelSelect = $("modelSelect");
const tmUrlInput = $("tmUrlInput");
const pneumoClassInput = $("pneumoClassInput");

/* ---------- Utilities ---------- */
function toast(msg, type = "") {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast" + (type ? " " + type : "");
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), 3800);
}

function saveSettingsToStorage() {
  try { localStorage.setItem(LS_KEY, JSON.stringify(state.settings)); } catch (_) {}
}

function loadSettingsFromStorage() {
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (raw) Object.assign(state.settings, JSON.parse(raw));
  } catch (_) {}
}

function setDot(el, cls) { el.className = "dot" + (cls ? " " + cls : ""); }

function refreshStatusUI() {
  // Gemini
  if (state.settings.apiKey) {
    setDot(gmDot, "ok");
    gmStateEl.textContent = "พร้อมใช้งาน (" + state.settings.model + ")";
  } else {
    setDot(gmDot, "warn");
    gmStateEl.textContent = "ยังไม่ได้ตั้งค่า";
  }
  // Teachable Machine
  if (state.tmModel) {
    setDot(tmDot, "ok");
    tmStateEl.textContent = "โหลดแล้ว (" + state.tmLabels.length + " คลาส)";
  } else if (state.settings.tmUrl) {
    setDot(tmDot, "warn");
    tmStateEl.textContent = "ยังไม่ได้โหลด";
  } else {
    setDot(tmDot, "warn");
    tmStateEl.textContent = "ยังไม่ได้ตั้งค่า";
  }
}

/* ---------- Teachable Machine ---------- */
function normalizeTmUrl(url) {
  let u = url.trim();
  if (!u) return null;
  if (!u.endsWith("/")) u += "/";
  return u;
}

async function loadTeachableMachine() {
  const base = normalizeTmUrl(state.settings.tmUrl);
  if (!base) return false;
  if (typeof tmImage === "undefined") {
    toast("โหลดไลบรารี Teachable Machine ไม่สำเร็จ (ตรวจสอบการเชื่อมต่ออินเทอร์เน็ต)", "err");
    return false;
  }
  try {
    setDot(tmDot, "warn");
    tmStateEl.textContent = "กำลังโหลด…";
    const model = await tmImage.load(base + "model.json", base + "metadata.json");
    state.tmModel = model;
    state.tmLabels = model.getClassLabels();
    refreshStatusUI();
    return true;
  } catch (err) {
    console.log("[v0] TM load error:", err.message);
    state.tmModel = null;
    setDot(tmDot, "err");
    tmStateEl.textContent = "โหลดไม่สำเร็จ";
    toast("โหลดโมเดล Teachable Machine ไม่สำเร็จ — ตรวจสอบ URL", "err");
    return false;
  }
}

function isPneumoniaClass(label) {
  const keys = state.settings.pneumoClasses
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
  const l = label.trim().toLowerCase();
  return keys.some((k) => l === k || l.includes(k) || k.includes(l));
}

async function runTeachableMachine(imgEl) {
  if (!state.tmModel) return null;
  const predictions = await state.tmModel.predict(imgEl);
  // predictions: [{className, probability}]
  let pneumoProb = 0;
  const rows = predictions.map((p) => {
    const pos = isPneumoniaClass(p.className);
    if (pos) pneumoProb = Math.max(pneumoProb, p.probability);
    return { name: p.className, prob: p.probability, pos };
  });
  return { rows, pneumoProb };
}

/* ---------- Gemini ---------- */
async function runGemini(base64, mime) {
  const key = state.settings.apiKey;
  if (!key) return null;

  const model = state.settings.model || "gemini-3.5-flash";
  const url =
    "https://generativelanguage.googleapis.com/v1beta/models/" +
    encodeURIComponent(model) +
    ":generateContent?key=" +
    encodeURIComponent(key);

  const prompt =
    "คุณเป็นผู้ช่วย AI สำหรับคัดกรองภาพเอกซเรย์ทรวงอกเบื้องต้น " +
    "วิเคราะห์ภาพ X-ray นี้ว่ามีลักษณะบ่งชี้ภาวะปอดอักเสบ (pneumonia) หรือไม่ " +
    "แล้วตอบกลับเป็นภาษาไทยในรูปแบบ JSON ที่ถูกต้องเท่านั้น (ไม่ต้องมีข้อความอื่นนอก JSON) ตามโครงสร้างนี้:\n" +
    '{"pneumonia_probability": <ตัวเลข 0-1>, "risk_level": "<HIGH|MEDIUM|LOW>", "findings": "<สิ่งที่สังเกตเห็นในภาพ 1-2 ประโยค>", "recommendation": "<คำแนะนำสั้น ๆ>"}\n' +
    "ข้อควรระวัง: หากภาพไม่ใช่ภาพเอกซเรย์ทรวงอก ให้ระบุใน findings และตั้ง risk_level เป็น LOW";

  const body = {
    contents: [
      {
        parts: [
          { text: prompt },
          { inline_data: { mime_type: mime, data: base64 } },
        ],
      },
    ],
    generationConfig: { temperature: 0.2 },
  };

  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const errText = await res.text();
    console.log("[v0] Gemini error:", res.status, errText);
    let msg = "เรียก Gemini API ไม่สำเร็จ (" + res.status + ")";
    if (res.status === 400) msg += " — ตรวจสอบ API Key";
    if (res.status === 429) msg += " — เกินโควตา Free plan ชั่วคราว";
    throw new Error(msg);
  }

  const data = await res.json();
  const text =
    data?.candidates?.[0]?.content?.parts?.map((p) => p.text).join("") || "";
  return parseGemini(text);
}

function parseGemini(text) {
  const out = { probability: null, risk: null, findings: "", recommendation: "", raw: text };
  const match = text.match(/\{[\s\S]*\}/);
  if (match) {
    try {
      const j = JSON.parse(match[0]);
      if (typeof j.pneumonia_probability === "number") out.probability = j.pneumonia_probability;
      if (j.risk_level) out.risk = String(j.risk_level).toUpperCase();
      out.findings = j.findings || "";
      out.recommendation = j.recommendation || "";
      return out;
    } catch (_) { /* fall through */ }
  }
  out.findings = text;
  return out;
}

/* ---------- Risk decision ---------- */
function riskFromProb(p) {
  if (p >= 0.7) return "HIGH";
  if (p >= 0.4) return "MEDIUM";
  return "LOW";
}

const RISK_LABEL = { HIGH: "สูง", MEDIUM: "กลาง", LOW: "ต่ำ" };
const RISK_CLASS = { HIGH: "high", MEDIUM: "mid", LOW: "low" };

/* ---------- Analyze flow ---------- */
async function analyze() {
  if (!state.imageDataUrl) return;
  if (!state.tmModel && !state.settings.apiKey) {
    toast("กรุณาตั้งค่าโมเดล Teachable Machine หรือ Gemini API ก่อน", "err");
    openSettings();
    return;
  }

  showLoading(true);

  const imgEl = preview;
  const base64 = state.imageDataUrl.split(",")[1];

  let tmResult = null, gemResult = null, gemError = null;

  try {
    // 1) Teachable Machine (local, fast)
    if (state.tmModel) {
      loadingText.textContent = "กำลังประมวลผลด้วยโมเดล Teachable Machine…";
      tmResult = await runTeachableMachine(imgEl);
    }

    // 2) Gemini (image reasoning)
    if (state.settings.apiKey) {
      loadingText.textContent = "กำลังวิเคราะห์ภาพด้วย Gemini AI…";
      try {
        gemResult = await runGemini(base64, state.imageMime);
      } catch (err) {
        gemError = err.message;
      }
    }
  } catch (err) {
    console.log("[v0] analyze error:", err.message);
    toast("เกิดข้อผิดพลาดระหว่างวิเคราะห์: " + err.message, "err");
    showLoading(false);
    return;
  }

  renderResult(tmResult, gemResult, gemError);
  showLoading(false);
}

function showLoading(on) {
  resultEmpty.hidden = true;
  resultLoading.hidden = !on;
  resultContent.hidden = on;
}

function renderResult(tmResult, gemResult, gemError) {
  // Determine probability + risk
  let prob = null;
  if (tmResult && typeof tmResult.pneumoProb === "number") {
    prob = tmResult.pneumoProb;
  } else if (gemResult && typeof gemResult.probability === "number") {
    prob = gemResult.probability;
  }

  let risk;
  if (prob !== null) {
    risk = riskFromProb(prob);
  } else if (gemResult && gemResult.risk && RISK_LABEL[gemResult.risk]) {
    risk = gemResult.risk;
    prob = { HIGH: 0.85, MEDIUM: 0.55, LOW: 0.15 }[risk];
  } else {
    risk = "LOW";
    prob = 0;
  }

  // Risk banner
  riskBanner.className = "risk-banner " + RISK_CLASS[risk];
  riskText.textContent = "ความเสี่ยง" + RISK_LABEL[risk];
  riskScore.textContent = Math.round((prob || 0) * 100) + "%";

  // TM bars
  if (tmResult && tmResult.rows.length) {
    tmBars.innerHTML = "";
    tmResult.rows
      .sort((a, b) => b.prob - a.prob)
      .forEach((r) => {
        const row = document.createElement("div");
        row.className = "bar-row";
        row.innerHTML =
          '<div class="bar-head"><span class="name"></span><span class="val">' +
          Math.round(r.prob * 100) + '%</span></div>' +
          '<div class="bar-track"><div class="bar-fill' + (r.pos ? " pos" : "") + '"></div></div>';
        row.querySelector(".name").textContent = r.name;
        tmBars.appendChild(row);
        requestAnimationFrame(() => {
          row.querySelector(".bar-fill").style.width = (r.prob * 100) + "%";
        });
      });
    tmBars.closest(".section").hidden = false;
  } else {
    tmBars.innerHTML =
      '<p style="color:var(--muted);font-size:13px;margin:0">ยังไม่ได้โหลดโมเดล Teachable Machine — ใช้ผลจาก Gemini เท่านั้น</p>';
  }

  // Gemini output
  if (gemError) {
    geminiOut.innerHTML = '<span style="color:var(--high)">' + escapeHtml(gemError) + "</span>";
  } else if (gemResult) {
    let html = "";
    if (gemResult.findings) html += "<b>สิ่งที่พบ:</b> " + escapeHtml(gemResult.findings) + "\n\n";
    if (gemResult.recommendation) html += "<b>คำแนะนำ:</b> " + escapeHtml(gemResult.recommendation);
    if (!html) html = escapeHtml(gemResult.raw || "—");
    geminiOut.innerHTML = html;
  } else {
    geminiOut.textContent = "ไม่ได้ตั้งค่า Gemini API — แสดงผลจากโมเดล Teachable Machine เท่านั้น";
  }
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/* ---------- Image handling ---------- */
function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    toast("กรุณาเลือกไฟล์รูปภาพ", "err");
    return;
  }
  const reader = new FileReader();
  reader.onload = (e) => {
    state.imageDataUrl = e.target.result;
    state.imageMime = file.type;
    preview.src = state.imageDataUrl;
    preview.hidden = false;
    dzEmpty.hidden = true;
    analyzeBtn.disabled = false;
    clearBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

function clearImage() {
  state.imageDataUrl = null;
  state.imageMime = null;
  preview.src = "";
  preview.hidden = true;
  dzEmpty.hidden = false;
  analyzeBtn.disabled = true;
  clearBtn.disabled = true;
  resultContent.hidden = true;
  resultLoading.hidden = true;
  resultEmpty.hidden = false;
}

/* ---------- Settings modal ---------- */
function openSettings() {
  apiKeyInput.value = state.settings.apiKey;
  modelSelect.value = state.settings.model;
  tmUrlInput.value = state.settings.tmUrl;
  pneumoClassInput.value = state.settings.pneumoClasses;
  settingsModal.hidden = false;
}
function closeSettings() { settingsModal.hidden = true; }

async function saveSettings() {
  const prevTmUrl = state.settings.tmUrl;
  state.settings.apiKey = apiKeyInput.value.trim();
  state.settings.model = modelSelect.value;
  state.settings.tmUrl = tmUrlInput.value.trim();
  state.settings.pneumoClasses = pneumoClassInput.value.trim() || "PNEUMONIA";
  saveSettingsToStorage();
  refreshStatusUI();
  closeSettings();
  toast("บันทึกการตั้งค่าแล้ว", "ok");

  if (state.settings.tmUrl && (state.settings.tmUrl !== prevTmUrl || !state.tmModel)) {
    const ok = await loadTeachableMachine();
    if (ok) toast("โหลดโมเดล Teachable Machine สำเร็จ", "ok");
  }
}

/* ---------- Events ---------- */
function bindEvents() {
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); })
  );
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    handleFile(file);
  });

  analyzeBtn.addEventListener("click", analyze);
  clearBtn.addEventListener("click", clearImage);

  $("settingsBtn").addEventListener("click", openSettings);
  $("saveSettings").addEventListener("click", saveSettings);
  document.querySelectorAll("[data-close]").forEach((el) =>
    el.addEventListener("click", closeSettings)
  );
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !settingsModal.hidden) closeSettings();
  });
}

/* ---------- Init ---------- */
async function init() {
  loadSettingsFromStorage();
  bindEvents();
  refreshStatusUI();
  if (state.settings.tmUrl) {
    await loadTeachableMachine();
  }
}

init();
