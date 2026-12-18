/* Layer 1 - Frontend logic: talks to the Flask REST API with fetch() */
"use strict";

const API_URL = "correct";                // relative URL: works at / and behind a Jupyter proxy prefix
const SAMPLE = [
  "She go to college every day.", "He have completed the assignment.", "They was playing cricket.",
  "I am interested on NLP.", "Each student have submitted the report.",
  "The results of the experiment is significant.", "She discussed about the research proposal.",
  "He bought an university book.", "I have seen him yesterday.", "The students completed their assignments."
].join(" ");

const CHIP_CLASS = {
  "Subject-verb agreement": "c-sva", "Verb tense and aspect": "c-tense", "Article and determiner": "c-det",
  "Preposition": "c-prep", "Pronoun agreement": "c-pron", "Word order": "c-wo", "Singular/plural noun": "c-num",
};

const $ = (id) => document.getElementById(id);
const els = {
  input: $("inputText"), check: $("checkBtn"), clear: $("clearBtn"), sample: $("sampleBtn"),
  engine: $("engine"), alert: $("alert"), results: $("results"), summary: $("summary"),
  placeholder: $("placeholder"), loading: $("loading"), count: $("charCount"),
  onlyErrors: $("onlyErrors"), copy: $("copyBtn"), full: $("fullText"), fullBody: $("fullTextBody"),
  status: $("status"), statusText: $("statusText"),
};
let lastResponse = null;

/* ---------------- helpers ---------------- */
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function showAlert(msg, kind = "error") {
  els.alert.textContent = msg;
  els.alert.className = "alert" + (kind === "info" ? " info" : "");
  els.alert.hidden = false;
}
function hideAlert() { els.alert.hidden = true; }
function chip(cat) { return `<span class="chip ${CHIP_CLASS[cat] || ""}">${escapeHtml(cat)}</span>`; }

/** Wrap character ranges of `text` in <mark class=cls>; empty ranges (insertion points) get a caret. */
function highlight(text, ranges, cls) {
  const sorted = [...ranges].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let html = "", pos = 0;
  for (const [s, e] of sorted) {
    if (s < pos) continue;                 // skip overlaps
    html += escapeHtml(text.slice(pos, s));
    if (e > s) html += `<mark class="${cls}">${escapeHtml(text.slice(s, e))}</mark>`;
    else if (cls === "del") html += `<mark class="gap" title="something is missing here">^</mark>`;
    pos = Math.max(pos, e);
  }
  return html + escapeHtml(text.slice(pos));
}

function validateResponse(data) {
  if (!data || !Array.isArray(data.results)) throw new Error("The server returned an invalid response (no 'results' list).");
  for (const r of data.results) {
    if (typeof r.original !== "string" || typeof r.corrected !== "string") {
      throw new Error("The server returned an invalid result item.");
    }
  }
  return data;
}

/* ---------------- rendering ---------------- */
function render(data) {
  lastResponse = data;
  els.placeholder.hidden = true;
  els.copy.disabled = false;

  const withErr = data.results.filter((r) => r.has_error).length;
  const cats = new Set(data.results.flatMap((r) => r.categories || []));
  els.summary.innerHTML = `
    <div class="stat"><b>${data.num_sentences}</b><span>sentences</span></div>
    <div class="stat"><b>${withErr}</b><span>with errors</span></div>
    <div class="stat"><b>${data.results.reduce((n, r) => n + (r.errors || []).length, 0)}</b><span>corrections</span></div>
    <div class="stat"><b>${(data.processing_ms / 1000).toFixed(2)}s</b><span>${escapeHtml(data.engine)} engine</span></div>`;
  els.summary.hidden = false;

  els.fullBody.textContent = data.corrected_text;
  els.full.hidden = data.results.length < 2;

  const only = els.onlyErrors.checked;
  els.results.innerHTML = data.results.map((r, i) => {
    if (only && !r.has_error) return "";
    const errs = r.errors || [];
    const head = r.has_error
      ? [...new Set(errs.map((e) => e.category))].map(chip).join(" ")
      : `<span class="badge-ok">No error found</span>`;
    const rows = errs.map((e) => `
      <tr>
        <td><mark class="del">${escapeHtml(e.original_text || "∅")}</mark><span class="arrow">→</span><mark class="ins">${escapeHtml(e.corrected_text || "∅")}</mark></td>
        <td>${chip(e.category)}</td>
        <td>${escapeHtml(e.explanation)}</td>
        <td class="src">${escapeHtml(e.source)}</td>
      </tr>`).join("");
    return `
      <li class="sent ${r.has_error ? "err" : "ok"}">
        <div class="sent-head"><span class="sent-no">Sentence ${i + 1}</span><span>${head}</span></div>
        <div class="row"><span class="lab">Original</span><span>${highlight(r.original, errs.map((e) => e.original_offsets), "del")}</span></div>
        <div class="row"><span class="lab">Corrected</span><span>${highlight(r.corrected, errs.map((e) => e.corrected_offsets), "ins")}</span></div>
        ${errs.length ? `<table class="errs"><thead><tr><th>Error → correction</th><th>Category</th><th>Explanation / suggestion</th><th>Source</th></tr></thead><tbody>${rows}</tbody></table>` : ""}
      </li>`;
  }).join("");
  if (only && withErr === 0) {
    els.results.innerHTML = `<li class="sent ok"><span class="badge-ok">No grammatical errors found in any sentence.</span></li>`;
  }
}

/* ---------------- API call ---------------- */
async function checkGrammar() {
  hideAlert();
  const text = els.input.value.trim();
  if (!text) {                                     // empty-input handling (client side)
    showAlert("Please enter at least one English sentence before clicking “Check Grammar”.", "info");
    els.input.focus();
    return;
  }
  els.check.disabled = true;
  els.loading.hidden = false;
  els.placeholder.hidden = true;
  els.results.innerHTML = "";
  els.summary.hidden = true;
  els.full.hidden = true;
  try {
    const resp = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Accept": "application/json" },
      body: JSON.stringify({ text, engine: els.engine.value }),
    });
    let data;
    try { data = await resp.json(); }
    catch { throw new Error(`The server returned an invalid (non-JSON) response (HTTP ${resp.status}).`); }
    if (!resp.ok) throw new Error(data.error || `Request failed with HTTP ${resp.status}.`);
    render(validateResponse(data));
  } catch (err) {
    const msg = err instanceof TypeError
      ? "Cannot reach the grammar-checking server. Make sure the Flask backend is running (python app.py) and try again."
      : err.message;
    showAlert(msg);
    els.placeholder.hidden = false;
  } finally {
    els.check.disabled = false;
    els.loading.hidden = true;
  }
}

function clearAll() {
  els.input.value = "";
  els.results.innerHTML = "";
  els.summary.hidden = true;
  els.full.hidden = true;
  els.placeholder.hidden = false;
  els.copy.disabled = true;
  lastResponse = null;
  hideAlert();
  updateCount();
  els.input.focus();
}

function updateCount() { els.count.textContent = `${els.input.value.length} / 5000`; }

async function checkHealth() {
  try {
    const r = await fetch("health");
    if (!r.ok) throw new Error();
    els.status.className = "status ok";
    els.statusText.textContent = "Backend connected";
  } catch {
    els.status.className = "status down";
    els.statusText.textContent = "Backend offline";
  }
}

/* ---------------- events ---------------- */
els.check.addEventListener("click", checkGrammar);
els.clear.addEventListener("click", clearAll);
els.sample.addEventListener("click", () => { els.input.value = SAMPLE; updateCount(); hideAlert(); });
els.input.addEventListener("input", updateCount);
els.input.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) checkGrammar(); });
els.onlyErrors.addEventListener("change", () => lastResponse && render(lastResponse));
els.copy.addEventListener("click", async () => {
  if (!lastResponse) return;
  try { await navigator.clipboard.writeText(lastResponse.corrected_text); els.copy.textContent = "Copied ✓"; }
  catch { els.copy.textContent = "Copy failed"; }
  setTimeout(() => (els.copy.textContent = "Copy corrected text"), 1500);
});
checkHealth();
