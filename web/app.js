// Listener UI — render bubbles from WebSocket events.

const stream = document.getElementById("stream");
const statusPill = document.getElementById("statusPill");
const whisperPill = document.getElementById("whisperPill");
const llmPill = document.getElementById("llmPill");
const micInd = document.getElementById("micInd");
const sysInd = document.getElementById("sysInd");
const histInd = document.getElementById("histInd");
const endpointPill = document.getElementById("endpoint");
const liveDot = document.getElementById("liveDot");
const statsEl = document.getElementById("stats");
const latencyEl = document.getElementById("latencyStats");
const settingsBtn = document.getElementById("settingsBtn");
const settingsModal = document.getElementById("settingsModal");
const closeSettings = document.getElementById("closeSettings");
const closeSettings2 = document.getElementById("closeSettings2");
const modalBody = document.getElementById("modalBody");
const emptyHint = document.getElementById("emptyHint");
const emptyMeta = document.getElementById("emptyMeta");

const turns = new Map();
let stmtCount = 0;
let whisperMsTotal = 0, whisperMsCount = 0;
let ollamaMsTotal = 0, ollamaMsCount = 0;
const ollamaStartTimes = new Map();
let lastConfig = null;

function fmtTime(ts) {
  const d = ts ? new Date(ts * 1000) : new Date();
  return d.toLocaleTimeString([], { hour12: false });
}
function autoScroll() {
  const nearBottom = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 120;
  if (nearBottom) stream.scrollTop = stream.scrollHeight;
}
function hideEmpty() { emptyHint.classList.add("hidden"); }

function getOrCreateTurn(id, source) {
  if (turns.has(id)) return turns.get(id);
  hideEmpty();
  const root = document.createElement("div");
  root.className = "turn";

  const meta = document.createElement("div");
  meta.className = "meta";
  const tag = document.createElement("span");
  tag.className = "src-tag " + (source === "sys" ? "src-sys" : "src-mic");
  tag.textContent = (source || "mic").toUpperCase();
  const ts = document.createElement("span");
  ts.textContent = fmtTime();
  const detail = document.createElement("span");
  detail.className = "detail";
  meta.append(tag, ts, detail);

  const whisper = document.createElement("div");
  whisper.className = "bubble whisper pending";
  whisper.innerHTML = '<div class="label">Transcription</div><div class="text">listening</div>';

  root.append(meta, whisper);
  stream.appendChild(root);
  const turn = { root, meta, detail, whisper, ollama: null, ollamaMeta: null, ollamaText: null, augmentBuf: "" };
  turns.set(id, turn);
  autoScroll();
  return turn;
}

function setWhisperFinal(turn, ev) {
  turn.whisper.classList.remove("pending");
  turn.whisper.innerHTML = '<div class="label">Transcription</div>';
  const text = document.createElement("div");
  text.textContent = ev.text;
  turn.whisper.appendChild(text);
  turn.detail.textContent = `· ${(ev.duration_ms / 1000).toFixed(1)}s audio · ${ev.transcribe_ms}ms transcribe`;
  stmtCount += 1;
  whisperMsTotal += ev.transcribe_ms; whisperMsCount += 1;
  refreshStats();
}

function ensureOllamaBubble(turn, id, model, timestamp) {
  if (turn.ollama) return;

  // meta line above the bubble, mirrors whisper meta
  turn.ollamaMeta = document.createElement("div");
  turn.ollamaMeta.className = "meta ollama-meta";
  turn.ollamaMeta.innerHTML = `
    <span class="src-tag src-llm" title="${(model || "").replace(/"/g, "&quot;")}">${model || "llm"}</span>
    <span>${fmtTime(timestamp)}</span>
    <span class="ollama-stats stat-pending">· streaming…</span>
  `;
  turn.root.appendChild(turn.ollamaMeta);

  turn.ollama = document.createElement("div");
  turn.ollama.className = "bubble ollama thinking";
  turn.ollama.innerHTML = '<div class="label">Context</div><div class="augment-line"></div>';
  turn.ollamaText = turn.ollama.querySelector(".augment-line");
  turn.root.appendChild(turn.ollama);
  ollamaStartTimes.set(id, performance.now());
  autoScroll();
}

function removeOllamaBubble(turn) {
  if (turn.ollama) { turn.ollama.remove(); turn.ollama = null; turn.ollamaText = null; }
  if (turn.ollamaMeta) { turn.ollamaMeta.remove(); turn.ollamaMeta = null; }
}

function updateOllamaStats(turn, stats) {
  if (!turn.ollamaMeta || !stats) return;
  const statsEl = turn.ollamaMeta.querySelector(".ollama-stats");
  if (!statsEl) return;
  const totalS = (stats.total_ms / 1000).toFixed(2);
  const promptMs = stats.prompt_ms;
  const genS = (stats.gen_ms / 1000).toFixed(2);
  const parts = [
    `${totalS}s total`,
    `${promptMs}ms prompt`,
    `${genS}s gen`,
    `${stats.prompt_tokens} pt`,
    `${stats.gen_tokens} gt`,
    `${stats.gen_tps} gen tok/s`,
    `${stats.prompt_tps} prompt tok/s`,
    `${stats.total_tps} total tok/s`,
  ];
  statsEl.classList.remove("stat-pending");
  statsEl.textContent = "· " + parts.join(" · ");
}

function inlineMd(s) {
  const esc = s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return esc.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}
function renderMarkdownBullets(text) {
  const lines = text.split(/\r?\n/);
  const out = [];
  let listOpen = false;
  for (const raw of lines) {
    const line = raw.trim();
    const m = line.match(/^[-*•·]\s+(.*)$/);
    if (m) {
      if (!listOpen) { out.push("<ul>"); listOpen = true; }
      out.push("<li>" + inlineMd(m[1]) + "</li>");
    } else if (line === "") {
      if (listOpen) { out.push("</ul>"); listOpen = false; }
    } else {
      if (listOpen) { out.push("</ul>"); listOpen = false; }
      out.push("<p>" + inlineMd(line) + "</p>");
    }
  }
  if (listOpen) out.push("</ul>");
  return out.join("");
}

function appendAugmentToken(turn, token) {
  turn.augmentBuf += token;
  turn.ollama.classList.remove("thinking");
  turn.ollamaText.innerHTML = renderMarkdownBullets(turn.augmentBuf);
  autoScroll();
}

function refreshStats() {
  statsEl.textContent = `statements: ${stmtCount}`;
  const wAvg = whisperMsCount ? Math.round(whisperMsTotal / whisperMsCount) : null;
  const oAvg = ollamaMsCount ? Math.round(ollamaMsTotal / ollamaMsCount) : null;
  latencyEl.textContent =
    `whisper avg: ${wAvg !== null ? wAvg + "ms" : "—"}    ollama avg: ${oAvg !== null ? oAvg + "ms" : "—"}`;
}

function applyConfig(cfg) {
  lastConfig = cfg;
  const wSuffix = cfg.transcribe.provider === "openai_compatible"
    ? "(remote)"
    : `(${cfg.transcribe.device}/${cfg.transcribe.compute_type})`;
  whisperPill.textContent = `whisper: ${cfg.transcribe.model} ${wSuffix}`;
  llmPill.textContent = `llm: ${cfg.llm.model}`;
  setToggleState(micInd, !!cfg.audio.mic_enabled);
  setToggleState(sysInd, !!cfg.audio.sys_enabled);
  setToggleState(histInd, (cfg.llm.history_size || 0) > 0);
  emptyMeta.textContent =
    `whisper ${cfg.transcribe.model}  ·  ${cfg.llm.model} @ ${cfg.llm.endpoint}  ·  pause ${cfg.audio.pause_ms}ms · min ${cfg.audio.min_statement_ms}ms`;
}

function setToggleState(el, on) {
  el.classList.toggle("on", on);
  el.classList.toggle("off", !on);
  el.classList.remove("busy");
}

async function toggleSource(source, el) {
  if (!lastConfig) return;
  const wasOn = el.classList.contains("on");
  const target = !wasOn;
  el.classList.add("busy");
  try {
    const r = await fetch("/api/audio/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source, enabled: target }),
    });
    if (!r.ok) {
      const txt = await r.text();
      throw new Error(`HTTP ${r.status}: ${txt}`);
    }
    // Server will broadcast a config event with the new state.
  } catch (e) {
    console.error("toggle failed:", e);
    setToggleState(el, wasOn);  // revert
    alert(`Couldn't toggle ${source}: ${e.message || e}`);
  }
}

micInd.onclick = () => toggleSource("mic", micInd);
sysInd.onclick = () => toggleSource("sys", sysInd);

async function toggleHistory() {
  if (!lastConfig) return;
  const wasOn = histInd.classList.contains("on");
  const target = !wasOn;
  histInd.classList.add("busy");
  try {
    const r = await fetch("/api/llm/history", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: target }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}: ${await r.text()}`);
    // Server broadcasts a config event with the new state.
  } catch (e) {
    console.error("history toggle failed:", e);
    setToggleState(histInd, wasOn);
    alert(`Couldn't toggle history: ${e.message || e}`);
  }
}
histInd.onclick = toggleHistory;

function renderConfigModal(cfg) {
  if (!cfg) { modalBody.textContent = "no config received yet."; return; }
  const row = (k, v) => `<div class="cfg-row"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  const sec = (title, rows) => `<div class="cfg-section"><h3>${title}</h3>${rows}</div>`;
  const isRemote = cfg.transcribe.provider === "openai_compatible";
  const providerLabel = isRemote
    ? `remote · OpenAI-compatible`
    : "local · faster-whisper";
  const transcribeRows = [
    row("Provider", providerLabel),
    `<div class="cfg-row"><div class="k">Model</div><div class="v" id="whisperModelCell">
       <select id="whisperModelSelect" disabled><option>${cfg.transcribe.model}</option></select>
       <div class="swap-status" id="whisperSwapStatus">loading available models…</div>
     </div></div>`,
  ];
  if (isRemote) {
    transcribeRows.push(row("Endpoint", cfg.transcribe.endpoint || "(unset)"));
  } else {
    transcribeRows.push(row("Device", cfg.transcribe.device));
    transcribeRows.push(row("Compute type", cfg.transcribe.compute_type));
  }
  transcribeRows.push(row("Language", cfg.transcribe.language));
  transcribeRows.push(row("Initial prompt", `<pre class="cfg-prompt">${(cfg.transcribe.initial_prompt || "(none)").replace(/</g,"&lt;")}</pre>`));

  modalBody.innerHTML =
    sec("Transcription", transcribeRows.join("")) +
    sec("LLM augmentation", [
      row("Provider",  cfg.llm.provider),
      row("Endpoint",  cfg.llm.endpoint),
      `<div class="cfg-row"><div class="k">Model</div><div class="v" id="llmModelCell">
         <select id="llmModelSelect" disabled><option>${cfg.llm.model}</option></select>
         <div class="swap-status" id="llmSwapStatus">loading available models…</div>
       </div></div>`,
      row("Thinking",  cfg.llm.think ? "enabled" : "disabled"),
      row("Max tokens", cfg.llm.max_tokens),
    ].join("")) +
    sec("Audio &amp; VAD", [
      row("Mic enabled",         String(cfg.audio.mic_enabled)),
      row("System audio",        cfg.audio.sys_enabled ? "enabled" : "disabled"),
      row("Pause threshold",     cfg.audio.pause_ms + " ms"),
      row("Min statement",       cfg.audio.min_statement_ms + " ms"),
      row("Max statement",       (cfg.audio.max_statement_ms / 1000).toFixed(1) + " s"),
      row("VAD threshold",       cfg.audio.vad_threshold),
    ].join("")) +
    sec("System prompt (LLM)",
      `<pre class="cfg-prompt">${(cfg.system_prompt || "").replace(/</g,"&lt;")}</pre>`
    );
  hydrateLLMSelect(cfg.llm.model);
  hydrateWhisperSelect(cfg.transcribe.model);
}

async function hydrateWhisperSelect(currentModel) {
  const select = document.getElementById("whisperModelSelect");
  const status = document.getElementById("whisperSwapStatus");
  if (!select || !status) return;
  try {
    const r = await fetch("/api/whisper/models");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    select.innerHTML = "";
    for (const m of data.models) {
      const opt = document.createElement("option");
      opt.value = m.name;
      const parts = [];
      if (m.size_mb) {
        parts.push(m.size_mb >= 1000 ? (m.size_mb / 1000).toFixed(1) + " GB" : m.size_mb + " MB");
      }
      if (m.tier) parts.push(m.tier);
      const meta = parts.length ? ` (${parts.join(" · ")})` : "";
      const statusBadge =
        m.status === "loaded"     ? "✓ loaded" :
        m.status === "cached"     ? "✓ cached" :
        m.status === "incomplete" ? "↻ partial" :
                                    "⬇ download";
      opt.textContent = `${m.name}${meta}  ${statusBadge}`;
      if (m.name === (data.current || currentModel)) opt.selected = true;
      select.appendChild(opt);
    }
    select.disabled = false;
    const provLabel = data.provider === "openai_compatible" ? "remote" : "local";
    status.textContent = `${data.models.length} ${provLabel} models available`;
    status.className = "swap-status";
    select.onchange = async () => applyWhisperModel(select.value, select, status);
  } catch (e) {
    status.textContent = "could not fetch model list: " + (e.message || e);
    status.className = "swap-status err";
  }
}

async function applyWhisperModel(model, select, status) {
  const prev = select.value;
  // Detect if download will happen and warn the user.
  const opt = Array.from(select.options).find(o => o.value === model);
  const willDownload = opt && /download/i.test(opt.textContent);
  if (willDownload) {
    const sizeMatch = opt.textContent.match(/\(([^)]+)\)/);
    const sizeStr = sizeMatch ? sizeMatch[1] : "(unknown)";
    if (!confirm(`Switching to ${model} will download ${sizeStr}. Continue?`)) {
      // Revert to current
      const current = lastConfig && lastConfig.transcribe.model;
      if (current) select.value = current;
      return;
    }
  }
  select.disabled = true;
  status.textContent = `switching to ${model}…`;
  status.className = "swap-status";
  try {
    const r = await fetch("/api/whisper/model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}: ${await r.text()}`);
    status.textContent = `active: ${model}`;
    status.className = "swap-status ok";
  } catch (e) {
    status.textContent = "failed: " + (e.message || e);
    status.className = "swap-status err";
    select.value = prev;
  } finally {
    select.disabled = false;
  }
}

async function hydrateLLMSelect(currentModel) {
  const select = document.getElementById("llmModelSelect");
  const status = document.getElementById("llmSwapStatus");
  if (!select || !status) return;
  try {
    const r = await fetch("/api/llm/models");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    const models = data.models || [];
    const cur = data.current || currentModel;
    select.innerHTML = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.name;
      const meta = [m.param_size, m.size_gb ? `${m.size_gb} GB` : null].filter(Boolean).join(" · ");
      opt.textContent = meta ? `${m.name}  (${meta})` : m.name;
      if (m.name === cur) opt.selected = true;
      select.appendChild(opt);
    }
    select.disabled = false;
    status.textContent = `${models.length} models available`;
    status.className = "swap-status";
    select.onchange = async () => applyLLMModel(select.value, select, status);
  } catch (e) {
    status.textContent = "could not reach Ollama: " + (e.message || e);
    status.className = "swap-status err";
  }
}

async function applyLLMModel(model, select, status) {
  const prev = select.value;
  select.disabled = true;
  status.textContent = `switching to ${model}…`;
  status.className = "swap-status";
  try {
    const r = await fetch("/api/llm/model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}: ${await r.text()}`);
    status.textContent = `active: ${model}`;
    status.className = "swap-status ok";
  } catch (e) {
    status.textContent = "failed: " + (e.message || e);
    status.className = "swap-status err";
    select.value = prev;
  } finally {
    select.disabled = false;
  }
}

function openSettings()  { renderConfigModal(lastConfig); settingsModal.classList.remove("hidden"); }
function closeSettingsFn() { settingsModal.classList.add("hidden"); }
settingsBtn.onclick = openSettings;
closeSettings.onclick = closeSettingsFn;
closeSettings2.onclick = closeSettingsFn;
settingsModal.onclick = (e) => { if (e.target === settingsModal) closeSettingsFn(); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSettingsFn(); });

function handleEvent(ev) {
  switch (ev.type) {
    case "config": applyConfig(ev); break;
    case "status": {
      statusPill.textContent = ev.msg;
      statusPill.className = "pill " + (ev.level === "error" ? "bad" : (/ready/i.test(ev.msg) ? "ok" : "warn"));
      if (/ready/i.test(ev.msg)) liveDot.classList.add("live");
      break;
    }
    case "pending":           getOrCreateTurn(ev.id, ev.source); break;
    case "transcript":        setWhisperFinal(getOrCreateTurn(ev.id, ev.source), ev); break;
    case "transcript_drop": {
      const t = turns.get(ev.id); if (t) { t.root.remove(); turns.delete(ev.id); }
      break;
    }
    case "transcript_error": {
      const t = turns.get(ev.id); if (!t) return;
      t.whisper.classList.remove("pending");
      t.whisper.classList.add("error");
      t.whisper.innerHTML = '<div class="label">Transcribe error</div>' + inlineMd(ev.msg);
      break;
    }
    case "augment_start": {
      const t = turns.get(ev.id); if (!t) return;
      ensureOllamaBubble(t, ev.id, ev.model, ev.timestamp);
      break;
    }
    case "augment_token": {
      const t = turns.get(ev.id); if (!t) return;
      ensureOllamaBubble(t, ev.id, lastConfig && lastConfig.llm.model, undefined);
      appendAugmentToken(t, ev.token);
      break;
    }
    case "augment_end": {
      const t = turns.get(ev.id); if (!t) return;
      if (ev.no_context) {
        removeOllamaBubble(t);
        ollamaStartTimes.delete(ev.id);
      } else {
        updateOllamaStats(t, ev.stats);
        if (ev.stats && ev.stats.total_ms) {
          ollamaMsTotal += ev.stats.total_ms;
          ollamaMsCount += 1;
          refreshStats();
        }
        ollamaStartTimes.delete(ev.id);
      }
      break;
    }
    case "augment_error": {
      const t = turns.get(ev.id); if (!t) return;
      ensureOllamaBubble(t, ev.id, lastConfig && lastConfig.llm.model, undefined);
      t.ollama.classList.remove("thinking");
      t.ollama.classList.add("error");
      t.ollama.innerHTML = '<div class="label">Augment error</div>' + inlineMd(ev.msg);
      const statsEl = t.ollamaMeta && t.ollamaMeta.querySelector(".ollama-stats");
      if (statsEl) { statsEl.classList.remove("stat-pending"); statsEl.textContent = "· error"; }
      break;
    }
  }
}

function connect() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.host}/ws`;
  endpointPill.textContent = "ws: " + location.host;
  const ws = new WebSocket(url);
  ws.onopen = () => {
    statusPill.textContent = "connected";
    statusPill.className = "pill ok";
  };
  ws.onmessage = (m) => {
    try { handleEvent(JSON.parse(m.data)); } catch (e) { console.error(e, m.data); }
  };
  ws.onclose = () => {
    statusPill.textContent = "disconnected — retrying…";
    statusPill.className = "pill bad";
    liveDot.classList.remove("live");
    setTimeout(connect, 1500);
  };
  ws.onerror = () => { try { ws.close(); } catch {} };
}
connect();
