"use strict";

const byId = (id) => document.getElementById(id);
const text = (id, value) => {
  const element = byId(id);
  if (element) {
    element.textContent = value === undefined || value === null || value === "" ? "N/A" : String(value);
  }
};

function formatBytes(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 B";
  }
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let scaled = bytes;
  let unit = 0;
  while (scaled >= 1024 && unit < units.length - 1) {
    scaled /= 1024;
    unit += 1;
  }
  return `${scaled.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function formatNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toLocaleString() : "N/A";
}

function formatSeconds(micros) {
  const value = Number(micros);
  return Number.isFinite(value) && value > 0 ? `${(value / 1_000_000).toFixed(2)} s` : "0.00 s";
}

async function fetchJson(path, options) {
  const response = await fetch(path, options);
  const raw = await response.text();
  let body = null;
  if (raw) {
    try {
      body = JSON.parse(raw);
    } catch {
      body = { error: { message: raw } };
    }
  }
  if (!response.ok) {
    const message = body && body.error && body.error.message
      ? body.error.message
      : `${response.status} ${response.statusText}`;
    throw new Error(message);
  }
  return body || {};
}

function setConnection(ok, label) {
  const pill = byId("connection");
  pill.textContent = label;
  pill.className = `pill ${ok ? "pill-ok" : "pill-error"}`;
}

function setMessage(id, message, isError) {
  const element = byId(id);
  element.textContent = message;
  element.style.color = isError ? "var(--error)" : "var(--muted)";
}

function mediaLabel(storage) {
  if (!storage) {
    return "Unknown";
  }
  if (storage.media_type === "hdd") {
    return "HDD (Windows reports a seek penalty)";
  }
  if (storage.media_type === "ssd") {
    return "SSD (Windows reports no seek penalty)";
  }
  return "Unknown (Windows did not report a seek penalty)";
}

function populateSettings(settings) {
  const backend = settings.backend || {};
  byId("settings-mode").value = backend.mode || "auto";
  byId("settings-context").value = backend.context_length ?? "";
  byId("settings-resident").value = Math.max(1, Math.round((backend.resident_budget_bytes || 0) / (1024 * 1024)));
  byId("settings-kv").value = Math.max(1, Math.round((backend.kv_budget_bytes || 0) / (1024 * 1024)));
  byId("settings-threads").value = backend.threads ?? "";
  byId("settings-pin").checked = Boolean(backend.pin_output_head);
  byId("settings-fallback").checked = Boolean(backend.allow_fallback);
  setMessage(
    "settings-message",
    settings.requires_unload
      ? "Settings are read-only while a model is loaded. Unload first; the next load uses the saved values."
      : "Settings are saved to the server and applied at the next model load.",
    false,
  );
}

async function loadSettings() {
  try {
    const settings = await fetchJson("/api/settings");
    populateSettings(settings);
  } catch (error) {
    setMessage("settings-message", `Could not read settings: ${error.message}`, true);
  }
}

async function refreshModels() {
  try {
    const list = await fetchJson("/v1/models");
    const select = byId("model-select");
    const previous = select.value;
    select.replaceChildren();
    if (!list.data || list.data.length === 0) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No registered models";
      select.append(option);
      return;
    }
    for (const model of list.data) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.id;
      select.append(option);
    }
    if (list.data.some((model) => model.id === previous)) {
      select.value = previous;
    }
  } catch (error) {
    setMessage("model-message", `Could not read the model list: ${error.message}`, true);
  }
}

async function refreshStatus() {
  const status = await fetchJson("/api/status");
  setConnection(true, `Online · ${status.server_address || "loopback"}`);
  text("backend-status", status.backend_status);
  text("execution-mode", status.execution_mode_label || "Unavailable");
  text("backend-name", status.backend_name);
  text("model-loaded", status.model_loaded ? "Yes" : "No");
  text("generating", status.generating ? "Yes" : "No");
  text("active-model", status.active_model || "None");
  text("execution-note", status.execution_note || "No execution note.");

  const runtime = status.model_runtime || {};
  text("context-length", runtime.context_length ? `${runtime.context_length} tokens` : "N/A");
  text("parameter-count", runtime.parameter_count ? formatNumber(runtime.parameter_count) : "N/A");

  const hardware = status.hardware || {};
  const cpu = hardware.cpu || {};
  const memory = hardware.memory || {};
  const storage = hardware.storage || {};
  text("cpu-model", cpu.model_name);
  text("cpu-features", cpu.feature_summary || [cpu.has_avx ? "AVX" : null, cpu.has_avx2 ? "AVX2" : null].filter(Boolean).join(", ") || "N/A");
  text("ram-available", memory.available_physical_bytes ? formatBytes(memory.available_physical_bytes) : "N/A");
  text("ram-total", memory.total_physical_bytes ? formatBytes(memory.total_physical_bytes) : "N/A");
  text("storage-media", mediaLabel(storage));
  text("storage-disk", storage.physical_disk_number !== null && storage.physical_disk_number !== undefined
    ? `PhysicalDrive${storage.physical_disk_number}`
    : "N/A");
  text("disk-free", storage.free_bytes ? formatBytes(storage.free_bytes) : "N/A");
  text("temperature", Number.isFinite(cpu.temperature_celsius)
    ? `${Number(cpu.temperature_celsius).toFixed(1)} °C`
    : "Temperature unavailable");

  const streaming = status.streaming;
  if (!streaming) {
    text("streaming-availability", "No streaming model is loaded. Native mmap or no model is active.");
    for (const id of [
      "stream-groups", "stream-cache", "stream-evictions", "stream-bytes", "stream-read-time",
      "stream-resident", "stream-budget", "stream-layers", "stream-tokens", "stream-errors",
      "stream-context", "stream-kv",
    ]) {
      text(id, "—");
    }
    return;
  }

  const info = streaming.info || {};
  text("streaming-availability", info.read_strategy || "ZOE-managed streaming is active.");
  text("stream-groups", formatNumber(streaming.groups_loaded));
  text("stream-cache", `${formatNumber(streaming.cache_hits)} / ${formatNumber(streaming.cache_misses)}`);
  text("stream-evictions", formatNumber(streaming.evictions));
  text("stream-bytes", formatBytes(streaming.bytes_read));
  text("stream-read-time", formatSeconds(streaming.read_micros));
  text("stream-resident", `${formatBytes(streaming.resident_bytes)} / ${formatBytes(streaming.peak_resident_bytes)}`);
  text("stream-budget", formatBytes(info.resident_budget_bytes));
  text("stream-layers", formatNumber(streaming.layers_executed));
  text("stream-tokens", formatNumber(streaming.tokens_generated));
  text("stream-errors", `${formatNumber(streaming.read_errors)} / ${formatNumber(streaming.execution_errors)}`);
  text("stream-context", info.effective_context
    ? `${info.effective_context} tokens${info.context_clamped_by_kv_budget ? " (clamped by KV budget)" : ""}`
    : "N/A");
  text("stream-kv", formatBytes(info.kv_bytes));
}

async function refreshAll() {
  try {
    await refreshStatus();
  } catch (error) {
    setConnection(false, `Offline · ${error.message}`);
  }
}

async function saveSettings(event) {
  event.preventDefault();
  const context = byId("settings-context").value.trim();
  const threads = byId("settings-threads").value.trim();
  const payload = {
    mode: byId("settings-mode").value,
    context_length: context === "" ? null : Number(context),
    resident_budget_bytes: Math.round(Number(byId("settings-resident").value) * 1024 * 1024),
    kv_budget_bytes: Math.round(Number(byId("settings-kv").value) * 1024 * 1024),
    pin_output_head: byId("settings-pin").checked,
    allow_fallback: byId("settings-fallback").checked,
    threads: threads === "" ? null : Number(threads),
  };
  try {
    const result = await fetchJson("/api/settings", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
    populateSettings(result);
    setMessage("settings-message", "Settings saved. They apply at the next model load.", false);
  } catch (error) {
    setMessage("settings-message", `Settings were not saved: ${error.message}`, true);
  }
}

async function importModel() {
  const path = byId("import-path").value.trim();
  if (!path) {
    setMessage("model-message", "Enter a local GGUF path first.", true);
    return;
  }
  try {
    const result = await fetchJson("/api/models/import", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ path }),
    });
    setMessage("model-message", `Imported ${result.model_id} (${formatNumber(result.parameter_count)} parameters).`, false);
    await refreshModels();
    await refreshStatus();
  } catch (error) {
    setMessage("model-message", `Import failed: ${error.message}`, true);
  }
}

async function loadModel() {
  const model = byId("model-select").value;
  if (!model) {
    setMessage("model-message", "No registered model is available.", true);
    return;
  }
  setMessage("model-message", `Loading ${model}…`, false);
  try {
    await fetchJson(`/api/models/${encodeURIComponent(model)}/load`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "{}",
    });
    setMessage("model-message", `Load request completed for ${model}.`, false);
    await refreshStatus();
    await loadSettings();
  } catch (error) {
    setMessage("model-message", `Load failed: ${error.message}`, true);
  }
}

async function unloadModel() {
  try {
    await fetchJson("/api/runtime/unload", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "{}",
    });
    setMessage("model-message", "Model unloaded.", false);
    await refreshStatus();
    await loadSettings();
  } catch (error) {
    setMessage("model-message", `Unload failed: ${error.message}`, true);
  }
}

async function sendChat(event) {
  event.preventDefault();
  const user = byId("chat-user").value.trim();
  if (!user) {
    setMessage("chat-message", "Enter a user message first.", true);
    return;
  }
  const messages = [];
  const system = byId("chat-system").value.trim();
  if (system) {
    messages.push({ role: "system", content: system });
  }
  messages.push({ role: "user", content: user });
  const payload = {
    messages,
    max_tokens: Number(byId("chat-max-tokens").value),
    temperature: Number(byId("chat-temperature").value),
    top_p: Number(byId("chat-top-p").value),
    top_k: Number(byId("chat-top-k").value),
  };
  setMessage("chat-message", "Request in flight…", false);
  byId("chat-output").textContent = "";
  try {
    const response = await fetchJson("/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
    const choice = response.choices && response.choices[0];
    const content = choice && choice.message ? choice.message.content : "";
    byId("chat-output").textContent = content;
    setMessage(
      "chat-message",
      `finish_reason=${choice ? choice.finish_reason : "unknown"} · prompt=${response.usage ? response.usage.prompt_tokens : "?"} · completion=${response.usage ? response.usage.completion_tokens : "?"}`,
      false,
    );
  } catch (error) {
    setMessage("chat-message", `Request failed: ${error.message}`, true);
  }
}

byId("refresh").addEventListener("click", refreshAll);
byId("settings-form").addEventListener("submit", saveSettings);
byId("settings-reload").addEventListener("click", loadSettings);
byId("import-model").addEventListener("click", importModel);
byId("load-model").addEventListener("click", loadModel);
byId("unload-model").addEventListener("click", unloadModel);
byId("chat-form").addEventListener("submit", sendChat);

refreshModels();
refreshAll();
loadSettings();
window.setInterval(refreshAll, 2000);
