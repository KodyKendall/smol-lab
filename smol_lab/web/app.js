"use strict";
/* smol-lab UI: plain JS, no build step. Every view talks to the same API that any
   OpenAI client uses (/v1/...), plus the lab endpoints (/api/...). */

// ------------------------------------------------------------------ helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = {
  ms: (v) => v == null ? "–" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : Math.round(v) + " ms",
  n: (v) => v == null ? "–" : Number(v).toLocaleString(),
  pct: (p) => (p * 100).toFixed(p < 0.01 ? 2 : 1) + "%",
  mb: (v) => v == null ? "–" : v >= 1000 ? (v / 1000).toFixed(2) + " GB" : v.toFixed(1) + " MB",
  tps: (v) => v == null ? "–" : Math.round(v) + " tok/s",
  ago: (t) => { const s = Date.now() / 1000 - t; return s < 60 ? Math.round(s) + "s ago" : s < 3600 ? Math.round(s / 60) + "m ago" : s < 86400 ? Math.round(s / 3600) + "h ago" : new Date(t * 1000).toLocaleDateString(); },
};
const store = {
  get(k, d) { try { const v = localStorage.getItem("smol-lab:" + k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("smol-lab:" + k, JSON.stringify(v)); } catch { /* private mode */ } },
};
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

async function api(path, body, opts = {}) {
  const r = await fetch(path, body !== undefined
    ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), ...opts }
    : opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error?.message || r.statusText);
  return j;
}

/** POST and parse an OpenAI-style Server-Sent-Events stream. */
async function* sse(path, body, signal) {
  const r = await fetch(path, { method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify(body), signal });
  if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error?.message || r.statusText); }
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const event = buf.slice(0, i); buf = buf.slice(i + 2);
      for (const line of event.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const data = line.slice(6);
        if (data === "[DONE]") return;
        const j = JSON.parse(data);
        if (j.error) throw new Error(j.error.message);
        yield j;
      }
    }
  }
}

// ------------------------------------------------------------------ shared rendering
const SEG_NAMES = { system: "System", tools: "Tool definitions", user: "User", assistant: "Assistant",
  tool: "Tool results", generation_prompt: "Generation prompt", prefill: "Prefill", prompt: "Prompt", other: "Other" };
const isSpecial = (t) => /^<\|[^|]+\|>$/.test(t);

function tokSpan(text, { cls = "", attrs = "", style = "" } = {}) {
  const special = isSpecial(text);
  let shown = esc(text);
  if (!special) shown = shown.replace(/\n/g, '<span class="muted">↵</span>\n');
  if (!shown) shown = '<span class="muted">∅</span>';
  return `<span class="tok ${special ? "special" : ""} ${cls}" ${attrs} style="${style}">${shown}</span>`;
}

/** Rendered prompt text with special tokens shown as pills. */
function highlightSpecial(text) {
  return text.split(/(<\|[^|]+\|>)/).map((p) => isSpecial(p) ? tokSpan(p) : esc(p)).join("");
}

function ctxBar(segments, ctx) {
  const limit = ctx.context_limit;
  const w = (n) => Math.max(0, (n / limit) * 100);
  const segs = segments.map((s) => `<div class="seg-${s.kind}" style="width:${w(s.tokens)}%"
      title="${esc((s.label || SEG_NAMES[s.kind] || s.kind) + ": " + s.tokens + " tokens")}"></div>`).join("");
  const reserve = `<div class="reserve" style="width:${w(ctx.max_new_tokens)}%" title="Reserved for the reply: ${ctx.max_new_tokens} tokens (max_tokens)"></div>`;
  const kinds = [...new Set(segments.map((s) => s.kind))];
  const legend = kinds.map((k) => {
    const n = segments.filter((s) => s.kind === k).reduce((a, s) => a + s.tokens, 0);
    return `<span><i class="seg-${k}"></i>${SEG_NAMES[k] || k} <b>${fmt.n(n)}</b></span>`;
  }).join("") + `<span><i class="reserve" style="background:var(--border)"></i>Reserved for reply <b>${fmt.n(ctx.max_new_tokens)}</b></span>`;
  return `<div class="ctxbar">${segs}${reserve}</div><div class="legend">${legend}</div>`;
}

function ctxSummary(ctx) {
  const used = ctx.prompt_tokens + ctx.max_new_tokens;
  const over = used > ctx.context_limit;
  return `<span class="${over ? "bad" : ""}"><b>${fmt.n(ctx.prompt_tokens)}</b> prompt + ${fmt.n(ctx.max_new_tokens)} reply
    = ${fmt.n(used)} / ${fmt.n(ctx.context_limit)} tokens</span>
    <span class="muted"> · KV cache ≈ ${fmt.mb(ctx.kv_cache_mb_prompt)} now, ${fmt.mb(ctx.kv_cache_mb_at_limit)} if full
    (${fmt.n(ctx.kv_bytes_per_token)} bytes/token)</span>`;
}

/** Token text with invisible characters made visible: spaces as ␣, newlines as \n. */
const visible = (t) => JSON.stringify(t).slice(1, -1).replace(/ /g, "␣");
const probColor = (p) => `hsla(${Math.round(120 * p)}, 75%, 48%, ${0.16 + 0.22 * (1 - p)})`;

function barsHtml(rows, { chosenId = null, clickable = false } = {}) {
  const max = Math.max(...rows.map((r) => r.p), 1e-9);
  return `<div class="bars">${rows.map((r, i) => `
    <div class="bar ${r.id === chosenId ? "chosen" : ""} ${clickable ? "click" : ""}" data-i="${i}">
      <span class="lab" title="${esc(JSON.stringify(r.text))} · id ${r.id}">${esc(visible(r.text)) || "∅"}</span>
      <span class="track"><span class="fill" style="display:block;width:${(r.p / max) * 100}%"></span></span>
      <span class="num">${fmt.pct(r.p)}</span>
    </div>`).join("")}</div>`;
}

// popover for token alternatives
const pop = $("#pop");
function showPop(anchor, html) {
  pop.innerHTML = html; pop.hidden = false;
  const r = anchor.getBoundingClientRect();
  const left = Math.min(window.scrollX + r.left, window.scrollX + document.documentElement.clientWidth - pop.offsetWidth - 12);
  pop.style.left = Math.max(8, left) + "px";
  pop.style.top = window.scrollY + r.bottom + 6 + "px";
}
document.addEventListener("click", (e) => {
  if (!pop.hidden && !pop.contains(e.target) && !e.target.closest(".tok.prob")) {
    pop.hidden = true; $$(".tok.sel").forEach((t) => t.classList.remove("sel"));
  }
});

function tokenAltHtml(tok) {
  const rows = tok.top.map(([id, lp, text]) => ({ id, text, p: Math.exp(lp) }));
  if (!rows.some((r) => r.id === tok.id)) rows.push({ id: tok.id, text: tok.text, p: Math.exp(tok.logprob) });
  return `<div class="small muted" style="margin-bottom:6px">Chosen token <b class="mono">${esc(visible(tok.text)) || "∅"}</b>
    (id ${tok.id}) had probability <b>${fmt.pct(Math.exp(tok.logprob))}</b>. The model's top candidates:</div>
    ${barsHtml(rows, { chosenId: tok.id })}
    <div class="hint" style="margin-top:6px">Raw model probabilities, before temperature/top-p were applied.</div>`;
}

let models = [];
const modelOpts = (sel, filter = () => true) => models.filter(filter).map((m) =>
  `<option value="${m.id}" ${m.id === sel ? "selected" : ""}>${m.id} · ${m.stage}</option>`).join("");

// ------------------------------------------------------------------ router
let active = { abort: null };
const routes = { chat: viewChat, next: viewNext, compare: viewCompare, tokenizer: viewTokenizer,
  runs: viewRuns, about: viewAbout };

function route() {
  active.abort?.abort();
  active = { abort: null };
  pop.hidden = true;
  const [, name = "chat", arg] = location.hash.split("/");
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === name));
  const view = $("#view");
  view.innerHTML = "";
  if (name === "runs" && arg) return viewInspect(view, arg);
  (routes[name] || viewChat)(view);
}
window.addEventListener("hashchange", route);

async function pollHealth() {
  const el = $("#status");
  try {
    const h = await api("/health");
    el.className = "status ok";
    el.textContent = h.loaded.length ? `loaded: ${h.loaded.join(", ")}` : "online";
  } catch { el.className = "status bad"; el.textContent = "server offline"; }
}

// ================================================================== CHAT
const CHAT_DEFAULTS = { model: "smollm3", system: "", temperature: "", top_p: "", max_tokens: 1024,
  context_limit: 4096, truncation: "drop_oldest", think: false, tools: [], tool_choice: "auto", autorun: true };

function viewChat(view) {
  const st = store.get("chat", { messages: [], settings: {} });
  st.settings = { ...CHAT_DEFAULTS, ...st.settings };
  const S = st.settings;
  let toolDefs = [];
  const save = () => store.set("chat", st);

  view.innerHTML = `
  <div class="chat-layout">
    <section class="chat-main">
      <div class="messages" id="msgs"></div>
      <div class="composer">
        <div class="panel" style="padding:10px">
          <div id="ctx" class="small"></div>
          <details id="promptview" style="margin-top:6px"><summary>Show the exact prompt the model will see</summary>
            <div class="tokens scroll" id="prompttext" style="margin-top:6px"></div></details>
          <div class="box" style="margin-top:8px">
            <textarea id="input" rows="2" placeholder="Message SmolLM3… (Enter to send, Shift+Enter for a new line)"></textarea>
            <button class="primary" id="send">Send</button>
          </div>
          <div class="row small" style="margin-top:6px">
            <button id="newchat">New chat</button>
            <span class="muted" id="hintline"></span>
          </div>
        </div>
      </div>
    </section>
    <aside class="panel stack" id="settings">
      <div>
        <label class="field"><span>Model</span><select id="s-model">${modelOpts(S.model)}</select></label>
        <div class="hint" id="model-desc"></div>
      </div>
      <label class="field"><span>System prompt <em>optional</em></span>
        <textarea id="s-system" rows="3" placeholder="Empty = the chat template inserts its default system prompt">${esc(S.system)}</textarea></label>
      <label class="check"><input type="checkbox" id="s-think" ${S.think ? "checked" : ""}> Reasoning (&lt;think&gt;)</label>
      <div class="row">
        <label class="field" style="flex:1"><span>Temperature</span><input id="s-temp" type="number" step="0.1" min="0" max="2" placeholder="default" value="${esc(S.temperature)}"></label>
        <label class="field" style="flex:1"><span>top_p</span><input id="s-topp" type="number" step="0.05" min="0" max="1" placeholder="default" value="${esc(S.top_p)}"></label>
      </div>
      <label class="field"><span>Max reply tokens <b id="v-max">${S.max_tokens}</b></span>
        <input id="s-max" type="range" min="16" max="4096" step="16" value="${S.max_tokens}"></label>
      <label class="field"><span>Context window <b id="v-ctx">${fmt.n(S.context_limit)}</b></span>
        <input id="s-ctx" type="range" min="0" max="100" step="1" value="${ctxToSlider(S.context_limit)}">
        <div class="hint">SmolLM3 supports 65,536. Shrink it to watch old messages get dropped.</div></label>
      <label class="field"><span>When it doesn't fit</span>
        <select id="s-trunc"><option value="drop_oldest">Drop oldest messages</option><option value="error">Return an error</option></select></label>
      <div>
        <h3>Tools</h3>
        <div id="s-tools" class="small"></div>
        <label class="field" style="margin-top:6px"><span>tool_choice</span>
          <select id="s-choice"><option value="auto">auto: model decides</option><option value="required">required: force a call (prefill)</option><option value="none">none</option></select></label>
        <label class="check"><input type="checkbox" id="s-autorun" ${S.autorun ? "checked" : ""}> Run tool calls automatically</label>
      </div>
    </aside>
  </div>`;
  $("#s-trunc").value = S.truncation;
  $("#s-choice").value = S.tool_choice;

  const msgsEl = $("#msgs"), input = $("#input");
  const spec = () => models.find((m) => m.id === S.model) || {};
  const updateModelUi = () => {
    $("#model-desc").textContent = spec().description || "";
    $("#s-think").disabled = !spec().chat_template;
    $("#hintline").textContent = spec().chat_template ? "" :
      "Base model: it has no chat training, so watch it continue the transcript instead of answering.";
  };
  updateModelUi();

  api("/api/tools").then((r) => {
    toolDefs = r.tools;
    $("#s-tools").innerHTML = toolDefs.map((t) => `<label class="check" title="${esc(t.function.description)}">
      <input type="checkbox" value="${t.function.name}" ${S.tools.includes(t.function.name) ? "checked" : ""}>
      <span class="mono">${t.function.name}</span></label>`).join("");
    $$("#s-tools input").forEach((cb) => cb.onchange = () => {
      S.tools = $$("#s-tools input:checked").map((c) => c.value); save(); refreshCtx();
    });
    refreshCtx();
  });

  const bind = (id, key, conv = (v) => v, ev = "change") => {
    $(id).addEventListener(ev, (e) => { S[key] = conv(e.target.type === "checkbox" ? e.target.checked : e.target.value); save(); updateModelUi(); refreshCtx(); });
  };
  bind("#s-model", "model"); bind("#s-system", "system", String, "input"); bind("#s-think", "think");
  bind("#s-temp", "temperature"); bind("#s-topp", "top_p"); bind("#s-trunc", "truncation");
  bind("#s-choice", "tool_choice"); bind("#s-autorun", "autorun");
  $("#s-max").oninput = (e) => { S.max_tokens = +e.target.value; $("#v-max").textContent = S.max_tokens; save(); refreshCtx(); };
  $("#s-ctx").oninput = (e) => { S.context_limit = sliderToCtx(+e.target.value); $("#v-ctx").textContent = fmt.n(S.context_limit); save(); refreshCtx(); };

  // ---- request body (exactly what goes to /v1/chat/completions)
  const apiMessages = (extraUser) => {
    const out = [];
    if (S.system.trim()) out.push({ role: "system", content: S.system });
    for (const m of st.messages) {
      if (m._error || m._pending) continue;
      if (m.role === "assistant") {
        const a = { role: "assistant", content: m.content || "" };
        if (m.tool_calls?.length) a.tool_calls = m.tool_calls;
        out.push(a);
      } else if (m.role === "tool") out.push({ role: "tool", tool_call_id: m.tool_call_id, name: m.name, content: m.content });
      else out.push({ role: m.role, content: m.content });
    }
    if (extraUser !== undefined) out.push({ role: "user", content: extraUser });
    return out;
  };
  const body = (messages, toolChoice = S.tool_choice) => {
    const b = { model: S.model, messages, max_tokens: S.max_tokens, context_limit: S.context_limit,
      truncation: S.truncation, logprobs: true, top_logprobs: 5 };
    if (S.temperature !== "") b.temperature = +S.temperature;
    if (S.top_p !== "") b.top_p = +S.top_p;
    if (spec().chat_template) b.enable_thinking = !!S.think;
    const tools = toolDefs.filter((t) => S.tools.includes(t.function.name));
    if (tools.length) { b.tools = tools; b.tool_choice = toolChoice; }
    return b;
  };

  // ---- live context window
  const refreshCtx = debounce(async () => {
    if (!input.isConnected) return;          // user navigated away
    const draft = input.value;
    let messages = apiMessages(draft || (st.messages.length ? undefined : ""));
    if (!messages.some((m) => m.role !== "system")) messages = [...messages, { role: "user", content: "" }];
    try {
      const r = await api("/api/render", body(messages));
      if (!input.isConnected) return;
      $("#ctx").innerHTML = ctxSummary(r.context) + ctxBar(r.segments, r.context) +
        (r.warnings.length ? `<div class="warn small" style="margin-top:4px">⚠ ${r.warnings.map(esc).join("<br>⚠ ")}</div>` : "");
      if ($("#promptview").open) $("#prompttext").innerHTML = highlightSpecial(r.text);
      $("#prompttext").dataset.text = r.text;
    } catch (e) { $("#ctx").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
  }, 250);
  $("#promptview").addEventListener("toggle", () => { if ($("#promptview").open) $("#prompttext").innerHTML = highlightSpecial($("#prompttext").dataset.text || ""); });
  input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = Math.min(200, input.scrollHeight) + "px"; refreshCtx(); });

  // ---- rendering messages
  const msgHtml = (m) => {
    if (m.role === "user") return `<div class="msg user"><div class="role">You</div><div class="body">${esc(m.content)}</div></div>`;
    if (m.role === "tool") return `<div class="msg"><div class="toolcard result"><div class="tl">Tool result · ${esc(m.name)}</div>${esc(prettyJson(m.content))}</div></div>`;
    const run = m._run, mt = run?.metrics;
    return `<div class="msg">
      <div class="role">${esc(m._model || S.model)}</div>
      ${m.reasoning_content ? `<details ${m._pending ? "open" : ""}><summary>Reasoning (${fmt.n(m.reasoning_content.length)} chars)</summary><div class="reasoning">${esc(m.reasoning_content)}</div></details>` : ""}
      <div class="body ${m._error ? "bad" : ""}">${esc(m._error || m.content)}${m._pending && !m.content && !m.reasoning_content ? '<span class="muted">…</span>' : ""}</div>
      ${(m.tool_calls || []).map((tc) => `<div class="toolcard"><div class="tl">Tool call → ${esc(tc.function.name)}</div>${esc(prettyJson(tc.function.arguments))}</div>`).join("")}
      ${run ? `<div class="meta">
        <span class="chip">TTFT <b>${fmt.ms(mt.ttft_ms)}</b></span>
        <span class="chip"><b>${fmt.tps(mt.decode_tps)}</b></span>
        <span class="chip"><b>${fmt.n(mt.completion_tokens)}</b> tokens</span>
        <span class="chip">cached <b>${fmt.n(mt.cached_tokens)}</b>/${fmt.n(mt.prompt_tokens)}</span>
        ${m._finish && m._finish !== "stop" ? `<span class="chip warn">finish: ${esc(m._finish)}</span>` : ""}
        ${(run.warnings || []).map((w) => `<span class="chip warn" title="${esc(w)}">⚠ ${esc(w.slice(0, 48))}</span>`).join("")}
        <a href="#/runs/${run.run_id}">Inspect →</a></div>` : ""}
    </div>`;
  };
  const SUGGEST = ["What is the capital of Utah?", "Explain what a token is in one paragraph.",
    "What is 48271 * 9133?", "Who designed the Salt Lake Temple?", "Write a haiku about snow."];
  const render = () => {
    if (!st.messages.length) {
      msgsEl.innerHTML = `<div class="empty"><h2>Chat with SmolLM3</h2>
        <p>Every reply is logged with its exact prompt, tokens and probabilities. Click <b>Inspect →</b> under a reply to see them.</p>
        <div class="suggest">${SUGGEST.map((s) => `<button class="sugg">${esc(s)}</button>`).join("")}</div></div>`;
      $$(".sugg", msgsEl).forEach((b) => b.onclick = () => { input.value = b.textContent; send(); });
      return;
    }
    msgsEl.innerHTML = st.messages.map(msgHtml).join("");
  };
  const updateLast = () => {
    const last = msgsEl.lastElementChild;
    const m = st.messages[st.messages.length - 1];
    if (last) last.outerHTML = msgHtml(m);
    window.scrollTo({ top: document.body.scrollHeight });
  };
  render();

  // ---- sending, streaming, and the tool loop
  let busy = false;
  const setBusy = (b) => { busy = b; $("#send").textContent = b ? "Stop" : "Send"; };
  async function send() {
    if (busy) { active.abort?.abort(); return; }
    const text = input.value.trim();
    if (!text) return;
    input.value = ""; input.style.height = "auto";
    st.messages.push({ role: "user", content: text });
    render(); setBusy(true);
    active.abort = new AbortController();
    let choice = S.tool_choice;
    try {
      for (let round = 0; round < 6; round++) {
        const msgs = apiMessages();
        const a = { role: "assistant", content: "", reasoning_content: "", tool_calls: [], _pending: true, _model: S.model };
        st.messages.push(a); msgsEl.insertAdjacentHTML("beforeend", msgHtml(a));
        try {
          for await (const ch of sse("/v1/chat/completions", { ...body(msgs, choice), stream: true,
            stream_options: { include_usage: true } }, active.abort.signal)) {
            const c = ch.choices?.[0];
            if (c?.delta?.content) a.content += c.delta.content;
            if (c?.delta?.reasoning_content) a.reasoning_content += c.delta.reasoning_content;
            if (c?.delta?.tool_calls) a.tool_calls.push(...c.delta.tool_calls.map(({ index, ...t }) => t));
            if (c?.finish_reason) a._finish = c.finish_reason;
            if (ch.smol_lab) a._run = ch.smol_lab;
            updateLast();
          }
        } catch (e) {
          if (e.name === "AbortError") a._error = a.content ? "" : "(stopped)";
          else a._error = "Error: " + e.message;
          if (!a._error) delete a._error;
        }
        delete a._pending; updateLast(); save();
        if (a._error || !a.tool_calls.length || !S.autorun) break;
        for (const tc of a.tool_calls) {
          const res = await api("/api/tools/call", { name: tc.function.name, arguments: tc.function.arguments });
          st.messages.push({ role: "tool", tool_call_id: tc.id, name: tc.function.name, content: JSON.stringify(res.result) });
          msgsEl.insertAdjacentHTML("beforeend", msgHtml(st.messages[st.messages.length - 1]));
        }
        choice = "auto";   // forcing a call every round would loop forever
        save();
      }
    } finally { setBusy(false); save(); refreshCtx(); }
  }
  $("#send").onclick = send;
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
  $("#newchat").onclick = () => { st.messages = []; save(); render(); refreshCtx(); };
  refreshCtx();
}

// log-scale context slider: 0..100 -> 256..65536
const ctxToSlider = (v) => Math.round((Math.log2(v) - 8) / 8 * 100);
const sliderToCtx = (s) => { const v = 2 ** (8 + (s / 100) * 8); return v >= 65000 ? 65536 : Math.round(v / 64) * 64; };
function prettyJson(s) { try { return JSON.stringify(typeof s === "string" ? JSON.parse(s) : s, null, 2); } catch { return String(s); } }

// ================================================================== INSPECTOR
async function viewInspect(view, id) {
  view.innerHTML = `<p class="muted">Loading run ${esc(id)}…</p>`;
  let r;
  try { r = await api(`/api/runs/${encodeURIComponent(id)}`); } catch (e) {
    view.innerHTML = `<p class="bad">${esc(e.message)}</p><a href="#/runs">← all runs</a>`; return;
  }
  const m = r.metrics, ctx = r.context, out = r.output, P = r.params;
  const probs = r.tokens.map((t) => Math.exp(t.logprob));
  const avg = probs.length ? probs.reduce((a, b) => a + b, 0) / probs.length : 0;
  const low = r.tokens.map((t, i) => [i, probs[i]]).filter(([, p]) => p < 0.5).length;
  view.innerHTML = `
  <div class="page-head">
    <a href="#/runs" class="small">← all runs</a>
    <h1>Run <span class="mono">${esc(r.id)}</span></h1>
    <div class="row small">
      <span class="chip">${esc(r.endpoint)}</span><span class="chip">model <b>${esc(r.model)}</b></span>
      <span class="chip mono">${esc(r.weights)}</span><span class="chip">finish <b>${esc(r.finish_reason)}</b></span>
      <span class="chip">${r.stream ? "streamed" : "not streamed"}</span><span class="chip">${fmt.ago(r.created_at)}</span>
      ${r.client ? `<span class="chip" title="${esc(r.client)}">client ${esc(r.client.slice(0, 40))}</span>` : ""}
    </div>
    ${(r.warnings || []).map((w) => `<div class="warn small">⚠ ${esc(w)}</div>`).join("")}
  </div>
  <div class="grid">
    <section class="panel">
      <h3>Timing &amp; memory</h3>
      <div class="metrics">
        ${metric("Time to first token", fmt.ms(m.ttft_ms))}
        ${metric("Prompt processing", fmt.tps(m.prefill_tps), `${fmt.n(m.prefilled_tokens)} new tokens`)}
        ${metric("Generation speed", fmt.tps(m.decode_tps))}
        ${metric("Prompt tokens", fmt.n(r.usage.prompt_tokens), `${fmt.n(r.usage.cached_tokens)} reused from cache`)}
        ${metric("Completion tokens", fmt.n(r.usage.completion_tokens))}
        ${metric("Total time", fmt.ms(m.total_ms))}
        ${metric("KV cache", fmt.mb(m.kv_cache_mb), `${fmt.n(r.arch?.kv_bytes_per_token)} bytes/token`)}
        ${metric("Peak memory", m.peak_memory_gb + " GB", "weights + activations")}
      </div>
    </section>
    <section class="panel">
      <h3>Context window</h3>
      <div class="small">${ctxSummary(ctx)}</div>
      ${ctxBar(r.prompt.segments, ctx)}
      <table class="seglist small" style="margin-top:10px"><tbody>
        ${r.prompt.segments.map((s) => `<tr><td><i class="seg-${s.kind}" style="display:inline-block;width:10px;height:10px;border-radius:2px"></i></td>
          <td>${esc(s.label || SEG_NAMES[s.kind])}</td><td class="mono" style="text-align:right">${fmt.n(s.tokens)}</td></tr>`).join("")}
      </tbody></table>
      ${r.dropped?.length ? `<div class="warn small" style="margin-top:8px"><b>Dropped to fit the window:</b>
        ${r.dropped.map((d) => `<div>· ${esc(d.role)} (${d.tokens} tokens): ${esc(d.content.slice(0, 120))}…</div>`).join("")}</div>` : ""}
    </section>
    <section class="panel">
      <div class="row" style="justify-content:space-between"><h3>What the model saw</h3>
        <div class="tabs"><button data-v="text" class="on">Text</button><button data-v="tokens">Tokens (${fmt.n(r.prompt.token_ids.length)})</button></div></div>
      <div id="prompt-out" class="tokens scroll"></div>
      <div class="hint">${r.endpoint === "chat.completions"
        ? "Your messages after the chat template. Pills are special tokens. The model only ever sees this one string."
        : "Raw completion prompt: no template, the model just continues the text."}</div>
    </section>
    <section class="panel">
      <div class="row" style="justify-content:space-between"><h3>What it generated</h3>
        <span class="small muted">avg token probability <b>${fmt.pct(avg)}</b> · ${low} of ${probs.length} tokens below 50%</span></div>
      <div class="tokens" id="gen-out">${r.tokens.map((t, i) => tokSpan(t.text, { cls: "prob", attrs: `data-i="${i}"`, style: `background:${probColor(probs[i])}` })).join("")}</div>
      <div class="hint">Colored by how likely the model thought each token was (green = confident, red = a guess). Click any token to see the alternatives.
        Sampled with temperature ${P.temperature}, top_p ${P.top_p}${P.seed != null ? ", seed " + P.seed : ""}.</div>
    </section>
    <div class="two">
      <section class="panel">
        <h3>Parsed output</h3>
        ${out.reasoning ? `<details><summary>Reasoning</summary><pre class="reasoning">${esc(out.reasoning)}</pre></details>` : ""}
        <pre>${esc(out.content ?? out.text ?? "")}</pre>
        ${(out.tool_calls || []).map((tc) => `<div class="toolcard"><div class="tl">tool_calls[] → ${esc(tc.function.name)}</div>${esc(prettyJson(tc.function.arguments))}</div>`).join("")}
        ${(out.unparsed_tool_calls || []).map((b) => `<div class="toolcard bad"><div class="tl">Unparseable tool call</div>${esc(b)}</div>`).join("")}
        <div class="hint">${out.tool_calls?.length ? "The model wrote &lt;tool_call&gt; text; the server parsed it into OpenAI's tool_calls JSON." : ""}</div>
      </section>
      <section class="panel">
        <h3>Raw request</h3>
        <pre class="scroll">${esc(JSON.stringify(r.request, null, 2))}</pre>
        <div class="hint"><a href="/api/runs/${esc(r.id)}" target="_blank">Full run record (JSON)</a></div>
      </section>
    </div>
  </div>`;
  const promptOut = $("#prompt-out");
  const showPrompt = (v) => {
    $$(".tabs button", view).forEach((b) => b.classList.toggle("on", b.dataset.v === v));
    promptOut.classList.toggle("chips", v === "tokens");
    promptOut.innerHTML = v === "text" ? highlightSpecial(r.prompt.text)
      : r.prompt.token_texts.map((t, i) => tokSpan(t, { attrs: `title="token ${i} · id ${r.prompt.token_ids[i]}"` })).join("");
  };
  $$(".tabs button", view).forEach((b) => b.onclick = () => showPrompt(b.dataset.v));
  showPrompt("text");
  $("#gen-out").addEventListener("click", (e) => {
    const el = e.target.closest(".tok.prob"); if (!el) return;
    $$(".tok.sel").forEach((t) => t.classList.remove("sel")); el.classList.add("sel");
    showPop(el, tokenAltHtml(r.tokens[+el.dataset.i]));
  });
}
const metric = (k, v, sub = "") => `<div class="metric"><div class="v">${v}</div><div class="k">${k}${sub ? `<br>${sub}` : ""}</div></div>`;

// ================================================================== NEXT TOKEN
function viewNext(view) {
  const st = store.get("next", { model: "smollm3-base", text: "The capital of France is", temp: 1, k: 20 });
  let history = [], last = null;
  view.innerHTML = `
  <div class="page-head"><h1>Next-token prediction</h1>
    <p>This is the only thing a language model does: given some text, output a probability for every possible next token
    (SmolLM3 has 128,256 of them). Everything else, from chat to reasoning to tool calls, is this step repeated.</p></div>
  <div class="two">
    <section class="panel stack">
      <div class="row"><label class="field" style="flex:1"><span>Model</span><select id="n-model">${modelOpts(st.model, (m) => !m.think)}</select></label>
        <label class="field" style="width:110px"><span>Top-k shown</span><input id="n-k" type="number" min="5" max="100" value="${st.k}"></label></div>
      <label class="field"><span>Text so far</span><textarea id="n-text" rows="6">${esc(st.text)}</textarea></label>
      <div class="row">
        <button class="primary" id="n-go">Predict next token</button>
        <button id="n-sample" title="Pick a token at random, weighted by the temperature-adjusted probabilities">Sample</button>
        <button id="n-greedy" title="Always take the most likely token">Greedy</button>
        <button id="n-undo">Undo</button>
      </div>
      <label class="field"><span>Temperature <b id="n-tv">${st.temp}</b></span>
        <input id="n-temp" type="range" min="0.05" max="2" step="0.05" value="${st.temp}">
        <div class="hint">Temperature divides the model's scores before they become probabilities:
          low = sharper (more predictable), high = flatter (more random). 1.0 = the model's own distribution.
          Computed exactly over all 128,256 tokens; "Sample" draws from that distribution.</div></label>
      <div class="note small">Try the base model vs <b>smollm3</b> on the same text, or a chat-formatted prompt like
        <span class="mono">&lt;|im_start|&gt;user\\nHi&lt;|im_end|&gt;\\n&lt;|im_start|&gt;assistant\\n</span>.</div>
    </section>
    <section class="panel"><h3>Next token distribution</h3><div id="n-out" class="muted">Press “Predict”.</div></section>
  </div>`;
  const out = $("#n-out"), text = $("#n-text");
  const save = () => { st.text = text.value; st.model = $("#n-model").value; st.k = +$("#n-k").value; st.temp = +$("#n-temp").value; store.set("next", st); };
  const draw = () => {
    if (!last) return;
    const rows = last.top;
    out.innerHTML = `<div class="small muted" style="margin-bottom:8px">${fmt.n(last.prompt_tokens)} prompt tokens ·
      uncertainty (entropy) <b>${last.entropy_bits.toFixed(2)} bits</b> · top ${rows.length} hold
      <b>${fmt.pct(last.top_mass)}</b> of the probability (${fmt.pct(last.top_mass_t)} at T=${last.temperature}) · click a token to append it</div>
      ${barsHtml(rows.map((r) => ({ id: r.id, text: r.text, p: r.prob_t })), { clickable: true })}`;
    $$(".bar", out).forEach((b, i) => {
      b.title = `model probability ${fmt.pct(rows[i].prob)} → ${fmt.pct(rows[i].prob_t)} at T=${last.temperature} · id ${rows[i].id}`;
      b.onclick = () => append(rows[i].text);
    });
  };
  const predict = async (sample = false) => {
    if (!view.isConnected) return null;
    save();
    try {
      last = await api("/api/next_token", { model: st.model, text: text.value, top_k: st.k, temperature: st.temp, sample });
      draw(); return last;
    } catch (e) { out.innerHTML = `<span class="bad">${esc(e.message)}</span>`; return null; }
  };
  const append = (t) => { history.push(text.value); text.value += t; predict(); };
  $("#n-go").onclick = () => predict();
  const retemp = debounce(() => predict(), 120);
  $("#n-temp").oninput = (e) => { st.temp = +e.target.value; $("#n-tv").textContent = st.temp; save(); retemp(); };
  $("#n-sample").onclick = async () => { const r = await predict(true); if (r?.sampled) append(r.sampled.text); };
  $("#n-greedy").onclick = async () => { const r = last || await predict(); if (r) append(r.top[0].text); };
  $("#n-undo").onclick = () => { if (history.length) { text.value = history.pop(); predict(); } };
  $("#n-model").onchange = predict;
}

// ================================================================== COMPARE
function viewCompare(view) {
  const st = store.get("compare", { prompt: "What is the capital of Utah?", max: 160, temp: 0.7 });
  view.innerHTML = `
  <div class="page-head"><h1>Base vs post-trained</h1>
    <p>Same text, same tokenizer, same architecture. The only difference is post-training (mid-training, SFT, preference
    optimization, model merging). The base model gets your text raw and continues it. The post-trained model gets it as a chat message.</p></div>
  <section class="panel stack">
    <textarea id="c-prompt" rows="3">${esc(st.prompt)}</textarea>
    <div class="row">
      <button class="primary" id="c-go">Run both</button>
      <label class="small">max tokens <input id="c-max" type="number" min="16" max="2048" value="${st.max}" style="width:80px"></label>
      <label class="small">temperature <input id="c-temp" type="number" min="0" max="2" step="0.1" value="${st.temp}" style="width:70px"></label>
      <span class="small muted">Ideas: a question · "Write a haiku about snow." · "def fibonacci(n):"</span>
    </div>
  </section>
  <div class="two" style="margin-top:14px">
    <section class="panel"><h3>smollm3-base · /v1/completions (raw text)</h3><div class="tokens" id="c-base"></div><div id="c-base-m" class="meta row small" style="margin-top:8px"></div></section>
    <section class="panel"><h3>smollm3 · /v1/chat/completions (chat template)</h3><div class="tokens" id="c-chat"></div><div id="c-chat-m" class="meta row small" style="margin-top:8px"></div></section>
  </div>`;
  const metaHtml = (s) => s ? `<span class="chip"><b>${fmt.tps(s.metrics.decode_tps)}</b></span><span class="chip">${fmt.n(s.metrics.completion_tokens)} tokens</span><a href="#/runs/${s.run_id}">Inspect →</a>` : "";
  $("#c-go").onclick = async () => {
    st.prompt = $("#c-prompt").value; st.max = +$("#c-max").value; st.temp = +$("#c-temp").value; store.set("compare", st);
    active.abort?.abort(); active.abort = new AbortController();
    const sig = active.abort.signal;
    const base = $("#c-base"), chat = $("#c-chat");
    base.innerHTML = `<span style="opacity:.55">${esc(st.prompt)}</span>`; chat.textContent = "…";
    $("#c-base-m").innerHTML = $("#c-chat-m").innerHTML = "";
    try {
      let smol = null;
      for await (const ch of sse("/v1/completions", { model: "smollm3-base", prompt: st.prompt, max_tokens: st.max,
        temperature: st.temp, stream: true }, sig)) {
        if (ch.choices?.[0]?.text) base.insertAdjacentText("beforeend", ch.choices[0].text);
        if (ch.smol_lab) smol = ch.smol_lab;
      }
      $("#c-base-m").innerHTML = metaHtml(smol);
      chat.textContent = ""; smol = null;
      for await (const ch of sse("/v1/chat/completions", { model: "smollm3", messages: [{ role: "user", content: st.prompt }],
        max_tokens: st.max, temperature: st.temp, stream: true }, sig)) {
        if (ch.choices?.[0]?.delta?.content) chat.insertAdjacentText("beforeend", ch.choices[0].delta.content);
        if (ch.smol_lab) smol = ch.smol_lab;
      }
      $("#c-chat-m").innerHTML = metaHtml(smol);
    } catch (e) { if (e.name !== "AbortError") chat.innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
  };
}

// ================================================================== TOKENIZER
function viewTokenizer(view) {
  const PRESETS = {
    English: "Tokenizers split text into pieces called tokens. Common words are one token; rare words are several.",
    Numbers: "In 2026, 48271 × 9133 = 440859043 and π ≈ 3.14159265.",
    Code: "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    Emoji: "I love Utah 🏔️❄️ and naïve café crêpes 😋",
    Japanese: "雪の降る夜、静かな夢を見る。",
    "Chat format": "<|im_start|>user\nWhat is the capital of Utah?<|im_end|>\n<|im_start|>assistant\n",
  };
  const st = store.get("tok", { text: PRESETS.English });
  view.innerHTML = `
  <div class="page-head"><h1>Tokenizer</h1>
    <p>Models don't see letters or words. They see token ids. SmolLM3 uses a byte-level BPE tokenizer with 128,256 tokens:
    frequent chunks of text get their own id; anything else is built from smaller pieces, down to raw bytes.</p></div>
  <section class="panel stack">
    <div class="row">${Object.keys(PRESETS).map((k) => `<button class="preset">${k}</button>`).join("")}</div>
    <textarea id="t-text" rows="5">${esc(st.text)}</textarea>
    <div id="t-stats" class="row"></div>
    <div id="t-out" class="tokens chips"></div>
    <details><summary>Token ids</summary><pre id="t-ids" class="muted" style="margin-top:6px"></pre></details>
    <div class="hint">Hover a token for its id and raw bytes. "�" means the token is only part of a multi-byte character
      (emoji and accented letters often take several tokens).</div>
  </section>`;
  const run = debounce(async () => {
    if (!$("#t-text")) return;               // user navigated away
    st.text = $("#t-text").value; store.set("tok", st);
    if (!st.text) { $("#t-out").innerHTML = ""; $("#t-stats").innerHTML = ""; return; }
    try {
      const r = await api("/api/tokenize", { model: "smollm3", text: st.text });
      $("#t-stats").innerHTML = `<span class="chip"><b>${fmt.n(r.count)}</b> tokens</span>
        <span class="chip"><b>${fmt.n(r.characters)}</b> characters</span><span class="chip"><b>${fmt.n(r.bytes)}</b> UTF-8 bytes</span>
        <span class="chip"><b>${(r.characters / Math.max(1, r.count)).toFixed(2)}</b> chars per token</span>`;
      $("#t-out").innerHTML = r.tokens.map((t) => tokSpan(t.text, { attrs: `title="id ${t.id} · bytes ${esc(t.bytes)}"` })).join("");
      $("#t-ids").textContent = JSON.stringify(r.tokens.map((t) => t.id));
    } catch (e) { $("#t-out").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
  }, 200);
  $("#t-text").oninput = run;
  $$(".preset", view).forEach((b) => b.onclick = () => { $("#t-text").value = PRESETS[b.textContent]; run(); });
  run();
}

// ================================================================== RUNS
async function viewRuns(view) {
  view.innerHTML = `
  <div class="page-head row" style="justify-content:space-between">
    <div><h1>Runs</h1><p>Every request to this server, from this page or from any OpenAI client (LibreChat, the OpenAI SDK, curl…), is logged in SQLite.</p></div>
    <div class="row"><button id="r-refresh">Refresh</button><button id="r-clear">Clear all</button></div>
  </div>
  <section class="panel"><table><thead><tr><th>When</th><th>Endpoint</th><th>Model</th><th>Preview</th><th>Tokens in → out</th><th>Finish</th></tr></thead>
    <tbody id="r-body"><tr><td colspan="6" class="muted">Loading…</td></tr></tbody></table></section>`;
  const load = async () => {
    const { runs } = await api("/api/runs?limit=200");
    $("#r-body").innerHTML = runs.length ? runs.map((r) => `<tr class="click" data-id="${r.id}">
      <td class="small muted" style="white-space:nowrap">${fmt.ago(r.created_at)}</td><td class="small">${esc(r.endpoint)}${r.stream ? "" : " · sync"}</td>
      <td class="small">${esc(r.model)}</td><td>${esc(r.preview.slice(0, 110))}</td>
      <td class="small mono">${fmt.n(r.prompt_tokens)} → ${fmt.n(r.completion_tokens)}</td><td class="small">${esc(r.finish_reason)}</td></tr>`).join("")
      : `<tr><td colspan="6" class="muted">No runs yet. Send a chat message, or point an OpenAI client at <span class="mono">${location.origin}/v1</span>.</td></tr>`;
    $$("tr.click", view).forEach((tr) => tr.onclick = () => location.hash = `#/runs/${tr.dataset.id}`);
  };
  $("#r-refresh").onclick = load;
  $("#r-clear").onclick = async () => { if (confirm("Delete all logged runs?")) { await fetch("/api/runs", { method: "DELETE" }); load(); } };
  load();
}

// ================================================================== ABOUT
function viewAbout(view) {
  const base = location.origin + "/v1";
  view.innerHTML = `
  <div class="page-head"><h1>How it works</h1><p>smol-lab is an OpenAI-compatible server for SmolLM3 that shows its work.</p></div>
  <div class="grid">
    <section class="panel stack">
      <h2>From pretraining to tool calling</h2>
      <ol>
        <li><b>Pretraining</b>: <span class="mono">smollm3-base</span> learned to predict the next token on ~11 trillion tokens of web, code and math.
          It knows a lot, but it only continues text. Try it in <a href="#/next">Next token</a> and <a href="#/compare">Base vs chat</a>.</li>
        <li><b>Mid-training</b>: more training on reasoning traces, teaching step-by-step thinking.</li>
        <li><b>Supervised fine-tuning (SFT)</b>: example conversations in the chat template's format teach it to answer, follow instructions and call tools.</li>
        <li><b>Preference optimization (APO)</b>: pairs of better/worse answers nudge it toward preferred responses.</li>
        <li><b>Model merging</b>: averaging checkpoints recovers long-context skills. The result is <span class="mono">smollm3</span>.</li>
      </ol>
      <p>At inference time, chat messages, tool definitions and tool results all become <i>one string</i> via the chat template
        (see any run's “What the model saw”). Tool calls are text the model writes between <span class="mono">&lt;tool_call&gt;</span> tags;
        the server parses them into OpenAI's <span class="mono">tool_calls</span> JSON. The model never runs anything. The client does.</p>
    </section>
    <section class="panel stack">
      <h2>Use it from any OpenAI client</h2>
      <p>Base URL <span class="mono">${esc(base)}</span>, any API key. Models: ${models.map((m) => `<span class="mono">${m.id}</span>`).join(", ")}.</p>
      <pre class="panel" style="background:var(--panel-2)">${esc(`from openai import OpenAI
client = OpenAI(base_url="${base}", api_key="none")
r = client.chat.completions.create(
    model="smollm3",
    messages=[{"role": "user", "content": "What is the capital of Utah?"}],
    logprobs=True, top_logprobs=5,
    extra_body={"context_limit": 4096, "enable_thinking": False},
)
print(r.choices[0].message.content)
print(r.model_extra["smol_lab"]["inspect_url"])`)}</pre>
      <pre class="panel" style="background:var(--panel-2)">${esc(`curl ${base}/chat/completions -H 'content-type: application/json' \\
  -d '{"model": "smollm3", "messages": [{"role": "user", "content": "Hi"}]}'`)}</pre>
      <p class="small muted">Chat UIs running in Docker (e.g. LibreChat) should use <span class="mono">http://host.docker.internal:${location.port}/v1</span>
        and the server must be started with <span class="mono">--host 0.0.0.0</span>.</p>
    </section>
    <section class="panel">
      <h2>Models on this server</h2>
      <table><thead><tr><th>id</th><th>stage</th><th>weights</th><th>status</th></tr></thead><tbody>
        ${models.map((m) => `<tr><td class="mono">${m.id}</td><td>${m.stage}</td><td class="mono small">${esc(m.repo)}</td>
          <td class="small">${m.loaded ? '<span class="ok">loaded</span>' : m.downloaded ? "downloaded" : "not downloaded"}</td></tr>`).join("")}
      </tbody></table>
      ${(() => { const a = models.find((m) => m.arch)?.arch; return a ? `<p class="small muted" style="margin-top:8px">Architecture: ${a.layers} layers,
        ${a.attention_heads} attention heads sharing ${a.kv_heads} key/value heads (GQA), head size ${a.head_dim},
        vocabulary ${fmt.n(a.vocab_size)}, context ${fmt.n(a.max_context)}${a.nope_layers ? `, ${a.nope_layers} layers without positional encoding (NoPE)` : ""}.
        Each token in the context costs ${fmt.n(a.kv_bytes_per_token)} bytes of KV cache.</p>` : ""; })()}
    </section>
  </div>`;
}

// ------------------------------------------------------------------ boot
(async () => {
  pollHealth(); setInterval(pollHealth, 10000);
  try { models = (await api("/api/models")).models; } catch { models = []; }
  route();
})();
