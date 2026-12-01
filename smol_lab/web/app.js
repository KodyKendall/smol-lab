"use strict";
/* smol-lab UI: plain JS, no build step. Every view talks to the same API that any
   OpenAI client uses (/v1/...), plus the lab endpoints (/api/...). */

// ------------------------------------------------------------------ helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// Minimal, safe Markdown -> HTML for model replies. Every piece of text goes through
// esc() before any tag is added, so model output can never inject HTML. Tolerates
// half-streamed input (an unclosed ``` fence renders the rest as code).
const MD_LIST = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const MD_TABLE_SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
function mdInline(t) {
  const code = [];
  t = String(t).replace(/(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)/g, (_, __, c) => `\u0000${code.push(c.trim()) - 1}\u0000`);
  t = esc(t)
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, "<strong>$1</strong>")
    .replace(/__(?=\S)([\s\S]*?\S)__(?!\w)/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/(^|[^\w])_(?=[^\s_])([^_\n]*?[^\s_])_(?!\w)/g, "$1<em>$2</em>")
    .replace(/~~(?=\S)([\s\S]*?\S)~~/g, "<del>$1</del>");
  return t.replace(/\u0000(\d+)\u0000/g, (_, k) => `<code>${esc(code[k])}</code>`);
}
function md(src) {
  const L = String(src ?? "").replace(/\r\n?/g, "\n").split("\n");
  const isStart = (k) => {
    const l = L[k];
    return /^\s*(```|~~~)/.test(l) || /^#{1,6}\s/.test(l) || /^\s*>/.test(l) || MD_LIST.test(l) ||
      /^\s*([-*_])(\s*\1){2,}\s*$/.test(l) || (l.includes("|") && MD_TABLE_SEP.test(L[k + 1] || ""));
  };
  const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  const out = [];
  let i = 0, m;
  while (i < L.length) {
    const l = L[i];
    if (!l.trim()) { i++; continue; }
    if ((m = l.match(/^\s*(```|~~~)\s*([\w+#.-]*)/))) {           // fenced code
      const buf = []; i++;
      while (i < L.length && !L[i].trim().startsWith(m[1])) buf.push(L[i++]);
      i++;
      out.push(`<pre class="md-code">${m[2] ? `<span class="md-lang">${esc(m[2])}</span>` : ""}<code>${esc(buf.join("\n"))}</code></pre>`);
    } else if ((m = l.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/))) {     // heading (h1 -> h3 to fit chat)
      const n = Math.min(6, m[1].length + 2);
      out.push(`<h${n} class="md-h">${mdInline(m[2])}</h${n}>`); i++;
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { out.push("<hr>"); i++; }
    else if (/^\s*>/.test(l)) {                                     // blockquote
      const buf = [];
      while (i < L.length && /^\s*>/.test(L[i])) buf.push(L[i++].replace(/^\s*>\s?/, ""));
      out.push(`<blockquote>${md(buf.join("\n"))}</blockquote>`);
    } else if (l.includes("|") && MD_TABLE_SEP.test(L[i + 1] || "")) { // table
      const head = cells(l), aligns = cells(L[i + 1]).map((c) => c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : "");
      const al = (k) => aligns[k] ? ` style="text-align:${aligns[k]}"` : "";
      i += 2;
      const rows = [];
      while (i < L.length && L[i].includes("|") && L[i].trim()) rows.push(cells(L[i++]));
      out.push(`<div class="md-table"><table><thead><tr>${head.map((c, k) => `<th${al(k)}>${mdInline(c)}</th>`).join("")}</tr></thead>
        <tbody>${rows.map((r) => `<tr>${head.map((_, k) => `<td${al(k)}>${mdInline(r[k] ?? "")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
    } else if (MD_LIST.test(l)) {                                   // (nested) lists
      const items = [];
      while (i < L.length) {
        const x = L[i], lm = x.match(MD_LIST);
        if (lm) { items.push({ ind: lm[1].replace(/\t/g, "    ").length, ord: /\d/.test(lm[2]), start: parseInt(lm[2], 10), text: lm[3] }); i++; continue; }
        if (!x.trim()) {                     // a blank line continues the list only if another item follows
          let j = i + 1; while (j < L.length && !L[j].trim()) j++;
          if (j < L.length && MD_LIST.test(L[j])) { i = j; continue; }
          break;
        }
        if (/^\s+\S/.test(x) && !/^\s*(```|~~~)/.test(x)) { items[items.length - 1].text += "\n" + x.trim(); i++; continue; }
        break;
      }
      let h = ""; const stack = [];
      for (const it of items) {
        while (stack.length && it.ind < stack[stack.length - 1].ind) h += `</li></${stack.pop().tag}>`;
        const top = stack[stack.length - 1];
        if (!top || it.ind > top.ind) {
          const tag = it.ord ? "ol" : "ul"; stack.push({ ind: it.ind, tag });
          h += `<${tag}${it.ord && it.start !== 1 ? ` start="${it.start}"` : ""}>`;
        } else h += "</li>";
        h += `<li>${it.text.split("\n").map(mdInline).join("<br>")}`;
      }
      while (stack.length) h += `</li></${stack.pop().tag}>`;
      out.push(h);
    } else {                                                        // paragraph
      const buf = [l]; i++;
      while (i < L.length && L[i].trim() && !isStart(i)) buf.push(L[i++]);
      out.push(`<p>${buf.map((x) => mdInline(x.trim())).join("<br>")}</p>`);
    }
  }
  return out.join("");
}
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
// Special tokens: SmolLM3 <|im_start|>…; Nemotron <SPECIAL_11>…, <s>, </s>
const SPECIAL_SRC = "<\\|[^|]+\\|>|<SPECIAL_\\d+>|</?s>";
const isSpecial = (t) => new RegExp(`^(${SPECIAL_SRC})$`).test(t);

function tokSpan(text, { cls = "", attrs = "", style = "" } = {}) {
  const special = isSpecial(text);
  let shown = esc(text);
  if (!special) shown = shown.replace(/\n/g, '<span class="muted">↵</span>\n');
  if (!shown) shown = '<span class="muted">∅</span>';
  return `<span class="tok ${special ? "special" : ""} ${cls}" ${attrs} style="${style}">${shown}</span>`;
}

/** Rendered prompt text with special tokens shown as pills. */
function highlightSpecial(text) {
  return text.split(new RegExp(`(${SPECIAL_SRC})`)).map((p) => isSpecial(p) ? tokSpan(p) : esc(p)).join("");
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
  if (tok.forced) return `<div class="small muted">Token <b class="mono">${esc(visible(tok.text)) || "∅"}</b> (id ${tok.id}) was
    <b>not generated</b>: the calculator tool inserted it. nanochat's engine evaluates the expression between
    <span class="mono">&lt;|python_start|&gt;</span> and <span class="mono">&lt;|python_end|&gt;</span> and forces the result in,
    wrapped in <span class="mono">&lt;|output_start|&gt;…&lt;|output_end|&gt;</span>. The model then carries on from there.</div>`;
  const rows = tok.top.map(([id, lp, text]) => ({ id, text, p: Math.exp(lp) }));
  if (!rows.some((r) => r.id === tok.id)) rows.push({ id: tok.id, text: tok.text, p: Math.exp(tok.logprob) });
  return `<div class="small muted" style="margin-bottom:6px">Chosen token <b class="mono">${esc(visible(tok.text)) || "∅"}</b>
    (id ${tok.id}) had probability <b>${fmt.pct(Math.exp(tok.logprob))}</b>. The model's top candidates:</div>
    ${barsHtml(rows, { chosenId: tok.id })}
    <div class="hint" style="margin-top:6px">Raw model probabilities, before temperature/top-p were applied.</div>`;
}

let models = [];
// Models come back grouped by family, each in training order (random init → base → … → final).
const modelLabel = (m) => `${m.stage.split(" · ")[0]}. ${m.label || m.id}`;
const fullLabel = (m) => `${m.family_name || ""} · ${modelLabel(m)}`;
const missingHint = (m) => m.family === "nemotron" ? " (not converted yet, see How it works)" : m.family.startsWith("nanochat") ? " (not converted: tools/convert_nanochat.py)" : " (not downloaded: smol-lab-fetch " + m.id + ")";
const modelOpts = (sel, filter = () => true) => {
  const groups = {};
  for (const m of models.filter(filter)) (groups[m.family_name || m.family] ||= []).push(m);
  return Object.entries(groups).map(([fam, ms]) => `<optgroup label="${esc(fam)}">${ms.map((m) =>
    `<option value="${m.id}" ${m.id === sel ? "selected" : ""} ${m.downloaded ? "" : "disabled"}
      title="${esc(m.description)}">${esc(modelLabel(m))}${m.downloaded ? "" : missingHint(m)}</option>`).join("")}</optgroup>`).join("");
};
const modelById = (id) => models.find((m) => m.id === id) || {};
/** Architecture facts for a model, from any downloaded model of the same family. */
const archOf = (id) => { const m = modelById(id); return m.arch || models.find((x) => x.family === m.family && x.arch)?.arch || {}; };

// ------------------------------------------------------------------ router
let active = { abort: null };
const routes = { chat: viewChat, next: viewNext, compare: viewCompare, tokenizer: viewTokenizer,
  embed: viewEmbed, forward: viewForward, runs: viewRuns, about: viewAbout };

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
            <textarea id="input" rows="2" placeholder="Message the model… (Enter to send, Shift+Enter for a new line)"></textarea>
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
        <div class="hint" id="ctx-hint"></div></label>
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
    const max = archOf(S.model).max_context || 65536;
    if (S.context_limit > max) { S.context_limit = max; $("#s-ctx").value = ctxToSlider(max); $("#v-ctx").textContent = fmt.n(max); }
    $("#ctx-hint").textContent = `${spec().family_name || "This model"} supports ${fmt.n(max)}. Shrink it to watch old messages get dropped.`;
    $("#model-desc").textContent = spec().description || "";
    $("#s-think").disabled = !spec().chat_template || spec().family.startsWith("nanochat");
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
  $("#s-ctx").oninput = (e) => { S.context_limit = Math.min(sliderToCtx(+e.target.value), archOf(S.model).max_context || 131072); $("#v-ctx").textContent = fmt.n(S.context_limit); save(); refreshCtx(); };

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
      <div class="body ${m._error ? "bad" : "md"}">${m._error ? esc(m._error) : md(m.content)}${m._pending && !m.content && !m.reasoning_content ? '<span class="muted">…</span>' : ""}</div>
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
      msgsEl.innerHTML = `<div class="empty"><h2>Chat with ${esc(spec().family_name || "the model")}</h2>
        <p>Every reply is logged with its exact prompt, tokens and probabilities. Click <b>Inspect →</b> under a reply to see them.</p>
        <div class="suggest">${SUGGEST.map((s) => `<button class="sugg">${esc(s)}</button>`).join("")}</div></div>`;
      $$(".sugg", msgsEl).forEach((b) => b.onclick = () => { input.value = b.textContent; send(); });
      return;
    }
    msgsEl.innerHTML = st.messages.map(msgHtml).join("");
  };
  // Auto-scroll only while the reader is parked at the bottom. Scroll events (not the
  // per-token update) decide this, so content growing below you never counts as "you
  // scrolled away", and scrolling up to read detaches until you return to the bottom.
  const atBottom = (el, slack = 60) => el.scrollHeight - el.scrollTop - el.clientHeight < slack;
  let followPage = true, followReason = true;
  const onPageScroll = () => {
    if (!msgsEl.isConnected) return window.removeEventListener("scroll", onPageScroll);  // left the chat page
    followPage = atBottom(document.scrollingElement);
  };
  window.addEventListener("scroll", onPageScroll, { passive: true });
  msgsEl.addEventListener("scroll", (e) => {
    if (e.target.classList?.contains("reasoning")) followReason = atBottom(e.target, 24);
  }, { capture: true, passive: true });
  const updateLast = () => {
    const last = msgsEl.lastElementChild;
    const m = st.messages[st.messages.length - 1];
    if (!last) return;
    const oldR = last.querySelector(".reasoning"), oldD = last.querySelector("details");
    const rTop = oldR?.scrollTop, wasOpen = oldD?.open;
    last.outerHTML = msgHtml(m);
    const nu = msgsEl.lastElementChild;
    const d = nu.querySelector("details"), r = nu.querySelector(".reasoning");
    // keep the user's open/closed choice; once finished, stay open only if they were reading it
    if (d && oldD) d.open = m._pending ? wasOpen : wasOpen && !followReason;
    if (r) r.scrollTop = followReason || rTop == null ? r.scrollHeight : rTop;
    if (followPage) window.scrollTo({ top: document.scrollingElement.scrollHeight });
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
    followPage = true; window.scrollTo({ top: document.scrollingElement.scrollHeight });
    active.abort = new AbortController();
    let choice = S.tool_choice;
    try {
      for (let round = 0; round < 6; round++) {
        const msgs = apiMessages();
        const a = { role: "assistant", content: "", reasoning_content: "", tool_calls: [], _pending: true, _model: S.model };
        st.messages.push(a); msgsEl.insertAdjacentHTML("beforeend", msgHtml(a));
        followReason = true;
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

// log-scale context slider: 0..100 -> 256..131072
const ctxToSlider = (v) => Math.round((Math.log2(v) - 8) / 9 * 100);
const sliderToCtx = (s) => { const v = 2 ** (8 + (s / 100) * 9); return v >= 130000 ? 131072 : Math.round(v / 64) * 64; };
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
    (<span id="n-vocab">SmolLM3 has 128,256</span> of them). Everything else, from chat to reasoning to tool calls, is this step repeated.
    To see <i>how</i> the model gets there, layer by layer, open <a href="#/forward">Inside the model</a>.</p></div>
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
          Computed exactly over the whole vocabulary; "Sample" draws from that distribution.</div></label>
      <div class="note small">Try a base model vs its post-trained version on the same text, or a chat-formatted prompt like
        <span class="mono">&lt;|im_start|&gt;user\\nHi&lt;|im_end|&gt;\\n&lt;|im_start|&gt;assistant\\n</span> (SmolLM3) or
        <span class="mono">&lt;SPECIAL_11&gt;User\\nHi\\n&lt;SPECIAL_11&gt;Assistant\\n&lt;think&gt;&lt;/think&gt;</span> (Nemotron).</div>
    </section>
    <section class="panel"><h3>Next token distribution</h3><div id="n-out" class="muted">Press “Predict”.</div></section>
  </div>`;
  const out = $("#n-out"), text = $("#n-text");
  const showVocab = () => { const m = modelById($("#n-model").value), a = archOf(m.id);
    $("#n-vocab").textContent = `${m.family_name || "this model"} has ${fmt.n(a.vocab_size)}`; };
  showVocab(); $("#n-model").addEventListener("change", showVocab);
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
  const st = store.get("compare2", { prompt: "What is the capital of Utah?", max: 160, temp: 0.7,
    picks: ["smollm3-random", "smollm3-base", "smollm3-sft", "smollm3-apo"] });
  const avail = models.filter((m) => !m.think);
  const picked = () => avail.filter((m) => st.picks.includes(m.id) && m.downloaded);
  view.innerHTML = `
  <div class="page-head"><h1>Training stages</h1>
    <p>One prompt, the weights at different points in training. Within a family the tokenizer and architecture are the same
    and only the weights change. Models without a chat template (random init, base) get your text raw and continue it; models
    with one get it as a chat message. Hover a stage for what changed. You can also put the two families side by side:
    SmolLM3 has six public stages, Nemotron two (pretrained and post-trained). Each loaded 9B Nemotron uses ~9.4 GB of memory.
    Your own nanochat runs appear as their own family, one stage per saved checkpoint, so you can watch a model you trained learn.</p></div>
  <section class="panel stack">
    <div class="row" id="c-picks">${avail.map((m) => `<label class="chip" title="${esc(m.description)}" style="${m.downloaded ? "" : "opacity:.45"}">
      <input type="checkbox" value="${m.id}" ${st.picks.includes(m.id) ? "checked" : ""} ${m.downloaded ? "" : "disabled"}>
      ${esc(fullLabel(m))}${m.downloaded ? "" : " ⤓"}</label>`).join("")}</div>
    <textarea id="c-prompt" rows="3">${esc(st.prompt)}</textarea>
    <div class="row">
      <button class="primary" id="c-go">Run</button>
      <label class="small">max tokens <input id="c-max" type="number" min="16" max="2048" value="${st.max}" style="width:80px"></label>
      <label class="small">temperature <input id="c-temp" type="number" min="0" max="2" step="0.1" value="${st.temp}" style="width:70px"></label>
      <span class="small muted">Ideas: a question · "Write a haiku about snow." · "def fibonacci(n):" · ⤓ = run <span class="mono">uv run smol-lab-fetch &lt;id&gt;</span></span>
    </div>
  </section>
  <div id="c-cols" class="two" style="margin-top:14px"></div>`;
  const metaHtml = (s) => s ? `<span class="chip"><b>${fmt.tps(s.metrics.decode_tps)}</b></span><span class="chip">${fmt.n(s.metrics.completion_tokens)} tokens</span><a href="#/runs/${s.run_id}">Inspect →</a>` : "";
  const cols = () => {
    $("#c-cols").innerHTML = picked().map((m) => `<section class="panel" title="${esc(m.description)}">
      <h3>${esc(fullLabel(m))}</h3><div class="small muted mono" style="margin:-4px 0 8px">${m.id} · ${m.chat_template ? "/v1/chat/completions" : "/v1/completions (raw text)"}</div>
      <div class="tokens" id="c-out-${m.id}"></div><div id="c-m-${m.id}" class="meta row small" style="margin-top:8px"></div></section>`).join("")
      || `<p class="muted">Pick at least one stage.</p>`;
  };
  cols();
  $("#c-picks").onchange = () => {
    st.picks = [...$("#c-picks").querySelectorAll("input:checked")].map((i) => i.value); store.set("compare2", st); cols();
  };
  $("#c-go").onclick = async () => {
    st.prompt = $("#c-prompt").value; st.max = +$("#c-max").value; st.temp = +$("#c-temp").value; store.set("compare2", st);
    active.abort?.abort(); active.abort = new AbortController();
    const sig = active.abort.signal;
    cols();
    for (const m of picked()) {                     // one at a time: the server runs one request at a time anyway
      const out = $(`#c-out-${m.id}`), meta = $(`#c-m-${m.id}`);
      if (!out) return;                             // navigated away
      let smol = null;
      try {
        if (m.chat_template) {
          out.textContent = "…"; let first = true;
          for await (const ch of sse("/v1/chat/completions", { model: m.id, messages: [{ role: "user", content: st.prompt }],
            max_tokens: st.max, temperature: st.temp, stream: true }, sig)) {
            const d = ch.choices?.[0]?.delta;
            const piece = (d?.reasoning_content || "") + (d?.content || "");
            if (piece) { if (first) { out.textContent = ""; first = false; } out.insertAdjacentText("beforeend", piece); }
            if (ch.smol_lab) smol = ch.smol_lab;
          }
        } else {
          out.innerHTML = `<span style="opacity:.55">${esc(st.prompt)}</span>`;
          for await (const ch of sse("/v1/completions", { model: m.id, prompt: st.prompt, max_tokens: st.max,
            temperature: st.temp, stream: true }, sig)) {
            if (ch.choices?.[0]?.text) out.insertAdjacentText("beforeend", ch.choices[0].text);
            if (ch.smol_lab) smol = ch.smol_lab;
          }
        }
        meta.innerHTML = metaHtml(smol);
      } catch (e) {
        if (e.name === "AbortError") return;
        out.innerHTML = `<span class="bad">${esc(e.message)}</span>`;
      }
    }
  };
}

// ================================================================== TOKENIZER
/** One model per family: the tokenizer is shared by every stage of a family. */
const tokenizerModels = () => {
  const seen = new Map();
  for (const m of models) if (m.downloaded && !m.random_init && !seen.has(m.family)) seen.set(m.family, m);
  return [...seen.values()];
};
const tokenizerOpts = (sel) => tokenizerModels().map((m) =>
  `<option value="${m.id}" ${m.id === sel || m.family === modelById(sel).family ? "selected" : ""}>${esc(m.family_name)} tokenizer</option>`).join("");
const KIND_NAMES = { special: "special token", added: "added token", byte: "single byte", merge: "learned merge" };

function tokChip(t, i, showIds) {
  const special = t.special || isSpecial(t.text);
  if (!special && /^[ \t]+$/.test(t.text)) t = { ...t, text: t.text.replace(/ /g, "␣").replace(/\t/g, "⇥") };   // make spaces visible
  const attrs = `data-i="${i}" title="id ${t.id}${t.piece ? ` · piece ${esc(JSON.stringify(t.piece))}` : ""} · bytes ${esc(t.bytes || "")}"`;
  const inner = tokSpan(t.text, { cls: special ? "special" : "", attrs: showIds ? "" : attrs });
  return showIds ? `<span class="tokid" ${attrs}>${inner}<small>${t.id}</small></span>` : inner;
}

function viewTokenizer(view) {
  const PRESETS = {
    English: "Tokenizers split text into pieces called tokens. Common words are one token; rare words are several.",
    Numbers: "In 2026, 48271 × 9133 = 440859043 and π ≈ 3.14159265.",
    Code: "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    Rails: "class PostsController < ApplicationController\n  before_action :authenticate_user!\n  def index\n    @posts = Post.where(published: true).order(created_at: :desc)\n  end\nend",
    CamelCase: "getUserById parseHTTPResponse XMLHttpRequest snake_case_name",
    Emoji: "I love Utah 🏔️❄️ and naïve café crêpes 😋",
    Japanese: "雪の降る夜、静かな夢を見る。",
    "SmolLM3 chat": "<|im_start|>user\nWhat is the capital of Utah?<|im_end|>\n<|im_start|>assistant\n",
    "Nemotron chat": "<SPECIAL_11>User\nWhat is the capital of Utah?\n<SPECIAL_11>Assistant\n<think></think>",
  };
  const tms = tokenizerModels();
  const st = store.get("tok2", { text: PRESETS.English, model: tms[0]?.id || "smollm3", other: tms[1]?.id || "",
    tab: "tokens", ids: true, bpe: "Tokenizers handle unbelievably long words.", vocabId: 1000, vocabText: " Utah" });
  if (!tms.some((m) => m.id === st.model)) st.model = tms[0]?.id || "smollm3";
  const save = () => store.set("tok2", st);
  view.innerHTML = `
  <div class="page-head"><h1>Tokenizer</h1>
    <p>Models don't see letters or words. They see token ids: integers that index a fixed vocabulary. Both tokenizers here are
    <b>byte-level BPE</b>: text becomes UTF-8 bytes, a regex splits it into word-like pieces, and inside each piece byte pairs
    are merged in the order they were learned from training data. The result is a list of ids, and each id selects one
    row of the model's <a href="#/embed">embedding matrix</a>.</p></div>
  <div class="row" style="margin-bottom:10px">
    <label class="small">Tokenizer <select id="t-model">${tokenizerOpts(st.model)}</select></label>
    <div class="tabs" style="margin:0">${[["tokens", "Tokens"], ["bpe", "Step by step (BPE)"], ["vocab", "Vocabulary: id ↔ token"]].map(([k, l]) =>
      `<button data-tab="${k}" class="${st.tab === k ? "on" : ""}">${l}</button>`).join("")}</div>
  </div>
  <div id="t-body"></div>`;
  $("#t-model").onchange = (e) => { st.model = e.target.value; save(); show(); };
  $$(".tabs button", view).forEach((b) => b.onclick = () => { st.tab = b.dataset.tab; save(); $$(".tabs button", view).forEach((x) => x.classList.toggle("on", x === b)); show(); });
  const body = $("#t-body");

  // ---------------------------------------------------------------- tab: tokens
  function tabTokens() {
    const others = tms.filter((m) => m.family !== modelById(st.model).family);
    body.innerHTML = `
    <section class="panel stack">
      <div class="row">${Object.keys(PRESETS).map((k) => `<button class="preset">${k}</button>`).join("")}</div>
      <textarea id="t-text" rows="5">${esc(st.text)}</textarea>
      <div class="row small">
        <label class="check" style="margin:0"><input type="checkbox" id="t-ids" ${st.ids ? "checked" : ""}> show ids under tokens</label>
        ${others.length ? `<label>compare with <select id="t-other"><option value="">nothing</option>${others.map((m) =>
          `<option value="${m.id}" ${m.id === st.other ? "selected" : ""}>${esc(m.family_name)} tokenizer</option>`).join("")}</select></label>` : ""}
      </div>
      <div id="t-res"></div>
      <div class="hint">Click a token for its id, its raw vocabulary entry and bytes. "�" means the token is only part of a multi-byte character
        (emoji and accented letters often take several tokens). In the raw entries, <span class="mono">Ġ</span> is a space and
        <span class="mono">Ċ</span> a newline: byte-level BPE maps every byte to a printable character.</div>
    </section>`;
    let results = [];
    const run = debounce(async () => {
      if (!$("#t-text")) return;
      st.text = $("#t-text").value; save();
      if (!st.text) { $("#t-res").innerHTML = ""; return; }
      const ids = [st.model, ...(st.other && others.some((m) => m.id === st.other) ? [st.other] : [])];
      try {
        results = await Promise.all(ids.map((m) => api("/api/tokenize", { model: m, text: st.text })));
        if (!$("#t-res")) return;
        $("#t-res").innerHTML = results.map((r, k) => `<div class="tokpanel">
          <div class="row" style="margin-bottom:6px"><b>${esc(modelById(r.model).family_name)}</b>
            <span class="chip"><b>${fmt.n(r.count)}</b> tokens</span><span class="chip"><b>${fmt.n(r.characters)}</b> characters</span>
            <span class="chip"><b>${fmt.n(r.bytes)}</b> UTF-8 bytes</span>
            <span class="chip"><b>${(r.characters / Math.max(1, r.count)).toFixed(2)}</b> chars per token</span></div>
          <div class="tokens chips ${st.ids ? "withids" : ""}" data-k="${k}">${r.tokens.map((t, i) => tokChip(t, i, st.ids)).join("")}</div>
          <details style="margin-top:6px"><summary>Token ids (what the model actually receives)</summary>
            <pre class="muted" style="margin-top:6px">${esc(JSON.stringify(r.tokens.map((t) => t.id)))}</pre></details></div>`).join("");
        $$(".tokens[data-k]", body).forEach((el) => el.onclick = (e) => {
          const c = e.target.closest("[data-i]"); if (!c) return;
          const r = results[+el.dataset.k], t = r.tokens[+c.dataset.i];
          showPop(c, `<div class="small"><div class="row"><b class="mono">${esc(visible(t.text)) || "∅"}</b><span class="chip">id <b>${t.id}</b></span>
            ${t.special ? '<span class="chip">special</span>' : ""}</div>
            <table class="small" style="margin-top:6px"><tbody>
            <tr><td class="muted">vocabulary entry</td><td class="mono">${esc(t.piece ?? "")}</td></tr>
            <tr><td class="muted">bytes (hex)</td><td class="mono">${esc(t.bytes)}</td></tr></tbody></table>
            <div class="row" style="margin-top:6px"><a href="#" id="pop-vocab">see it in the vocabulary →</a>
            <a href="#/embed" id="pop-embed">its embedding vector →</a></div></div>`);
          $("#pop-vocab").onclick = (ev) => { ev.preventDefault(); pop.hidden = true; st.model = r.model; st.vocabId = t.id; st.tab = "vocab"; save(); route(); };
          $("#pop-embed").onclick = () => { const e2 = store.get("embed", {}); store.set("embed", { ...e2, model: r.model, text: t.text }); };
        });
      } catch (e) { $("#t-res").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
    }, 200);
    $("#t-text").oninput = run;
    $("#t-ids").onchange = (e) => { st.ids = e.target.checked; save(); run(); };
    if ($("#t-other")) $("#t-other").onchange = (e) => { st.other = e.target.value; save(); run(); };
    $$(".preset", body).forEach((b) => b.onclick = () => { $("#t-text").value = PRESETS[b.textContent]; run(); });
    run();
  }

  // ---------------------------------------------------------------- tab: BPE
  function tabBpe() {
    body.innerHTML = `
    <section class="panel stack">
      <div class="row">${["Tokenizers handle unbelievably long words.", "In 2026, 48271 tokens.", "getUserById", " hello hello Hello HELLO", "naïve café 😋"].map((t) =>
        `<button class="preset">${esc(t)}</button>`).join("")}</div>
      <textarea id="b-text" rows="2">${esc(st.bpe)}</textarea>
      <div id="b-out"></div>
    </section>`;
    const run = debounce(async () => {
      if (!$("#b-text")) return;
      st.bpe = $("#b-text").value; save();
      if (!st.bpe) { $("#b-out").innerHTML = ""; return; }
      try {
        const r = await api("/api/bpe", { model: st.model, text: st.bpe });
        if (!$("#b-out")) return;
        const added = r.pieces.filter((p) => p.kind === "added");
        const text = r.pieces.filter((p) => p.kind === "text");
        $("#b-out").innerHTML = `
          <div class="step"><div class="stepn">1</div><div>
            <h3>Special tokens are matched first</h3>
            ${added.length ? `<div class="tokens">${added.map((p) => tokSpan(p.text, { cls: "special" }) + ` <span class="small muted">→ id ${p.tokens[0].id}</span>`).join(" &nbsp; ")}</div>`
              : `<div class="small muted">None in this text. Strings like <span class="mono">${esc(modelById(st.model).family === "nemotron" ? "<SPECIAL_11>" : "<|im_start|>")}</span> are cut out
              whole and get one reserved id each; ordinary text never produces them.</div>`}</div></div>
          <div class="step"><div class="stepn">2</div><div>
            <h3>Pre-tokenization: a regex splits the text into pieces</h3>
            <div class="tokens chips">${r.pieces.map((p) => tokSpan(p.text, { cls: p.kind === "added" ? "special" : "" })).join("")}</div>
            <div class="hint">BPE never merges across these boundaries, so a token can't span two words. Most pieces start with their
              leading space, which is why <span class="mono">" the"</span> and <span class="mono">"the"</span> are different tokens.
              ${modelById(st.model).family === "nemotron" ? "This tokenizer splits every digit separately and breaks CamelCase at capitals." : modelById(st.model).family.startsWith("nanochat") ? "This tokenizer (yours, trained with rustbpe) groups digits in runs of up to 2." : "This tokenizer groups digits in runs of up to 3."}</div>
            <details><summary>The regex</summary><pre class="small muted" style="margin-top:4px">${esc(r.regex || "(none)")}</pre></details></div></div>
          <div class="step"><div class="stepn">3</div><div>
            <h3>BPE merges inside each piece</h3>
            <div class="hint" style="margin-bottom:8px">Start from one symbol per byte, then repeatedly merge the adjacent pair with the lowest
              <i>merge rank</i>, meaning the pair that was learned earliest (most frequent) when the tokenizer was trained. This tokenizer
              has ${fmt.n(r.n_merges)} merge rules.${r.ignore_merges ? " If a whole piece is already a vocabulary entry it is used directly (ignore_merges)." : ""}</div>
            ${text.map((p, i) => bpePiece(p, i < 8)).join("")}</div></div>
          <div class="step"><div class="stepn">4</div><div>
            <h3>Look up each final symbol's id</h3>
            <div class="tokens chips withids">${r.pieces.flatMap((p) => p.tokens).map((t, i) => tokChip({ ...t, special: false }, i, true)).join("")}</div>
            <div class="small" style="margin-top:6px">${r.matches ? '<span class="ok">✓ This replay gives exactly the same ids as the real tokenizer.</span>'
              : `<span class="warn">⚠ The replay differs from the real tokenizer here: replay ${esc(JSON.stringify(r.ids))} vs real ${esc(JSON.stringify(r.real_ids))}</span>`}</div>
          </div></div>`;
      } catch (e) { $("#b-out").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
    }, 250);
    $("#b-text").oninput = run;
    $$(".preset", body).forEach((b) => b.onclick = () => { $("#b-text").value = b.textContent; run(); });
    run();
  }
  function bpePiece(p, open) {
    const steps = p.steps.map((s, k) => {
      const merged = s.merged_shown ? s.merged_shown.join("") : null;
      const syms = s.shown.map((x, j) => `<span class="sym ${merged !== null && x === merged && s.parts[j] === s.merged.join("") ? "new" : ""}">${esc(visible(x)) || "∅"}</span>`).join("");
      return `<div class="bpestep"><span class="small muted" style="width:190px;flex:none">${s.rule ? esc(s.rule) :
        `merge #${fmt.n(s.rank)}: <span class="mono">${esc(visible(s.merged_shown[0]))}</span> + <span class="mono">${esc(visible(s.merged_shown[1]))}</span>`}</span>
        <span class="syms">${syms}</span></div>`;
    }).join("");
    return `<details class="bpe" ${open ? "open" : ""}><summary><span class="mono">${esc(visible(p.text))}</span>
      <span class="small muted">→ ${p.tokens.length} token${p.tokens.length > 1 ? "s" : ""} (${p.tokens.map((t) => t.id).join(", ")}), ${Math.max(0, p.steps.length - 1)} merges</span></summary>${steps}</details>`;
  }

  // ---------------------------------------------------------------- tab: vocabulary
  function tabVocab() {
    body.innerHTML = `
    <div class="two">
      <section class="panel stack">
        <h3>Look up</h3>
        <div class="row"><label class="small">id <input id="v-id" type="number" min="0" value="${st.vocabId}" style="width:110px"></label>
          <button id="v-prev">◀</button><button id="v-next">▶</button>
          <label class="small">or text <input id="v-text" value="${esc(st.vocabText)}" style="width:160px"></label><button id="v-find">Find</button></div>
        <div id="v-found" class="small"></div>
        <table class="small vocab"><thead><tr><th>id</th><th>vocabulary entry</th><th>as text</th><th>bytes</th><th>kind</th><th>merge #</th></tr></thead><tbody id="v-rows"></tbody></table>
        <div class="hint">Ids follow the order the vocabulary was built: the 256 single bytes and reserved special tokens (SmolLM3 puts
          its specials at the end, Nemotron at the start), then the learned merges, roughly in the order they were learned. A merge's
          number is its rank: lower = learned earlier = a more frequent pair. Each row here is also a row of the embedding matrix:
          the id is literally the row index.</div>
      </section>
      <section class="panel stack" id="v-facts"><span class="muted">Loading…</span></section>
    </div>`;
    const draw = (r) => {
      $("#v-rows").innerHTML = r.rows.map((x) => `<tr class="${x.id === st.vocabId ? "sel" : ""}"><td class="mono">${x.id}</td>
        <td class="mono">${esc(x.piece)}</td><td>${tokSpan(x.text, { cls: x.kind === "special" ? "special" : "" })}</td>
        <td class="mono muted">${esc(x.bytes)}</td><td>${KIND_NAMES[x.kind] || x.kind}</td><td class="mono">${x.merge_rank ?? "–"}</td></tr>`).join("");
    };
    const around = async (id) => {
      st.vocabId = Math.max(0, id); save(); $("#v-id").value = st.vocabId;
      try { draw(await api("/api/vocab/lookup", { model: st.model, around: st.vocabId })); } catch (e) { $("#v-rows").innerHTML = `<tr><td class="bad">${esc(e.message)}</td></tr>`; }
    };
    $("#v-id").onchange = (e) => around(+e.target.value);
    $("#v-prev").onclick = () => around(st.vocabId - 17);
    $("#v-next").onclick = () => around(st.vocabId + 17);
    $("#v-find").onclick = async () => {
      st.vocabText = $("#v-text").value; save();
      const r = await api("/api/vocab/lookup", { model: st.model, text: st.vocabText });
      $("#v-found").innerHTML = r.found.single_token
        ? `<span class="ok">"${esc(visible(st.vocabText))}" is a single token: id <b>${r.found.ids[0]}</b>.</span>`
        : `"${esc(visible(st.vocabText))}" is <b>${r.found.ids.length}</b> tokens: ${r.found.ids.join(", ")}. Try it with or without a leading space.`;
      draw(r);
      if (r.found.ids.length) { st.vocabId = r.found.ids[0]; $("#v-id").value = st.vocabId; }
    };
    $("#v-text").onkeydown = (e) => { if (e.key === "Enter") $("#v-find").click(); };
    around(st.vocabId);
    api(`/api/vocab?model=${encodeURIComponent(st.model)}`).then((v) => {
      const E = v.embeddings;
      $("#v-facts").innerHTML = `<h3>${esc(modelById(st.model).family_name)} vocabulary</h3>
        <div class="metrics">${metric("Vocabulary size", fmt.n(v.vocab_size), "= rows of the embedding matrix")}
          ${metric("Merge rules", fmt.n(v.merges), "learned from training text")}
          ${metric("Added tokens", fmt.n(v.added_tokens), "special / reserved")}
          ${metric("Embedding matrix", `${fmt.n(E.rows)} × ${fmt.n(E.dims)}`, `${fmt.mb(E.bytes / 1e6)} at ${E.quantized_bits || 16}-bit`)}</div>
        <p class="small">${E.tied ? "The output layer <b>reuses</b> this matrix (tied embeddings): the same row turns an id into a vector on the way in and scores that token on the way out."
          : `The output layer is a <b>separate</b> ${fmt.n(E.rows)} × ${fmt.n(E.dims)} matrix (untied), another ${fmt.mb(E.output_bytes / 1e6)}.`}</p>
        <h3 style="margin-top:10px">Named special tokens</h3>
        <div class="tokens" style="line-height:2.2">${v.named_specials.map((t) => `<span title="id ${t.id}">${tokSpan(t.text, { cls: "special" })}<span class="small muted"> ${t.id}</span></span>`).join(" ")}</div>
        <div class="hint">These are cut out of the text before BPE runs and never come from ordinary text. The chat template uses a few of them to mark turns.</div>`;
    }).catch((e) => { $("#v-facts").innerHTML = `<span class="bad">${esc(e.message)}</span>`; });
  }

  const show = () => (st.tab === "bpe" ? tabBpe : st.tab === "vocab" ? tabVocab : tabTokens)();
  show();
}

// ================================================================== EMBEDDINGS
/** Diverging color for a value in [-1, 1]: blue (negative) → white → red (positive). */
function divColor(v) {
  const a = Math.min(1, Math.abs(v));
  return v >= 0 ? [255, Math.round(255 * (1 - a * 0.85)), Math.round(255 * (1 - a))] : [Math.round(255 * (1 - a)), Math.round(255 * (1 - a * 0.6)), 255];
}
function drawStrip(canvas, vec, scale) {
  canvas.width = vec.length; canvas.height = 1;
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(vec.length, 1);
  vec.forEach((v, i) => { const [r, g, b] = divColor(v / scale); img.data.set([r, g, b, 255], i * 4); });
  ctx.putImageData(img, 0, 0);
}
function cosTable(labels, cos) {
  return `<div class="scroll"><table class="heat"><thead><tr><th></th>${labels.map((l) => `<th><span>${esc(visible(l))}</span></th>`).join("")}</tr></thead><tbody>
    ${cos.map((row, i) => `<tr><th>${esc(visible(labels[i]))}</th>${row.map((c) => { const [r, g, b] = divColor(c);
      return `<td style="background:rgb(${r},${g},${b})" title="${esc(labels[i])} · cos ${c}">${c.toFixed(2).replace("0.", ".")}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>`;
}

function viewEmbed(view) {
  const SETS = {
    "Days, colors, animals": "Monday, Tuesday, Wednesday, Friday, Sunday, red, blue, green, yellow, dog, cat, horse, cow, mouse",
    "Countries & capitals": "France, Paris, Germany, Berlin, Japan, Tokyo, Italy, Rome, Spain, Madrid, Egypt, Cairo",
    Numbers: "one, two, three, four, five, ten, hundred, thousand, 1, 2, 3, 7",
    "Code words": "def, class, return, import, function, var, const, while, for, if, else",
    Rails: "controller, model, view, migration, route, ActiveRecord, scaffold, gem, Ruby, Python, JavaScript",
  };
  const st = store.get("embed", {});
  Object.assign(st, { model: "smollm3", matrix: "input", text: "The cat sat on the mat. The dog sat on the log.",
    word: "king", a: "king", b: "man", c: "woman", words: SETS["Days, colors, animals"], ...st });
  if (!modelById(st.model).downloaded || modelById(st.model).random_init) st.model = tokenizerModels()[0]?.id || "smollm3";
  const save = () => store.set("embed", st);
  view.innerHTML = `
  <div class="page-head"><h1>Embeddings</h1>
    <p>The first thing a model does with a token id is look up one row of its <b>embedding matrix</b>. That row (a list of
    a few thousand numbers) is the token from then on. Nothing in the matrix was designed by hand: training nudged every row until
    tokens used in similar ways ended up pointing in similar directions. Below are the real rows of the loaded model.</p></div>
  <section class="panel row" style="margin-bottom:14px">
    <label class="small">Model <select id="e-model">${modelOpts(st.model, (m) => !m.think && !m.random_init)}</select></label>
    <label class="small">Matrix <select id="e-matrix"><option value="input">input embeddings (token → vector)</option>
      <option value="output">output layer (vector → token scores)</option></select></label>
    <span class="small muted" id="e-info"></span>
  </section>
  <div class="grid">
    <section class="panel stack">
      <h3>1 · From token to vector</h3>
      <div class="row"><input id="e-text" value="${esc(st.text)}" style="flex:1"><button class="primary" id="e-go">Look up</button></div>
      <div id="e-rows"></div>
    </section>
    <div class="two">
      <section class="panel stack">
        <h3>2 · Nearest neighbors</h3>
        <div class="row"><input id="e-word" value="${esc(st.word)}" style="flex:1"><button id="e-nn">Find</button></div>
        <div class="hint">The tokens whose rows point in the most similar direction (cosine similarity), searched over the whole vocabulary.
          The word is looked up with a leading space (" king"), the way it appears mid-sentence.</div>
        <div id="e-nn-out"></div>
      </section>
      <section class="panel stack">
        <h3>3 · Vector arithmetic</h3>
        <div class="row"><input id="e-a" value="${esc(st.a)}" style="width:90px"> − <input id="e-b" value="${esc(st.b)}" style="width:90px">
          + <input id="e-c" value="${esc(st.c)}" style="width:90px"><button id="e-an">=</button></div>
        <div class="hint">The famous word2vec trick. In an LLM's <i>input</i> embeddings it works only partly: the nearest rows to
          king − man + woman are usually still king-like, with queen close by. The real meaning is built up by the layers, not stored in this table.</div>
        <div id="e-an-out"></div>
      </section>
    </div>
    <section class="panel stack">
      <h3>4 · A map of words</h3>
      <div class="row">${Object.keys(SETS).map((k) => `<button class="preset">${esc(k)}</button>`).join("")}</div>
      <textarea id="e-words" rows="2">${esc(st.words)}</textarea>
      <div class="row"><button class="primary" id="e-map">Draw map</button><span class="small muted" id="e-map-info"></span></div>
      <div class="two"><div id="e-scatter"></div><div id="e-cos"></div></div>
      <div class="hint">Each vector has thousands of dimensions; this flattens them to 2 with PCA (the two directions along which these
        words differ most), so distances are only approximate. The table on the right is exact: cosine similarity between every pair.</div>
    </section>
  </div>`;
  $("#e-matrix").value = st.matrix;
  const info = () => {
    const a = archOf(st.model);
    $("#e-info").textContent = `${fmt.n(a.vocab_size)} rows × ${fmt.n(a.hidden_size)} numbers` + (a.tied_embeddings
      ? " · tied: the output layer reuses the input matrix" : " · untied: the output layer is a separate matrix");
    $("#e-matrix").querySelector('[value="output"]').disabled = !!a.tied_embeddings;
    if (a.tied_embeddings && st.matrix === "output") { st.matrix = "input"; $("#e-matrix").value = "input"; }
  };
  info();
  const err = (el, e) => { $(el).innerHTML = `<span class="bad">${esc(e.message)}</span>`; };
  const busy = (el) => { $(el).innerHTML = `<span class="muted">Working… (the first request loads the model)</span>`; };

  const lookup = async () => {
    st.text = $("#e-text").value; save(); busy("#e-rows");
    try {
      const r = await api("/api/embeddings", { model: st.model, text: st.text, matrix: st.matrix });
      const all = r.tokens.flatMap((t) => t.vector.map(Math.abs)).sort((x, y) => x - y);
      const scale = all[Math.floor(all.length * 0.99)] || 1;          // 99th percentile = full color
      $("#e-rows").innerHTML = `<div class="small muted">Each strip is one token's ${fmt.n(r.matrix.dims)}-number vector, one pixel per number
          (<span style="color:#d33">red</span> positive, <span style="color:#36c">blue</span> negative). Hover a strip to read values. Identical tokens get identical rows.</div>
        <div class="strips">${r.tokens.map((t, i) => `<div class="striprow"><span class="tokid">${tokSpan(t.text)}<small>${t.id}</small></span>
          <canvas data-i="${i}"></canvas><span class="small muted mono">‖v‖ ${t.stats.norm.toFixed(2)}</span></div>`).join("")}</div>
        <div id="e-hover" class="small mono muted">&nbsp;</div>
        <details><summary>Cosine similarity between these tokens</summary>${cosTable(r.tokens.map((t) => t.text), r.cos)}</details>`;
      $$(".strips canvas", view).forEach((c) => {
        const t = r.tokens[+c.dataset.i];
        drawStrip(c, t.vector, scale);
        c.onmousemove = (e) => { const d = Math.floor((e.offsetX / c.clientWidth) * t.vector.length);
          $("#e-hover").textContent = `"${visible(t.text)}" (id ${t.id}) · dimension ${d}: ${t.vector[d]}  ·  biggest: ${t.top_dims.slice(0, 4).map(([k, v]) => `#${k}=${v}`).join(" ")}`; };
      });
    } catch (e) { err("#e-rows", e); }
  };
  const nnList = (rows) => barsHtml(rows.map((n) => ({ id: n.id, text: n.text, p: Math.max(0, n.cos) })))
    .replace(/(\d+(\.\d+)?)%<\/span>/g, (m, v) => (v / 100).toFixed(2) + " cos</span>");
  const nn = async () => {
    st.word = $("#e-word").value; save(); busy("#e-nn-out");
    try { const r = await api("/api/neighbors", { model: st.model, word: st.word, matrix: st.matrix });
      $("#e-nn-out").innerHTML = `<div class="small muted">"${esc(st.word)}" = ${r.terms[0].pieces.map((p) => `<span class="mono">${esc(visible(p))}</span>`).join(" + ")}</div>` + nnList(r.neighbors);
    } catch (e) { err("#e-nn-out", e); }
  };
  const an = async () => {
    Object.assign(st, { a: $("#e-a").value, b: $("#e-b").value, c: $("#e-c").value }); save(); busy("#e-an-out");
    try { const r = await api("/api/analogy", { model: st.model, plus: [st.a, st.c], minus: [st.b], matrix: st.matrix });
      $("#e-an-out").innerHTML = nnList(r.neighbors);
    } catch (e) { err("#e-an-out", e); }
  };
  const map = async () => {
    st.words = $("#e-words").value; save(); busy("#e-scatter"); $("#e-cos").innerHTML = "";
    const words = st.words.split(/[,\n]/).map((w) => w.trim()).filter(Boolean);
    try {
      const r = await api("/api/project", { model: st.model, words, matrix: st.matrix });
      $("#e-map-info").textContent = `the 2 directions shown capture ${fmt.pct(r.explained[0] + r.explained[1])} of how these words differ`;
      const xs = r.points.map((p) => p.x), ys = r.points.map((p) => p.y);
      const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      const W = 520, H = 380, pad = 40;
      const X = (x) => pad + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * pad), Y = (y) => H - pad - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * pad);
      $("#e-scatter").innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="scatter">${r.points.map((p) => `<g><circle cx="${X(p.x)}" cy="${Y(p.y)}" r="4"></circle>
        <text x="${X(p.x) + 6}" y="${Y(p.y) + 4}">${esc(p.word)}${p.ids.length > 1 ? `<tspan class="multi"> (${p.ids.length} tok)</tspan>` : ""}</text>
        <title>${esc(p.word)} = ${esc(p.pieces.join(" + "))}</title></g>`).join("")}</svg>`;
      $("#e-cos").innerHTML = cosTable(r.points.map((p) => p.word), r.cos);
    } catch (e) { err("#e-scatter", e); }
  };
  $("#e-go").onclick = lookup; $("#e-text").onkeydown = (e) => { if (e.key === "Enter") lookup(); };
  $("#e-nn").onclick = nn; $("#e-word").onkeydown = (e) => { if (e.key === "Enter") nn(); };
  $("#e-an").onclick = an; $("#e-map").onclick = map;
  $$(".preset", view).forEach((b) => b.onclick = () => { $("#e-words").value = SETS[b.textContent]; map(); });
  $("#e-model").onchange = (e) => { st.model = e.target.value; save(); info(); lookup(); };
  $("#e-matrix").onchange = (e) => { st.matrix = e.target.value; save(); lookup(); };
  lookup();
}

// ================================================================== INSIDE THE MODEL (forward pass)
const KIND_COLORS = { embedding: "var(--seg-gen)", mamba: "var(--seg-tools)", attention: "var(--seg-user)", mlp: "var(--seg-assistant)",
  "attention+mlp": "var(--seg-user)" };
const KIND_LABEL = { embedding: "embedding lookup", mamba: "Mamba-2", attention: "attention", mlp: "MLP", "attention+mlp": "attention + MLP" };

function viewForward(view) {
  const st = store.get("fwd", {});
  Object.assign(st, { model: "smollm3-base", text: "The capital of France is", layer: null, head: "avg", ...st });
  if (!modelById(st.model).downloaded) st.model = "smollm3-base";
  const save = () => store.set("fwd", st);
  view.innerHTML = `
  <div class="page-head"><h1>Inside the model: one forward pass</h1>
    <p>Everything a model does to produce one next token, with the real numbers. The text becomes ids, the ids become vectors, a
    stack of layers transforms those vectors, and the output layer turns the last one into a score for every token in the vocabulary.
    The <b>logit lens</b> asks, after each layer: "if the model stopped here, what would it predict?"</p></div>
  <section class="panel stack" style="margin-bottom:14px">
    <div class="row"><label class="small">Model <select id="f-model">${modelOpts(st.model, (m) => !m.think)}</select></label>
      <input id="f-text" value="${esc(st.text)}" style="flex:1;min-width:240px"><button class="primary" id="f-go">Run forward pass</button></div>
    <div class="row small muted">Try: <a href="#" class="ex">The capital of France is</a> · <a href="#" class="ex">1, 2, 3, 4,</a> ·
      <a href="#" class="ex">The opposite of hot is</a> · <a href="#" class="ex">def add(a, b):\\n    return</a> · <a href="#" class="ex">class User &lt; ApplicationRecord\\n  has_many :</a></div>
  </section>
  <div id="f-out"></div>`;
  $$(".ex", view).forEach((a) => a.onclick = (e) => { e.preventDefault(); $("#f-text").value = a.textContent.replace(/\\n/g, "\n"); run(); });
  const out = $("#f-out");
  let tr = null, runId = 0;

  async function run() {
    st.text = $("#f-text").value; st.model = $("#f-model").value; save();
    const my = ++runId;
    out.innerHTML = `<p class="muted">Running ${esc(st.model)} layer by layer… (the first request loads the model)</p>`;
    let r;
    try { r = await api("/api/trace", { model: st.model, text: st.text, top_k: 8 }); } catch (e) { if (my === runId) out.innerHTML = `<p class="bad">${esc(e.message)}</p>`; return; }
    if (!view.isConnected || my !== runId) return;          // a newer run started meanwhile
    tr = { ...r, text: st.text };
    const a = tr.arch, L = tr.layers.length, P = tr.tokens.length, last = tr.states[tr.states.length - 1];
    const kinds = {}; tr.layers.forEach((l) => kinds[l.kind] = (kinds[l.kind] || 0) + 1);
    const first = tr.states.findIndex((s) => s.rank_final === 0 && tr.states.slice(tr.states.indexOf(s)).every((x) => x.rank_final === 0));
    out.innerHTML = `
    <section class="panel">
      <h3>The pipeline</h3>
      <div class="pipe">
        <div class="pbox"><b>Text</b><span>${fmt.n([...st.text].length)} characters</span></div><i>→</i>
        <div class="pbox"><b>Tokens</b><span>${P} ids</span><a href="#/tokenizer">tokenizer →</a></div><i>→</i>
        <div class="pbox"><b>Embedding lookup</b><span>${P} rows of a ${fmt.n(a.vocab_size)} × ${fmt.n(a.hidden_size)} matrix</span><a href="#/embed">embeddings →</a></div><i>→</i>
        <div class="pbox"><b>${L} layers</b><span>${Object.entries(kinds).map(([k, n]) => `${n} ${KIND_LABEL[k]}`).join(", ")}</span></div><i>→</i>
        <div class="pbox"><b>Final norm + output layer</b><span>${fmt.n(a.hidden_size)} → ${fmt.n(a.vocab_size)} scores${a.tied_embeddings ? " (reuses the embedding matrix)" : ""}</span></div><i>→</i>
        <div class="pbox"><b>Softmax</b><span>next token <span class="mono">${esc(visible(tr.final.text))}</span> ${fmt.pct(last.top[0].p)}</span><a href="#/next">next token →</a></div>
      </div>
      <div class="tokens chips withids" style="margin-top:10px">${tr.tokens.map((t, i) => tokChip(t, i, true)).join("")}</div>
      <div class="hint">Each token is processed in parallel at every layer; only the <i>last</i> position's vector is used to predict what comes next.
        Sanity check: running the layers one by one reproduces the model's own output (max difference ${tr.check_max_abs_diff.toFixed(3)} in logits, rounding).</div>
    </section>
    <section class="panel" style="margin-top:14px">
      <h3>Layer by layer, at the last position</h3>
      <div class="layerstrip">${tr.states.map((s, i) => `<div class="lcell ${s.kind}" data-i="${i}" title="${s.index < 0 ? "embedding" : "layer " + s.index}: ${KIND_LABEL[s.kind]}"
        style="background:${KIND_COLORS[s.kind]};opacity:${0.35 + 0.65 * Math.min(1, (s.change ?? 0.3) / 0.6)}"></div>`).join("")}</div>
      <div class="legend" style="margin:4px 0 10px">${Object.keys(kinds).concat(["embedding"]).map((k) => `<span><i style="background:${KIND_COLORS[k]}"></i>${KIND_LABEL[k]}</span>`).join("")}
        <span>· brighter = the layer changed the vector more</span></div>
      <div class="small" style="margin-bottom:8px">${first > 0 ? `The final answer <span class="mono">${esc(visible(tr.final.text))}</span> becomes the top prediction at
        <b>${tr.states[first].index < 0 ? "the embedding" : "layer " + tr.states[first].index}</b> and stays there.` : ""}
        ${a.mamba_layers ? `Only ${a.attention_layers} of ${L} layers are attention; ${a.mamba_layers} are Mamba-2 (a recurrent "state space" layer that reads the sequence
        in order and keeps a fixed-size memory) and the rest are MLPs. The attention layers have <b>no positional encoding</b>: word order reaches them only through the Mamba layers.`
        : `Every layer is attention followed by an MLP; ${tr.layers.filter((l) => !l.rope).length} of them use no positional encoding (NoPE).`}</div>
      <div class="scroll" style="max-height:520px"><table class="small layers"><thead><tr><th>layer</th><th>type</th><th>prediction if it stopped here</th>
        <th title="probability and rank of the final answer at this layer">final answer</th><th title="length of the vector">‖h‖</th><th title="how much this layer changed the vector">change</th></tr></thead>
        <tbody>${tr.states.map((s, i) => `<tr class="${s.kind.includes("attention") ? "click" : ""}" data-i="${i}">
          <td class="mono">${s.index < 0 ? "emb" : s.index}</td><td><i class="kdot" style="background:${KIND_COLORS[s.kind]}"></i>${KIND_LABEL[s.kind]}${s.kind.includes("attention") ? ' <a href="#" class="att">attention →</a>' : ""}</td>
          <td>${s.top.slice(0, 4).map((t, k) => `<span class="mono ${k ? "muted" : ""}">${esc(visible(t.text)) || "∅"}</span> <span class="muted">${fmt.pct(t.p)}</span>`).join(" · ")}</td>
          <td><span class="pbar"><span style="width:${(s.p_final * 100).toFixed(1)}%"></span></span> ${fmt.pct(s.p_final)} <span class="muted">#${s.rank_final + 1}</span></td>
          <td class="mono">${s.norm.toFixed(0)}</td><td><span class="pbar"><span style="width:${Math.min(100, (s.change ?? 0) * 100).toFixed(0)}%;background:var(--seg-tools)"></span></span></td></tr>`).join("")}</tbody></table></div>
      <div class="hint">The logit lens applies the final norm and output layer to an intermediate vector. It's a rough probe: early layers aren't
        trying to be readable this way, so their "predictions" often look like junk. Watch the final answer's <b>rank</b> fall as the layers work.</div>
    </section>
    <section class="panel" style="margin-top:14px" id="f-att"></section>
    <section class="panel" style="margin-top:14px">
      <h3>Logit lens at every position</h3>
      <div class="hint" style="margin-bottom:6px">Column = position in the text, row = layer. Each cell is the token the model would predict
        <i>next</i> at that position if it stopped at that layer; green = confident. A <b>bold</b> cell matches the token that actually comes next in your text.</div>
      <div class="scroll lens">${lensGrid(tr)}</div>
    </section>`;
    $$(".layers tr.click", out).forEach((tr_) => tr_.onclick = (e) => { e.preventDefault(); showAtt(tr.states[+tr_.dataset.i].index); });
    $$(".layerstrip .lcell", out).forEach((c) => c.onclick = () => { const s = tr.states[+c.dataset.i]; if (s.kind.includes("attention")) showAtt(s.index); });
    const firstAtt = tr.layers.find((l) => l.kind.includes("attention"));
    const keep = tr.layers.find((l) => l.index === st.layer && l.kind.includes("attention"));
    showAtt((keep || firstAtt)?.index ?? null);
  }

  function lensGrid(tr) {
    const P = tr.tokens.length;
    const head = `<tr><th></th>${tr.tokens.map((t) => `<th title="id ${t.id}">${esc(visible(t.text))}</th>`).join("")}</tr>`;
    const rows = tr.grid.map((row, li) => { const s = tr.states[li];
      return `<tr><th>${s.index < 0 ? "emb" : s.index}<i class="kdot" style="background:${KIND_COLORS[s.kind]}"></i></th>${row.map(([id, text, p], pos) => {
        const hit = pos + 1 < P && tr.tokens[pos + 1].id === id;
        return `<td class="${hit ? "hit" : ""}" style="background:${probColor(p)}" title="layer ${s.index} · position ${pos} · ${esc(JSON.stringify(text))} ${fmt.pct(p)}">${esc(visible(text).slice(0, 7)) || "∅"}</td>`; }).join("")}</tr>`; });
    return `<table class="lensgrid"><thead>${head}</thead><tbody>${rows.reverse().join("")}</tbody></table>`;
  }

  async function showAtt(layer) {
    const box = $("#f-att");
    if (!box) return;
    if (layer == null) { box.innerHTML = ""; return; }
    st.layer = layer; save();
    const my = runId, t = tr;
    box.innerHTML = `<h3>Attention in layer ${layer}</h3><p class="muted">Computing…</p>`;
    let r;
    try { r = await api("/api/attention", { model: t.model, text: t.text, layer }); } catch (e) { if (my === runId) box.innerHTML = `<p class="bad">${esc(e.message)}</p>`; return; }
    if (my !== runId || !box.isConnected) return;
    const attLayers = tr.layers.filter((l) => l.kind.includes("attention")).map((l) => l.index);
    box.innerHTML = `
      <div class="row" style="justify-content:space-between"><h3>Attention in layer ${layer}</h3>
        <div class="row small"><label>layer <select id="a-layer">${attLayers.map((i) => `<option ${i === layer ? "selected" : ""}>${i}</option>`).join("")}</select></label>
        <label>head <select id="a-head"><option value="avg">average of ${r.heads}</option>${r.weights.map((_, h) => `<option value="${h}">${h} (${r.entropy_bits[h]} bits)</option>`).join("")}</select></label></div></div>
      <div class="small muted" style="margin-bottom:6px">Row = the token doing the reading, column = the earlier token it reads from; darker = more weight
        (each row sums to 1). ${r.heads} query heads share ${r.kv_heads} key/value heads (grouped-query attention).
        ${r.rope ? "This layer uses rotary position embeddings (RoPE)." : "This layer has no positional encoding: it sees <i>what</i> tokens are, not where, except through what earlier layers mixed in."}
        Low "bits" = a focused head; high = spread out. Many heads dump weight on the first token (an "attention sink").</div>
      <div class="scroll" id="a-map"></div>`;
    const draw = () => {
      const h = $("#a-head").value;
      const W = h === "avg" ? r.weights[0].map((row, i) => row.map((_, j) => r.weights.reduce((s, hw) => s + hw[i][j], 0) / r.heads)) : r.weights[+h];
      $("#a-map").innerHTML = `<table class="attmap"><thead><tr><th></th>${r.tokens.map((t) => `<th><span>${esc(visible(t.text))}</span></th>`).join("")}</tr></thead><tbody>
        ${W.map((row, i) => `<tr><th>${esc(visible(r.tokens[i].text))}</th>${row.map((w, j) => j > i ? "<td></td>"
          : `<td style="background:rgba(47,111,222,${Math.min(1, w * 1.6).toFixed(3)})" title="${esc(r.tokens[i].text)} → ${esc(r.tokens[j].text)}: ${(w * 100).toFixed(1)}%"></td>`).join("")}</tr>`).join("")}</tbody></table>`;
    };
    $("#a-head").value = st.head in r.weights || st.head === "avg" ? st.head : "avg";
    $("#a-head").onchange = (e) => { st.head = e.target.value; save(); draw(); };
    $("#a-layer").onchange = (e) => showAtt(+e.target.value);
    draw();
  }

  $("#f-go").onclick = run;
  $("#f-text").onkeydown = (e) => { if (e.key === "Enter") run(); };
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
  <div class="page-head"><h1>How it works</h1><p>smol-lab is an OpenAI-compatible server for small, fully open models
    (SmolLM3-3B and Nemotron Nano 9B v2) that shows its work.</p></div>
  <div class="grid">
    <section class="panel stack">
      <h2>From pretraining to tool calling</h2>
      <ol>
        <li><b>Random init</b>: <span class="mono">smollm3-random</span> is the architecture before any training: random weights, random tokens.</li>
        <li><b>Pretraining</b>: <span class="mono">smollm3-base</span> learned to predict the next token on ~11 trillion tokens of web, code and math.
          It knows a lot, but it only continues text. Try it in <a href="#/next">Next token</a> and <a href="#/compare">Training stages</a>.</li>
        <li><b>Mid-training</b> (<span class="mono">smollm3-midtrain</span>): more training on reasoning traces, teaching step-by-step thinking.</li>
        <li><b>Supervised fine-tuning (SFT)</b> (<span class="mono">smollm3-sft</span>): example conversations in the chat template's format teach it to answer, follow instructions and call tools.</li>
        <li><b>Preference optimization (APO)</b> (<span class="mono">smollm3-apo</span>): pairs of better/worse answers nudge it toward preferred responses.</li>
        <li><b>Model merging</b>: averaging checkpoints recovers long-context skills. The result is <span class="mono">smollm3</span>.</li>
      </ol>
      <h2 style="margin-top:12px">Nemotron Nano 9B v2 (NVIDIA)</h2>
      <ol>
        <li><b>Pretraining</b>: a 12B hybrid model trained on ~20 trillion tokens (the open Nemotron Pretraining Dataset), then
          <b>pruned and distilled</b> to 9B with ~480B more tokens. That is <span class="mono">nemotron-base</span>.</li>
        <li><b>Post-training</b>: SFT plus reinforcement learning (NeMo-RL) on the open Nemotron Post-Training datasets:
          <span class="mono">nemotron</span> (reasoning off) and <span class="mono">nemotron-think</span> (on).</li>
        <li><b>Architecture</b>: of its 56 layers only 4 are attention; 27 are <b>Mamba-2</b> layers, which read the sequence in order
          and keep a fixed-size memory instead of a growing KV cache, and 25 are MLPs. Compare them in <a href="#/forward">Inside the model</a>.</li>
      </ol>
      <p>At inference time, chat messages, tool definitions and tool results all become <i>one string</i> via the chat template
        (see any run's “What the model saw”). Tool calls are text the model writes between <span class="mono">&lt;tool_call&gt;</span> tags
        (SmolLM3) or as a JSON list inside <span class="mono">&lt;TOOLCALL&gt;</span> (Nemotron);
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
      ${[...new Set(models.map((m) => m.family))].map((fam) => { const m = models.find((x) => x.family === fam && x.arch); const a = m?.arch;
        if (!a) return fam === "nemotron" ? `<p class="small muted" style="margin-top:8px"><b>Nemotron</b>: no 8-bit MLX build exists on the Hub. Convert it once
          (≈18 GB download per model, 9.4 GB result) with <span class="mono">mlx_lm.convert --hf-path nvidia/NVIDIA-Nemotron-Nano-9B-v2 -q --q-bits 8
          --mlx-path ~/models/NVIDIA-Nemotron-Nano-9B-v2-8bit</span> (and the same for <span class="mono">-Base</span>).</p>` : "";
        return `<p class="small muted" style="margin-top:8px"><b>${esc(m.family_name)}</b>: ${a.layers} layers${a.layer_pattern ? ` (${a.mamba_layers} Mamba-2, ${a.attention_layers} attention, ${a.mlp_layers} MLP)` : ""},
        ${a.attention_heads} attention heads sharing ${a.kv_heads} key/value heads (GQA), head size ${a.head_dim}, hidden size ${fmt.n(a.hidden_size)},
        vocabulary ${fmt.n(a.vocab_size)}, context ${fmt.n(a.max_context)}${a.nope_layers ? `, ${a.nope_layers} layers without positional encoding (NoPE)` : ""}${a.positional_encoding ? `, positional encoding: ${esc(a.positional_encoding)}` : ""}.
        Each token in the context costs ${fmt.n(a.kv_bytes_per_token)} bytes of KV cache${a.mamba_state_bytes ? `, plus a fixed ${fmt.mb(a.mamba_state_bytes / 1e6)} of Mamba state at any length` : ""}.
        ${a.tied_embeddings ? "Input and output embeddings are tied." : "Input and output embeddings are separate matrices."}</p>`; }).join("")}
    </section>
  </div>`;
}

// ------------------------------------------------------------------ boot
(async () => {
  pollHealth(); setInterval(pollHealth, 10000);
  try { models = (await api("/api/models")).models; } catch { models = []; }
  route();
})();
