/*! 本文件由 esbuild 从 visualization/src 构建，请勿手工编辑；在 visualization/ 下运行 npm run build 重新生成。 */
"use strict";
(() => {
  // src/constants.ts
  var API = {
    overview: "/api/overview",
    predictions: "/api/predictions",
    analysis: "/api/analysis",
    provenance: "/api/provenance",
    runs: "/api/runs"
  };
  var REQUEST_TIMEOUT_MS = 2e4;
  var POST_TIMEOUT_MS = 6e4;
  var PAGE_HINT = 2e3;
  var MAX_PAGES = 40;
  var POLL_FIRST_MS = 1200;
  var POLL_MAX_MS = 3e3;
  var POLL_LIMIT_MS = 20 * 60 * 1e3;
  var POLL_MAX_ERRORS = 5;
  var MAX_FILE_BYTES = 8 * 1024 * 1024;
  var RUN_KEY = "htl-sentiment-viz:active-run";
  var SVG_NS = "http://www.w3.org/2000/svg";
  var FIELD_LABELS = {
    accuracy: "Accuracy",
    acc: "Accuracy",
    macro_f1: "Macro-F1",
    macroF1: "Macro-F1",
    negative_recall: "\u8D1F\u7C7B\u53EC\u56DE",
    positive_recall: "\u6B63\u7C7B\u53EC\u56DE",
    ece: "ECE",
    ece_n_bins: "ECE \u5206\u7BB1\u6570",
    n_samples: "\u6837\u672C\u6570",
    num_samples: "\u6837\u672C\u6570",
    threshold: "\u5224\u5B9A\u9608\u503C",
    decision_threshold: "\u5224\u5B9A\u9608\u503C",
    negative_support: "\u8D1F\u7C7B\u6837\u672C\u6570",
    positive_support: "\u6B63\u7C7B\u6837\u672C\u6570",
    split: "\u6570\u636E\u5212\u5206",
    device: "\u8BBE\u5907",
    batch_size: "\u6279\u5927\u5C0F",
    precision: "\u7CBE\u5EA6",
    max_len: "\u6700\u5927\u8F93\u5165\u957F\u5EA6",
    head_max_len: "\u51B3\u7B56\u5934\u6700\u5927\u957F\u5EA6",
    calibration: "\u6821\u51C6",
    inference_option_order: "\u9009\u9879\u987A\u5E8F",
    latency_scope: "\u8BA1\u65F6\u53E3\u5F84",
    empty_review_fallback: "\u7A7A\u8BC4\u8BBA\u56DE\u9000",
    empty_review_fallback_count: "\u7A7A\u8BC4\u8BBA\u56DE\u9000\u6761\u6570",
    model_load_sec: "\u6A21\u578B\u52A0\u8F7D\u8017\u65F6 (s)",
    inference_sec: "\u7EAF\u63A8\u7406\u8017\u65F6 (s)",
    avg_inference_ms: "\u5E73\u5747\u5355\u6761\u8017\u65F6 (ms)",
    median_inference_ms: "\u4E2D\u4F4D\u5355\u6761\u8017\u65F6 (ms)",
    p95_inference_ms: "P95 \u5355\u6761\u8017\u65F6 (ms)",
    total_wall_sec: "\u8FD0\u884C\u5899\u949F\u8017\u65F6 (s)",
    model_reused: "\u6A21\u578B\u590D\u7528",
    service_start_sec: "\u670D\u52A1\u542F\u52A8\u8017\u65F6 (s)",
    revision: "\u6A21\u578B revision",
    model_id: "\u6A21\u578B",
    encoder_fingerprint: "\u7F16\u7801\u5668\u6307\u7EB9",
    encoder_frozen: "\u7F16\u7801\u5668\u51BB\u7ED3",
    frozen_params: "\u51BB\u7ED3\u53C2\u6570\u91CF",
    trainable_params: "\u53EF\u8BAD\u7EC3\u53C2\u6570\u91CF",
    source: "\u6570\u636E\u6765\u6E90",
    source_sha256: "\u6E90\u6587\u4EF6 SHA-256",
    sha256: "SHA-256",
    split_csv: "\u5212\u5206\u6587\u4EF6",
    predictions_csv: "\u9884\u6D4B\u4EA7\u7269",
    run_dir: "\u8FD0\u884C\u76EE\u5F55",
    load_seconds: "\u6A21\u578B\u52A0\u8F7D\u8017\u65F6 (s)",
    train_config: "\u8BAD\u7EC3\u914D\u7F6E",
    calibration_scope: "\u6821\u51C6\u8303\u56F4",
    calibration_model: "\u6821\u51C6\u5668",
    baseline_model: "\u57FA\u7EBF\u6A21\u578B",
    laya_weight: "Laya \u6743\u91CD",
    baseline_weight: "\u57FA\u7EBF\u6743\u91CD",
    fit_scope: "\u62DF\u5408\u8303\u56F4",
    ids_unique_across_splits: "\u8DE8\u5212\u5206 ID \u552F\u4E00",
    no_exact_text_overlap_across_splits: "\u8DE8\u5212\u5206\u65E0\u91CD\u590D\u6587\u672C",
    row_count_preserved: "\u884C\u6570\u4FDD\u6301\u4E00\u81F4",
    seed: "\u968F\u673A\u79CD\u5B50",
    rows: "\u884C\u6570",
    total_rows: "\u603B\u884C\u6570",
    source_rows: "\u6E90\u6587\u4EF6\u884C\u6570",
    best_epoch: "\u6700\u4F73 epoch",
    temperature: "\u6E29\u5EA6",
    confidence_threshold: "\u7F6E\u4FE1\u56DE\u9000\u9608\u503C",
    fusion: "\u878D\u5408",
    method: "\u65B9\u6CD5",
    head: "\u51B3\u7B56\u5934",
    python: "Python",
    topic: "\u8BFE\u9898\u7F16\u53F7"
  };
  var SLICE_NAMES = {
    negation: "\u542B\u5426\u5B9A",
    contrast: "\u542B\u8F6C\u6298",
    both: "\u5426\u5B9A + \u8F6C\u6298",
    plain: "\u65E0\u6807\u8BB0",
    overall: "\u5168\u91CF"
  };
  var OOD_NAMES = {
    maide: "MAiDE-up \u771F\u5B9E\u4E2D\u6587\u8BC4\u8BBA",
    maide_up: "MAiDE-up \u771F\u5B9E\u4E2D\u6587\u8BC4\u8BBA",
    maide_up_all_data: "MAiDE-up \u771F\u5B9E\u4E2D\u6587\u8BC4\u8BBA",
    sample: "\u5B98\u65B9\u6837\u4F8B",
    official_sample: "\u5B98\u65B9\u6837\u4F8B",
    sample_10: "\u5B98\u65B9\u6837\u4F8B",
    kaggle: "Kaggle \u643A\u7A0B\u8BC4\u8BBA",
    kaggle_ctrip: "Kaggle \u643A\u7A0B\u8BC4\u8BBA",
    online_shopping: "online_shopping \u9152\u5E97\u7C7B",
    online_shopping_hotel: "online_shopping \u9152\u5E97\u7C7B",
    transfer: "\u57DF\u5916\u8FC1\u79FB\u96C6"
  };
  var STATUS_MAP = {
    queued: "queued",
    pending: "queued",
    accepted: "queued",
    waiting: "queued",
    created: "queued",
    running: "running",
    in_progress: "running",
    started: "running",
    processing: "running",
    success: "success",
    succeeded: "success",
    completed: "success",
    done: "success",
    finished: "success",
    ok: "success",
    failed: "failed",
    error: "failed",
    failure: "failed",
    interrupted: "failed",
    cancelled: "cancelled",
    canceled: "cancelled",
    aborted: "cancelled"
  };
  var STATUS_TEXT = {
    idle: "\u7A7A\u95F2",
    submitting: "\u63D0\u4EA4\u4E2D",
    queued: "\u6392\u961F\u4E2D",
    running: "\u8FD0\u884C\u4E2D",
    success: "\u5DF2\u5B8C\u6210",
    failed: "\u5931\u8D25",
    cancelled: "\u5DF2\u53D6\u6D88",
    unknown: "\u72B6\u6001\u672A\u77E5"
  };

  // src/utils.ts
  function $(sel, root) {
    return (root || document).querySelector(sel);
  }
  function $$(sel, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(sel));
  }
  function appendKids(el, kids) {
    for (const kid of kids) {
      if (kid === null || kid === void 0 || kid === false) continue;
      if (Array.isArray(kid)) {
        appendKids(el, kid);
        continue;
      }
      el.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
  }
  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    if (props) {
      for (const key of Object.keys(props)) {
        const value = props[key];
        if (value === null || value === void 0 || value === false) continue;
        if (key === "class") el.className = String(value);
        else if (key === "text") el.textContent = String(value);
        else if (key === "dataset") Object.assign(el.dataset, value);
        else if (key.slice(0, 2) === "on" && typeof value === "function") {
          el.addEventListener(key.slice(2).toLowerCase(), value);
        } else if (value === true) el.setAttribute(key, "");
        else el.setAttribute(key, String(value));
      }
    }
    appendKids(el, kids);
    return el;
  }
  function s(tag, attrs, ...kids) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const key of Object.keys(attrs)) {
        const value = attrs[key];
        if (value === null || value === void 0 || value === false) continue;
        el.setAttribute(key, String(value));
      }
    }
    appendKids(el, kids);
    return el;
  }
  function clear(el) {
    if (!el) return;
    while (el.firstChild) el.removeChild(el.firstChild);
  }
  function isObj(v) {
    return v !== null && typeof v === "object" && !Array.isArray(v);
  }
  function pick(obj, ...keys) {
    if (!isObj(obj)) return void 0;
    for (const key of keys) {
      const value = obj[key];
      if (value !== void 0 && value !== null) return value;
    }
    return void 0;
  }
  function firstObj(obj, keys) {
    if (!isObj(obj)) return null;
    for (const key of keys) {
      if (isObj(obj[key])) return obj[key];
    }
    return null;
  }
  function firstArray(obj, keys) {
    if (!isObj(obj)) return null;
    for (const key of keys) {
      if (Array.isArray(obj[key])) return obj[key];
    }
    return null;
  }
  function num(v) {
    if (v === null || v === void 0) return null;
    if (typeof v === "number") return Number.isFinite(v) ? v : null;
    if (typeof v === "string") {
      const t = v.trim();
      if (!t) return null;
      const n = Number(t);
      return Number.isFinite(n) ? n : null;
    }
    return null;
  }
  function str(v) {
    if (typeof v === "string") return v;
    if (typeof v === "number" && Number.isFinite(v)) return String(v);
    return null;
  }
  function toBool(v) {
    if (v === true || v === false) return v;
    if (v === 1 || v === 0) return v === 1;
    if (typeof v === "string") {
      const t = v.trim().toLowerCase();
      if (["true", "1", "yes", "y", "\u662F"].indexOf(t) >= 0) return true;
      if (["false", "0", "no", "n", "\u5426"].indexOf(t) >= 0) return false;
    }
    return null;
  }
  function toStrings(v) {
    if (v === null || v === void 0) return [];
    if (typeof v === "string") return v.trim() ? [v.trim()] : [];
    if (Array.isArray(v)) {
      return v.map((item) => {
        if (typeof item === "string") return item.trim();
        if (isObj(item)) return str(pick(item, "text", "message", "note", "detail", "content"));
        return str(item);
      }).filter((x) => !!x);
    }
    if (isObj(v)) {
      const one = str(pick(v, "text", "message", "note", "detail", "content"));
      return one ? [one] : [];
    }
    return [];
  }
  var LABEL_ALIASES = {
    0: 0,
    1: 1,
    neg: 0,
    negative: 0,
    neg_label: 0,
    "\u8D1F\u5411": 0,
    "\u8D1F": 0,
    "\u5DEE\u8BC4": 0,
    pos: 1,
    positive: 1,
    pos_label: 1,
    "\u6B63\u5411": 1,
    "\u6B63": 1,
    "\u597D\u8BC4": 1
  };
  function normalizeLabel(v) {
    if (v === null || v === void 0 || v === "") return { code: null, text: "\u2014" };
    if (typeof v === "number" || typeof v === "string" && /^-?\d+$/.test(v.trim())) {
      const n = Number(v);
      if (n === 0) return { code: 0, text: "\u8D1F\u5411" };
      if (n === 1) return { code: 1, text: "\u6B63\u5411" };
      return { code: null, text: String(v) };
    }
    const key = String(v).trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(LABEL_ALIASES, key)) {
      const code = LABEL_ALIASES[key];
      if (code !== void 0) return { code, text: code === 0 ? "\u8D1F\u5411" : "\u6B63\u5411" };
    }
    return { code: null, text: String(v) };
  }
  function fieldLabel(key) {
    if (Object.prototype.hasOwnProperty.call(FIELD_LABELS, key)) {
      const label = FIELD_LABELS[key];
      if (label !== void 0) return label;
    }
    return key;
  }
  var INT_FMT = new Intl.NumberFormat("zh-CN");
  function fmtInt(v) {
    return v === null || v === void 0 ? "\u2014" : INT_FMT.format(v);
  }
  function fmt4(v) {
    return v === null || v === void 0 ? "\u2014" : v.toFixed(4);
  }
  function fmtPct(v, digits) {
    return v === null || v === void 0 ? "\u2014" : (v * 100).toFixed(digits === void 0 ? 2 : digits) + "%";
  }
  function fmtMs(v, digits) {
    return v === null || v === void 0 ? "\u2014" : v.toFixed(digits === void 0 ? 2 : digits);
  }
  function fmtSec(v) {
    return v === null || v === void 0 ? "\u2014" : v.toFixed(2) + " s";
  }
  function fmtBytes(n) {
    if (n === null || n === void 0) return "\u2014";
    if (n < 1024) return n + " B";
    if (n < 1048576) return (n / 1024).toFixed(1) + " KB";
    return (n / 1048576).toFixed(2) + " MB";
  }
  function fmtDuration(ms) {
    const total = Math.max(0, Math.floor(ms / 1e3));
    const mm = String(Math.floor(total / 60)).padStart(2, "0");
    const ss = String(total % 60).padStart(2, "0");
    return mm + ":" + ss;
  }
  function fmtClock(date) {
    const p = (n) => String(n).padStart(2, "0");
    return p(date.getHours()) + ":" + p(date.getMinutes()) + ":" + p(date.getSeconds());
  }
  function splitLabel(v) {
    if (!v) return null;
    const key = String(v).trim().toLowerCase();
    if (key === "test" || key === "holdout" || key === "internal_test") return "\u5185\u90E8\u7559\u51FA\u96C6";
    if (key === "validation" || key === "val" || key === "dev") return "\u5F00\u53D1\u6C60\uFF08validation\uFF09";
    if (key === "train" || key === "training") return "\u8BAD\u7EC3\u96C6";
    return String(v);
  }
  function looksMono(v) {
    if (typeof v !== "string") return false;
    return /^[0-9a-f]{16,}$/i.test(v) || /[\\/]/.test(v) || /\.(json|csv|joblib|pt|jsonl|txt|md)$/i.test(v);
  }
  function debounce(fn, wait) {
    let timer = null;
    return (...args) => {
      if (timer !== null) window.clearTimeout(timer);
      timer = window.setTimeout(() => fn(...args), wait);
    };
  }
  function openDialog(dlg) {
    if (!dlg) return;
    if (typeof dlg.showModal === "function") {
      if (!dlg.open) dlg.showModal();
    } else {
      dlg.setAttribute("open", "");
    }
  }
  function closeDialog(dlg) {
    if (!dlg) return;
    if (typeof dlg.close === "function" && dlg.open) dlg.close();
    else dlg.removeAttribute("open");
  }
  function appendKv(dl, label, value, cls) {
    if (value === null || value === void 0 || value === "") return;
    dl.appendChild(h("dt", { text: label }));
    dl.appendChild(h("dd", { class: cls || "", text: String(value) }));
  }
  function kvFromObject(obj, depth) {
    const dl = h("dl", { class: "kv kv--compact" });
    if (!isObj(obj)) return dl;
    const level = depth || 0;
    for (const key of Object.keys(obj)) {
      const value = obj[key];
      if (value === null || value === void 0) continue;
      const dt = h("dt", { text: fieldLabel(key) });
      let dd;
      if (typeof value === "boolean") {
        dd = h("dd", null, h("span", { class: "chip " + (value ? "chip--ok" : "chip--warn"), text: value ? "\u662F" : "\u5426" }));
      } else if (typeof value === "number") {
        dd = h("dd", { class: "is-num", text: String(value) });
      } else if (typeof value === "string") {
        dd = h("dd", { class: looksMono(value) ? "is-mono" : "", text: value });
      } else if (Array.isArray(value)) {
        if (!value.length) continue;
        if (value.every((x) => typeof x === "string" || typeof x === "number")) {
          dd = h("dd", { text: value.map(String).join("\u3001") });
        } else if (level < 2) {
          const details = h("details");
          details.appendChild(h("summary", { text: value.length + " \u9879" }));
          const inner = h("div", { class: "tree" });
          value.slice(0, 20).forEach((item) => {
            if (isObj(item)) inner.appendChild(kvFromObject(item, level + 1));
            else inner.appendChild(h("div", { class: "leaf" }, h("span", { class: "leaf__val", text: String(item) })));
          });
          details.appendChild(inner);
          dd = h("dd", null, details);
        } else {
          dd = h("dd", { class: "is-mono", text: JSON.stringify(value) });
        }
      } else if (isObj(value)) {
        if (level < 2) {
          const details = h("details");
          details.appendChild(h("summary", { text: Object.keys(value).length + " \u4E2A\u5B57\u6BB5" }));
          details.appendChild(kvFromObject(value, level + 1));
          dd = h("dd", null, details);
        } else {
          dd = h("dd", { class: "is-mono", text: JSON.stringify(value) });
        }
      } else {
        continue;
      }
      dl.appendChild(dt);
      dl.appendChild(dd);
    }
    return dl;
  }
  function parseCSV(text) {
    const src = text.charCodeAt(0) === 65279 ? text.slice(1) : text;
    const rows = [];
    let row = [];
    let field = "";
    let inQuotes = false;
    let i = 0;
    while (i < src.length) {
      const c = src[i];
      if (inQuotes) {
        if (c === '"') {
          if (src[i + 1] === '"') {
            field += '"';
            i += 2;
            continue;
          }
          inQuotes = false;
          i += 1;
          continue;
        }
        field += c;
        i += 1;
        continue;
      }
      if (c === '"') {
        inQuotes = true;
        i += 1;
        continue;
      }
      if (c === ",") {
        row.push(field);
        field = "";
        i += 1;
        continue;
      }
      if (c === "\r") {
        if (src[i + 1] === "\n") i += 1;
        row.push(field);
        rows.push(row);
        row = [];
        field = "";
        i += 1;
        continue;
      }
      if (c === "\n") {
        row.push(field);
        rows.push(row);
        row = [];
        field = "";
        i += 1;
        continue;
      }
      field += c;
      i += 1;
    }
    if (field !== "" || row.length) {
      row.push(field);
      rows.push(row);
    }
    return rows;
  }
  async function sha256Hex(buffer) {
    if (!(window.crypto && window.crypto.subtle)) return null;
    try {
      const digest = await window.crypto.subtle.digest("SHA-256", buffer);
      return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
    } catch {
      return null;
    }
  }

  // src/state.ts
  var state = {
    endpoints: {
      overview: { status: "idle", message: "" },
      predictions: { status: "idle", message: "" },
      analysis: { status: "idle", message: "" },
      provenance: { status: "idle", message: "" }
    },
    overview: null,
    overviewError: null,
    analysis: null,
    analysisError: null,
    provenance: null,
    provenanceError: null,
    predictions: {
      rows: [],
      total: null,
      error: null,
      loaded: false,
      view: [],
      page: 1,
      size: 20,
      filters: { q: "", label: "all", pred: "all", correct: "all", slice: "all", sort: "conf_desc" }
    },
    busy: false,
    pendingRender: false,
    loadedAt: null,
    detail: { pos: -1 },
    run: {
      file: null,
      mode: "sample",
      active: false,
      phase: "idle",
      runId: null,
      detail: null,
      message: "",
      errorLog: "",
      startedAt: 0,
      elapsedTimer: null,
      pollTimer: null,
      pollErrors: 0,
      pollStartedAt: 0,
      result: null,
      csvStats: null,
      csvError: "",
      metaJson: null
    }
  };
  var busyHooks = {};
  function setBusyHooks(hooks) {
    busyHooks = hooks;
  }
  function setBusy(flag) {
    state.busy = !!flag;
    if (busyHooks.onChange) busyHooks.onChange();
    if (!state.busy && state.pendingRender) {
      state.pendingRender = false;
      if (busyHooks.onFlush) busyHooks.onFlush();
    }
  }
  function setEndpointStatus(key, status, message) {
    state.endpoints[key] = { status, message: message || "" };
    const li = $('#status-list [data-endpoint="' + key + '"]');
    if (!li) return;
    li.setAttribute("data-status", status);
    const label = $(".statuslist__state", li);
    if (label) {
      label.textContent = status === "ok" ? "\u5DF2\u52A0\u8F7D" : status === "error" ? "\u52A0\u8F7D\u5931\u8D25" : status === "loading" ? "\u52A0\u8F7D\u4E2D" : "\u672A\u52A0\u8F7D";
    }
    if (message) li.title = message;
  }
  function busyGuard(container) {
    if (!state.busy) return false;
    state.pendingRender = true;
    if (container) {
      renderState(container, {
        kind: "info",
        compact: true,
        title: "\u8FD0\u884C\u8FDB\u884C\u4E2D",
        message: "\u672C\u6B21\u8FD0\u884C\u7ED3\u675F\u540E\u81EA\u52A8\u6E32\u67D3\u3002"
      });
    }
    return true;
  }
  function renderState(container, opts) {
    if (!container) return;
    while (container.firstChild) container.removeChild(container.firstChild);
    const kind = opts.kind || "info";
    const box = h("div", {
      class: "state state--" + kind + (opts.compact ? " state--compact" : ""),
      role: kind === "error" ? "alert" : "status"
    });
    if (kind === "loading" && !opts.title && !opts.message) {
      box.appendChild(h("span", { class: "skeleton skeleton--wide" }));
      box.appendChild(h("span", { class: "skeleton" }));
      box.appendChild(h("span", { class: "skeleton skeleton--short" }));
    } else {
      if (opts.title) box.appendChild(h("p", { class: "state__title", text: opts.title }));
      if (opts.message) box.appendChild(h("p", { text: opts.message }));
      if (opts.detail) box.appendChild(h("p", { class: "state__detail", text: opts.detail }));
      if (opts.retry) {
        const retry = opts.retry;
        box.appendChild(h(
          "div",
          { class: "state__actions" },
          h("button", { class: "btn btn--ghost btn--sm", type: "button", text: "\u91CD\u8BD5", onClick: () => void retry() })
        ));
      }
    }
    container.appendChild(box);
  }

  // src/api.ts
  var AppError = class extends Error {
  };
  function asError(err) {
    if (err instanceof AppError) return err;
    const message = err instanceof Error ? err.message : String(err);
    const out = new AppError(message);
    return out;
  }
  function errorMessage(data) {
    if (!data) return null;
    if (typeof data === "string") return data;
    const obj = data;
    const detail = pickErrorField(obj);
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      const parts = detail.map((item) => {
        if (item !== null && typeof item === "object") {
          const rec = item;
          const msg = pickMsgField(rec);
          return msg || JSON.stringify(item);
        }
        return String(item);
      });
      return parts.join("\uFF1B");
    }
    if (detail !== null && typeof detail === "object") {
      const rec = detail;
      return pickMsgField(rec) || JSON.stringify(detail);
    }
    return null;
  }
  function pickErrorField(obj) {
    for (const key of ["detail", "error", "message", "error_message", "msg"]) {
      const value = obj[key];
      if (value !== void 0 && value !== null) return value;
    }
    return null;
  }
  function pickMsgField(obj) {
    for (const key of ["msg", "message", "detail"]) {
      const value = obj[key];
      if (typeof value === "string" && value) return value;
    }
    return null;
  }
  async function request(url, options) {
    const opts = options || {};
    const controller = new AbortController();
    const timeout = opts.timeout || REQUEST_TIMEOUT_MS;
    const timer = window.setTimeout(() => controller.abort(), timeout);
    let res;
    try {
      res = await fetch(url, {
        method: opts.method || "GET",
        headers: Object.assign({ Accept: "application/json" }, opts.body !== void 0 ? { "Content-Type": "application/json" } : null),
        body: opts.body !== void 0 ? JSON.stringify(opts.body) : void 0,
        signal: controller.signal,
        cache: "no-store"
      });
    } catch (err) {
      window.clearTimeout(timer);
      if (err instanceof Error && err.name === "AbortError") {
        throw new AppError("\u8BF7\u6C42\u8D85\u65F6\uFF08" + Math.round(timeout / 1e3) + " \u79D2\u5185\u672A\u54CD\u5E94\uFF09");
      }
      const detail = err instanceof Error && err.message ? err.message : "\u7F51\u7EDC\u9519\u8BEF";
      throw new AppError("\u65E0\u6CD5\u8FDE\u63A5\u672C\u673A\u670D\u52A1\uFF1A" + detail);
    }
    let text = "";
    try {
      text = await res.text();
    } finally {
      window.clearTimeout(timer);
    }
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = null;
      }
    }
    if (!res.ok) {
      const msg = errorMessage(data) || (res.statusText ? res.statusText + "\uFF08HTTP " + res.status + "\uFF09" : "HTTP " + res.status);
      const err = new AppError(msg);
      err.status = res.status;
      err.payload = data;
      throw err;
    }
    if (text && data === null) {
      const err = new AppError("\u63A5\u53E3\u8FD4\u56DE\u7684\u5185\u5BB9\u4E0D\u662F\u5408\u6CD5 JSON");
      err.raw = text.slice(0, 300);
      throw err;
    }
    return data;
  }

  // src/overview.ts
  var KNOWN_TOP = [
    "metrics",
    "meta",
    "metadata",
    "items",
    "rows",
    "predictions",
    "confusion_matrix",
    "confusion",
    "reliability",
    "risk_coverage",
    "slices",
    "model",
    "config",
    "decisions",
    "notes",
    "ood"
  ];
  function unwrap(v) {
    let cur = v;
    for (let i = 0; i < 4 && isObj(cur); i++) {
      const obj = cur;
      if (KNOWN_TOP.some((k) => k in obj)) return cur;
      const next = ["data", "payload", "result", "body", "response"].map((k) => obj[k]).find((x) => isObj(x));
      if (!next) return cur;
      cur = next;
    }
    return cur;
  }
  function parseLatency(metrics, meta) {
    const raw = pick(metrics, "latency", "latency_summary", "timing");
    const src = isObj(raw) ? raw : {};
    const out = {
      mean: num(pick(src, "mean_ms", "avg_ms", "average_ms", "mean", "avg")),
      median: num(pick(src, "median_ms", "p50_ms", "median")),
      p95: num(pick(src, "p95_ms", "p95", "percentile_95")),
      min: num(pick(src, "min_ms", "min")),
      max: num(pick(src, "max_ms", "max")),
      count: num(pick(src, "count", "n"))
    };
    if (out.mean === null && typeof raw === "number") out.mean = raw;
    if (out.mean === null) out.mean = num(pick(metrics, "avg_inference_ms", "mean_latency_ms", "latency_ms_mean"));
    if (out.mean === null) out.mean = num(pick(meta, "avg_inference_ms", "mean_latency_ms"));
    if (out.median === null) out.median = num(pick(meta, "median_inference_ms", "median_ms"));
    if (out.p95 === null) out.p95 = num(pick(meta, "p95_inference_ms", "p95_ms"));
    return out;
  }
  function parseOverview(raw) {
    const root = unwrap(raw);
    if (!isObj(root)) return null;
    const metrics = firstObj(root, ["metrics", "final_metrics", "test_metrics", "holdout_metrics", "result", "results", "overall"]) || root;
    const meta = firstObj(root, ["meta", "metadata", "dataset", "data_meta", "run"]) || {};
    return {
      raw: root,
      accuracy: num(pick(metrics, "accuracy", "acc", "test_accuracy")),
      macroF1: num(pick(metrics, "macro_f1", "macroF1", "f1_macro", "macro_f1_score")),
      negRecall: num(pick(metrics, "negative_recall", "recall_negative", "neg_recall", "recall_0")),
      posRecall: num(pick(metrics, "positive_recall", "recall_positive", "pos_recall", "recall_1")),
      ece: num(pick(metrics, "ece", "ece_15", "ece_15bins", "expected_calibration_error")),
      eceBins: num(pick(metrics, "ece_n_bins", "n_bins", "ece_bins")),
      n: num(pick(metrics, "n_samples", "num_samples", "n", "count", "samples", "total")),
      negSupport: num(pick(metrics, "negative_support", "support_negative", "n_negative")),
      posSupport: num(pick(metrics, "positive_support", "support_positive", "n_positive")),
      threshold: num(pick(metrics, "threshold", "decision_threshold")),
      latency: parseLatency(metrics, meta),
      meta,
      split: str(pick(meta, "split", "dataset", "split_name", "dataset_name", "evaluation_split")),
      notes: toStrings(pick(root, "notes", "data_notes", "description", "disclaimer") || pick(meta, "notes", "description"))
    };
  }
  var METRIC_CARDS = [
    {
      label: "Macro-F1",
      primary: true,
      fmt: fmt4,
      getValue: (o) => o.macroF1,
      sub: (o) => o.macroF1 === null ? "\u540E\u7AEF\u672A\u63D0\u4F9B" : fmtPct(o.macroF1) + " \xB7 \u9996\u8981\u4F18\u5316\u76EE\u6807"
    },
    {
      label: "Accuracy",
      primary: true,
      fmt: fmt4,
      getValue: (o) => o.accuracy,
      sub: (o) => o.accuracy === null ? "\u540E\u7AEF\u672A\u63D0\u4F9B" : fmtPct(o.accuracy)
    },
    {
      label: "ECE",
      primary: true,
      fmt: fmt4,
      getValue: (o) => o.ece,
      sub: (o) => o.eceBins === null ? "\u8D8A\u4F4E\u8D8A\u597D" : o.eceBins + " \u4E2A\u7B49\u5BBD\u7BB1 \xB7 \u8D8A\u4F4E\u8D8A\u597D"
    },
    {
      label: "\u8D1F\u7C7B\u53EC\u56DE",
      wide: true,
      fmt: fmt4,
      getValue: (o) => o.negRecall,
      sub: (o) => o.negSupport === null ? o.negRecall === null ? "\u540E\u7AEF\u672A\u63D0\u4F9B" : fmtPct(o.negRecall) : "\u8D1F\u7C7B\u6837\u672C " + fmtInt(o.negSupport)
    },
    {
      label: "\u6B63\u7C7B\u53EC\u56DE",
      wide: true,
      fmt: fmt4,
      getValue: (o) => o.posRecall,
      sub: (o) => o.posSupport === null ? o.posRecall === null ? "\u540E\u7AEF\u672A\u63D0\u4F9B" : fmtPct(o.posRecall) : "\u6B63\u7C7B\u6837\u672C " + fmtInt(o.posSupport)
    },
    {
      label: "\u5355\u6761\u8017\u65F6",
      wide: true,
      getValue: (o) => o.latency.mean,
      fmt: (v) => fmtMs(v) + " ms",
      sub: (o) => {
        if (o.latency.mean === null) return "\u540E\u7AEF\u672A\u63D0\u4F9B";
        const parts = [];
        if (o.latency.median !== null) parts.push("\u4E2D\u4F4D " + fmtMs(o.latency.median) + " ms");
        if (o.latency.p95 !== null) parts.push("P95 " + fmtMs(o.latency.p95) + " ms");
        return parts.length ? parts.join(" \xB7 ") : "batch=1 \u5B9E\u6D4B";
      }
    },
    {
      label: "\u6837\u672C\u6570",
      wide: true,
      fmt: fmtInt,
      getValue: (o) => o.n,
      sub: (o) => {
        if (o.n === null) return "\u540E\u7AEF\u672A\u63D0\u4F9B";
        if (o.negSupport !== null && o.posSupport !== null) return "\u8D1F " + fmtInt(o.negSupport) + " / \u6B63 " + fmtInt(o.posSupport);
        return splitLabel(o.split) || "\u4E3B\u7ED3\u679C\u6837\u672C";
      }
    }
  ];
  function renderOverview() {
    const stateBox = $("#overview-state");
    const grid = $("#metrics-grid");
    const card = $("#dataset-card");
    const lede = $("#lede");
    if (busyGuard(stateBox)) {
      grid.hidden = true;
      card.hidden = true;
      return;
    }
    if (state.overviewError) {
      grid.hidden = true;
      card.hidden = true;
      lede.textContent = "\u6982\u89C8\u6570\u636E\u52A0\u8F7D\u5931\u8D25\uFF0C\u6307\u6807\u4E0E\u6570\u636E\u8BF4\u660E\u4E0D\u53EF\u7528\u3002";
      renderState(stateBox, {
        kind: "error",
        title: "\u6838\u5FC3\u6307\u6807\u52A0\u8F7D\u5931\u8D25",
        message: state.overviewError.message,
        detail: state.overviewError.status ? "HTTP " + state.overviewError.status : "",
        retry: loadOverview
      });
      return;
    }
    if (!state.overview) {
      grid.hidden = true;
      card.hidden = true;
      renderState(stateBox, { kind: "loading" });
      lede.textContent = "\u6B63\u5728\u8BFB\u53D6\u6570\u636E\u8BF4\u660E\u2026";
      return;
    }
    const o = state.overview;
    clear(stateBox);
    grid.hidden = false;
    clear(grid);
    METRIC_CARDS.forEach((spec) => {
      const value = spec.getValue(o);
      const el = h("article", {
        class: "metric" + (spec.primary ? " metric--primary" : "") + (spec.wide ? " metric--wide" : "") + (value !== null && value !== void 0 ? "" : " metric--missing")
      });
      el.appendChild(h("p", { class: "metric__label", text: spec.label }));
      el.appendChild(h("p", { class: "metric__value", text: value !== null && value !== void 0 ? spec.fmt(value) : "\u2014" }));
      el.appendChild(h("p", { class: "metric__sub", text: spec.sub(o) }));
      grid.appendChild(el);
    });
    renderDatasetNote(o);
    card.hidden = false;
    const ledeParts = [];
    const splitText = splitLabel(o.split);
    if (splitText) ledeParts.push("\u4E3B\u7ED3\u679C\uFF1A" + splitText);
    if (o.n !== null) ledeParts.push(fmtInt(o.n) + " \u6761");
    if (o.threshold !== null) ledeParts.push("\u5224\u5B9A\u9608\u503C " + o.threshold + "\uFF08\u53EA\u8BFB\uFF09");
    const precision = str(pick(o.meta, "precision", "dtype"));
    if (precision) ledeParts.push(precision.toUpperCase());
    const device = str(pick(o.meta, "device"));
    if (device) ledeParts.push("\u8BBE\u5907 " + device);
    lede.textContent = ledeParts.length ? ledeParts.join(" \xB7 ") : "\u540E\u7AEF\u672A\u63D0\u4F9B\u6570\u636E\u8BF4\u660E\uFF0C\u8BE6\u89C1\u4E0B\u65B9\u300C\u6570\u636E\u8BF4\u660E\u300D\u3002";
  }
  function renderDatasetNote(o) {
    const box = $("#dataset-note");
    clear(box);
    const meta = isObj(o.meta) ? o.meta : {};
    const consumed = /* @__PURE__ */ new Set([
      "notes",
      "description",
      "latency_scope",
      "empty_review_fallback",
      "split",
      "dataset",
      "split_name",
      "dataset_name",
      "evaluation_split",
      "device",
      "batch_size",
      "batch",
      "precision",
      "dtype",
      "max_len",
      "max_length",
      "calibration",
      "inference_option_order",
      "empty_review_fallback_count",
      "revision",
      "predictions_csv",
      "predictions_path",
      "source",
      "source_csv",
      "split_csv",
      "source_sha256",
      "sha256",
      "decision_threshold",
      "threshold"
    ]);
    const dl = h("dl", { class: "kv" });
    appendKv(dl, "\u6570\u636E\u5212\u5206", splitLabel(o.split));
    appendKv(dl, "\u6837\u672C\u6570", o.n === null ? null : fmtInt(o.n), "is-num");
    appendKv(dl, "\u5224\u5B9A\u9608\u503C", o.threshold === null ? null : o.threshold + "\uFF08\u53EA\u8BFB\uFF09", "is-num");
    appendKv(dl, "ECE \u5206\u7BB1\u6570", o.eceBins === null ? null : o.eceBins, "is-num");
    appendKv(dl, "\u8BBE\u5907", str(pick(meta, "device")));
    const batch = num(pick(meta, "batch_size", "batch"));
    appendKv(dl, "\u6279\u5927\u5C0F", batch === null ? null : batch, "is-num");
    appendKv(dl, "\u7CBE\u5EA6", str(pick(meta, "precision", "dtype")));
    const maxLen = num(pick(meta, "max_len", "max_length"));
    appendKv(dl, "\u6700\u5927\u8F93\u5165\u957F\u5EA6", maxLen === null ? null : maxLen + " tokens", "is-num");
    appendKv(dl, "\u6821\u51C6", str(pick(meta, "calibration")));
    appendKv(dl, "\u9009\u9879\u987A\u5E8F", str(pick(meta, "inference_option_order")));
    const fallback = num(pick(meta, "empty_review_fallback_count"));
    appendKv(dl, "\u7A7A\u8BC4\u8BBA\u56DE\u9000\u6761\u6570", fallback === null ? null : fmtInt(fallback), "is-num");
    appendKv(dl, "\u6A21\u578B revision", str(pick(meta, "revision")), "is-mono");
    appendKv(dl, "\u9884\u6D4B\u4EA7\u7269", str(pick(meta, "predictions_csv", "predictions_path")), "is-mono");
    appendKv(dl, "\u6570\u636E\u6765\u6E90", str(pick(meta, "source", "source_csv", "split_csv")), "is-mono");
    appendKv(dl, "\u6E90\u6587\u4EF6 SHA-256", str(pick(meta, "source_sha256", "sha256")), "is-mono");
    const extraDl = h("dl", { class: "kv kv--compact" });
    for (const key of Object.keys(meta)) {
      if (consumed.has(key)) continue;
      const value = meta[key];
      if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
        appendKv(extraDl, fieldLabel(key), typeof value === "boolean" ? value ? "\u662F" : "\u5426" : value, looksMono(value) ? "is-mono" : typeof value === "number" ? "is-num" : "");
        consumed.add(key);
      }
    }
    if (dl.childNodes.length) box.appendChild(dl);
    else box.appendChild(h("p", { class: "muted", text: "\u540E\u7AEF\u672A\u63D0\u4F9B\u53EF\u5C55\u793A\u7684\u6570\u636E\u8BF4\u660E\u5B57\u6BB5\u3002" }));
    const longTexts = [
      ["\u8BA1\u65F6\u53E3\u5F84", str(pick(meta, "latency_scope"))],
      ["\u7A7A\u8BC4\u8BBA\u56DE\u9000", str(pick(meta, "empty_review_fallback"))]
    ].filter((pair) => !!pair[1]);
    longTexts.forEach((pair) => {
      box.appendChild(h("p", { class: "group-label", text: pair[0], style: "margin-top:1rem" }));
      box.appendChild(h("p", { class: "longtext", text: pair[1] }));
    });
    if (extraDl.childNodes.length) {
      const details = h("details", { class: "datatable", style: "margin-top:1rem" });
      details.appendChild(h("summary", { text: "\u66F4\u591A\u5143\u6570\u636E\u5B57\u6BB5\uFF08" + extraDl.childNodes.length / 2 + " \u9879\uFF09" }));
      details.appendChild(extraDl);
      box.appendChild(details);
    }
    if (o.notes.length) {
      const ul = h("ul", { class: "dataset__notes" });
      o.notes.forEach((note) => ul.appendChild(h("li", { text: note })));
      box.appendChild(ul);
    }
  }
  async function loadOverview() {
    setEndpointStatus("overview", "loading");
    state.overviewError = null;
    try {
      state.overview = parseOverview(await request(API.overview));
      if (!state.overview) throw new Error("\u6982\u89C8\u63A5\u53E3\u8FD4\u56DE\u7684\u5185\u5BB9\u65E0\u6CD5\u89E3\u6790\u4E3A\u6307\u6807\u5BF9\u8C61\u3002");
      setEndpointStatus("overview", "ok");
    } catch (err) {
      state.overview = null;
      const e = asError(err);
      state.overviewError = e;
      setEndpointStatus("overview", "error", e.message);
    }
    renderOverview();
  }

  // src/predictions.ts
  var ROW_ALIASES = {
    id: ["id", "sample_id", "row_id", "index"],
    review: ["review", "text", "comment", "content"],
    label: ["label", "true_label", "y_true", "gold", "gold_label", "target"],
    prediction: ["prediction", "pred_label", "pred", "y_pred", "predicted_label"],
    probPos: ["prob_positive", "p_positive", "prob_pos", "positive_prob", "probability"],
    probNeg: ["prob_negative", "p_negative", "prob_neg", "negative_prob"],
    confidence: ["confidence", "conf", "score"],
    correct: ["correct", "is_correct", "matched"],
    latency: ["latency_ms", "latency", "inference_ms", "ms"],
    reviewLength: ["review_length", "length", "char_length", "n_chars"],
    slice: ["slice", "language_slice"],
    negation: ["negation", "has_negation"],
    contrast: ["contrast", "has_contrast"],
    errorType: ["error_type", "error_kind"],
    reasonTag: ["reason_tag", "reason"],
    reviewStatus: ["review_status", "status"],
    errorMessage: ["error_message", "error_msg", "message", "note"]
  };
  function normalizeRow(raw, index) {
    const r = isObj(raw) ? raw : {};
    const id = str(pick(r, ...ROW_ALIASES.id));
    const review = str(pick(r, ...ROW_ALIASES.review)) || "";
    const label = normalizeLabel(pick(r, ...ROW_ALIASES.label));
    const pred = normalizeLabel(pick(r, ...ROW_ALIASES.prediction));
    let conf = num(pick(r, ...ROW_ALIASES.confidence));
    let probPos = num(pick(r, ...ROW_ALIASES.probPos));
    const probNegRaw = num(pick(r, ...ROW_ALIASES.probNeg));
    if (probPos === null && probNegRaw !== null) probPos = 1 - probNegRaw;
    if (probPos === null && conf !== null && pred.code !== null) probPos = pred.code === 1 ? conf : 1 - conf;
    if (conf === null && probPos !== null) conf = Math.max(probPos, 1 - probPos);
    let correct = toBool(pick(r, ...ROW_ALIASES.correct));
    if (correct === null && label.code !== null && pred.code !== null) correct = label.code === pred.code;
    let latency = num(pick(r, ...ROW_ALIASES.latency));
    if (latency === null && isObj(r.latency)) latency = num(pick(r.latency, "mean_ms", "median_ms"));
    let reviewLength = num(pick(r, ...ROW_ALIASES.reviewLength));
    if (reviewLength === null && review) reviewLength = review.length;
    const consumed = /* @__PURE__ */ new Set();
    for (const key of Object.keys(ROW_ALIASES)) {
      for (const alias of ROW_ALIASES[key]) consumed.add(alias);
    }
    return {
      index,
      id: id === null ? "#" + (index + 1) : id,
      review,
      label,
      pred,
      conf,
      probPos,
      probNeg: probNegRaw !== null ? probNegRaw : probPos === null ? null : 1 - probPos,
      correct,
      latency,
      reviewLength,
      slice: str(pick(r, ...ROW_ALIASES.slice)),
      negation: toBool(pick(r, ...ROW_ALIASES.negation)),
      contrast: toBool(pick(r, ...ROW_ALIASES.contrast)),
      errorType: str(pick(r, ...ROW_ALIASES.errorType)),
      reasonTag: str(pick(r, ...ROW_ALIASES.reasonTag)),
      reviewStatus: str(pick(r, ...ROW_ALIASES.reviewStatus)),
      errorMessage: str(pick(r, ...ROW_ALIASES.errorMessage)),
      raw: r,
      consumed
    };
  }
  function extractPredictionPage(data, offset) {
    if (Array.isArray(data)) {
      return { rows: data, total: null, hasMore: false, nextOffset: offset + data.length };
    }
    if (!isObj(data)) return { rows: [], total: null, hasMore: false, nextOffset: offset };
    const container = isObj(data.data) && !Array.isArray(data.data) ? data.data : data;
    const rows = firstArray(container, ["items", "rows", "predictions", "data", "records", "results"]) || [];
    let total = num(pick(container, "total", "total_count", "n_total"));
    if (total === null) {
      const count = num(pick(container, "count"));
      if (count !== null && rows.length < count) total = count;
    }
    const explicitMore = toBool(pick(container, "has_more", "hasMore", "more"));
    const collected = offset + rows.length;
    const hasMore = rows.length > 0 && (total !== null && collected < total || explicitMore === true);
    return { rows, total, hasMore, nextOffset: collected };
  }
  async function fetchAllPredictions() {
    const collected = [];
    let total = null;
    let offset = 0;
    for (let page = 0; page < MAX_PAGES; page++) {
      const url = API.predictions + "?limit=" + PAGE_HINT + "&offset=" + offset;
      const data = await request(url);
      const chunk = extractPredictionPage(data, offset);
      for (let i = 0; i < chunk.rows.length; i++) collected.push(chunk.rows[i]);
      if (chunk.total !== null) total = chunk.total;
      if (!chunk.hasMore) break;
      offset = chunk.nextOffset;
    }
    return { rows: collected, total };
  }
  async function loadPredictions() {
    setEndpointStatus("predictions", "loading");
    state.predictions.error = null;
    renderPredictions();
    try {
      const res = await fetchAllPredictions();
      state.predictions.rows = res.rows.map(normalizeRow);
      state.predictions.total = res.total;
      state.predictions.loaded = true;
      setEndpointStatus("predictions", "ok");
    } catch (err) {
      const e = asError(err);
      state.predictions.rows = [];
      state.predictions.total = null;
      state.predictions.error = e;
      state.predictions.loaded = true;
      setEndpointStatus("predictions", "error", e.message);
    }
    populateSliceFilter();
    state.predictions.page = 1;
    renderPredictions();
  }
  function populateSliceFilter() {
    const field = $("#field-slice");
    const select = $("#f-slice");
    const values = /* @__PURE__ */ new Set();
    state.predictions.rows.forEach((row) => {
      if (row.slice) values.add(row.slice);
    });
    if (!values.size) {
      field.hidden = true;
      select.innerHTML = "";
      select.appendChild(h("option", { value: "all", text: "\u5168\u90E8" }));
      state.predictions.filters.slice = "all";
      return;
    }
    const current = state.predictions.filters.slice;
    select.innerHTML = "";
    select.appendChild(h("option", { value: "all", text: "\u5168\u90E8" }));
    Array.from(values).sort().forEach((value) => {
      select.appendChild(h("option", { value, text: SLICE_NAMES[value] || value }));
    });
    select.value = values.has(current) ? current : "all";
    state.predictions.filters.slice = select.value;
    field.hidden = false;
  }
  function compareNum(a, b, desc) {
    if (a === null && b === null) return 0;
    if (a === null) return 1;
    if (b === null) return -1;
    return desc ? b - a : a - b;
  }
  function applyFilters() {
    const f = state.predictions.filters;
    const q = f.q.trim().toLowerCase();
    const linkTest = activeLink && activeLink.test ? activeLink.test : null;
    let rows = state.predictions.rows;
    if (q) {
      rows = rows.filter((r) => r.id.toLowerCase().indexOf(q) >= 0 || r.review.toLowerCase().indexOf(q) >= 0);
    }
    if (f.label !== "all") rows = rows.filter((r) => String(r.label.code) === f.label);
    if (f.pred !== "all") rows = rows.filter((r) => String(r.pred.code) === f.pred);
    if (f.correct === "correct") rows = rows.filter((r) => r.correct === true);
    else if (f.correct === "wrong") rows = rows.filter((r) => r.correct === false);
    else if (f.correct === "unknown") rows = rows.filter((r) => r.correct === null);
    if (f.slice !== "all") rows = rows.filter((r) => r.slice === f.slice);
    if (linkTest) rows = rows.filter((r) => linkTest(r));
    const sorted = rows.slice();
    sorted.sort((a, b) => {
      let c = 0;
      switch (f.sort) {
        case "conf_desc":
          c = compareNum(a.conf, b.conf, true);
          break;
        case "conf_asc":
          c = compareNum(a.conf, b.conf, false);
          break;
        case "latency_desc":
          c = compareNum(a.latency, b.latency, true);
          break;
        case "latency_asc":
          c = compareNum(a.latency, b.latency, false);
          break;
        case "error_first": {
          const aw = a.correct === false ? 0 : a.correct === true ? 2 : 1;
          const bw = b.correct === false ? 0 : b.correct === true ? 2 : 1;
          c = aw - bw;
          if (c === 0) c = compareNum(a.conf, b.conf, true);
          break;
        }
        default:
          c = a.index - b.index;
      }
      if (c !== 0) return c;
      return a.index - b.index;
    });
    return sorted;
  }
  function buildSnippet(text, query) {
    const t = text || "";
    if (!query) {
      return { head: t.slice(0, 120), mark: "", tail: t.length > 120 ? "\u2026" : "" };
    }
    const idx = t.toLowerCase().indexOf(query);
    if (idx < 0) return { head: t.slice(0, 120), mark: "", tail: t.length > 120 ? "\u2026" : "" };
    const start = Math.max(0, idx - 36);
    const end = Math.min(t.length, idx + query.length + 64);
    return {
      head: (start > 0 ? "\u2026" : "") + t.slice(start, idx),
      mark: t.slice(idx, idx + query.length),
      tail: t.slice(idx + query.length, end) + (end < t.length ? "\u2026" : "")
    };
  }
  var activeLink = null;
  var linkListener = null;
  function setLinkListener(fn) {
    linkListener = fn;
  }
  function getActiveLinkKey() {
    return activeLink ? activeLink.key : null;
  }
  function notifyLink() {
    if (linkListener) linkListener();
  }
  function setControlValue(sel, value) {
    const el = $(sel);
    if (!el) return;
    if (el instanceof HTMLSelectElement && !Array.prototype.some.call(el.options, (o) => o.value === value)) return;
    el.value = value;
  }
  function syncControls() {
    const f = state.predictions.filters;
    setControlValue("#f-q", f.q);
    setControlValue("#f-label", f.label);
    setControlValue("#f-pred", f.pred);
    setControlValue("#f-correct", f.correct);
    setControlValue("#f-slice", f.slice);
    setControlValue("#f-sort", f.sort);
  }
  function renderLinkBar() {
    const bar = $("#pred-linkbar");
    if (!bar) return;
    clear(bar);
    if (!activeLink) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    bar.appendChild(h("span", { class: "linkbar__tag", text: "\u56FE\u8868\u7B5B\u9009" }));
    bar.appendChild(h("span", { class: "linkbar__text", text: activeLink.source + " \xB7 " + activeLink.label }));
    bar.appendChild(h("button", {
      class: "btn btn--ghost btn--sm",
      type: "button",
      id: "pred-link-clear",
      text: "\u6E05\u9664\u56FE\u8868\u7B5B\u9009",
      onClick: () => {
        clearChartLink();
      }
    }));
  }
  function scrollToTable() {
    const section = document.getElementById("predictions");
    if (section) {
      const reduce = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
      section.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
    }
    const bar = $("#pred-linkbar");
    if (bar && !bar.hidden) {
      try {
        bar.focus({ preventScroll: true });
      } catch {
      }
    }
  }
  function applyChartLink(link) {
    if (activeLink && activeLink.key === link.key) {
      clearChartLink();
      return;
    }
    const f = state.predictions.filters;
    f.q = "";
    f.label = "all";
    f.pred = "all";
    f.correct = "all";
    f.slice = "all";
    f.sort = "conf_desc";
    if (link.filters) {
      const extra = link.filters;
      if (extra.q !== void 0) f.q = extra.q;
      if (extra.label !== void 0) f.label = extra.label;
      if (extra.pred !== void 0) f.pred = extra.pred;
      if (extra.correct !== void 0) f.correct = extra.correct;
      if (extra.slice !== void 0) f.slice = extra.slice;
      if (extra.sort !== void 0) f.sort = extra.sort;
    }
    activeLink = link;
    syncControls();
    state.predictions.page = 1;
    renderPredictions();
    notifyLink();
    scrollToTable();
  }
  function clearChartLink() {
    resetFilters();
  }
  function labelChip(label) {
    if (label.code === 0) return h("span", { class: "chip chip--neg", text: "\u8D1F\u5411" });
    if (label.code === 1) return h("span", { class: "chip chip--pos", text: "\u6B63\u5411" });
    if (label.text && label.text !== "\u2014") return h("span", { class: "chip chip--muted", text: label.text });
    return h("span", { class: "muted", text: "\u2014" });
  }
  function resultChip(row) {
    if (row.correct === true) return h("span", { class: "chip chip--ok", text: "\u6B63\u786E" });
    if (row.correct === false) return h("span", { class: "chip chip--err", text: "\u9519\u8BEF" });
    return h("span", { class: "muted", text: "\u2014" });
  }
  function renderPredictions() {
    const stateBox = $("#pred-state");
    const wrap = $("#pred-tablewrap");
    const pager = $("#pred-pager");
    const p = state.predictions;
    if (busyGuard(stateBox)) {
      wrap.hidden = true;
      pager.hidden = true;
      const bar = $("#pred-linkbar");
      if (bar) bar.hidden = true;
      return;
    }
    renderLinkBar();
    if (p.error) {
      wrap.hidden = true;
      pager.hidden = true;
      renderState(stateBox, {
        kind: "error",
        title: "\u9884\u6D4B\u660E\u7EC6\u52A0\u8F7D\u5931\u8D25",
        message: p.error.message,
        detail: p.error.status ? "HTTP " + p.error.status : "",
        retry: loadPredictions
      });
      return;
    }
    if (!p.loaded) {
      wrap.hidden = true;
      pager.hidden = true;
      renderState(stateBox, { kind: "loading" });
      return;
    }
    if (!p.rows.length) {
      wrap.hidden = true;
      pager.hidden = true;
      renderState(stateBox, {
        kind: "empty",
        title: "\u6CA1\u6709\u9884\u6D4B\u660E\u7EC6",
        message: "\u540E\u7AEF\u8FD4\u56DE\u4E86\u7A7A\u5217\u8868\u3002\u8BF7\u786E\u8BA4\u8BC4\u6D4B\u4EA7\u7269\u5DF2\u751F\u6210\u5E76\u7531 /api/predictions \u66B4\u9732\u3002",
        retry: loadPredictions
      });
      return;
    }
    clear(stateBox);
    const view = applyFilters();
    p.view = view;
    const totalPages = Math.max(1, Math.ceil(view.length / p.size));
    if (p.page > totalPages) p.page = totalPages;
    if (p.page < 1) p.page = 1;
    const start = (p.page - 1) * p.size;
    const pageRows = view.slice(start, start + p.size);
    const tbody = $("#pred-tbody");
    clear(tbody);
    if (!pageRows.length) {
      wrap.hidden = true;
      pager.hidden = true;
      renderState(stateBox, {
        kind: "empty",
        title: "\u6CA1\u6709\u7B26\u5408\u7B5B\u9009\u6761\u4EF6\u7684\u8BB0\u5F55",
        message: "\u5F53\u524D\u7B5B\u9009\u7EC4\u5408\u4E0B\u6CA1\u6709\u5339\u914D\u7684\u884C\u3002",
        retry: resetFilters
      });
      return;
    }
    const query = p.filters.q.trim().toLowerCase();
    pageRows.forEach((row) => {
      const snippet = buildSnippet(row.review, query);
      const tr = h("tr", {
        class: "row" + (row.correct === false ? " row--wrong" : ""),
        dataset: { index: String(row.index) }
      });
      const idBtn = h("button", {
        type: "button",
        class: "row-open",
        text: row.id,
        "aria-label": "\u67E5\u770B " + row.id + " \u7684\u5B8C\u6574\u8BC4\u8BBA\u4E0E\u9519\u8BEF\u4FE1\u606F"
      });
      tr.appendChild(h("td", { class: "c-id" }, idBtn));
      const snippetEl = h("span", { class: "snippet" });
      if (snippet.head) snippetEl.appendChild(document.createTextNode(snippet.head));
      if (snippet.mark) snippetEl.appendChild(h("mark", { text: snippet.mark }));
      if (snippet.tail) snippetEl.appendChild(document.createTextNode(snippet.tail));
      if (!row.review) snippetEl.appendChild(h("span", { class: "muted", text: "\uFF08\u7A7A\u8BC4\u8BBA\uFF09" }));
      tr.appendChild(h("td", { class: "c-review" }, snippetEl));
      tr.appendChild(h("td", { class: "c-label" }, labelChip(row.label)));
      tr.appendChild(h("td", { class: "c-pred" }, labelChip(row.pred)));
      const confCell = h("td", { class: "c-conf" });
      if (row.conf === null) {
        confCell.appendChild(h("span", { class: "muted", text: "\u2014" }));
      } else {
        const bar = h("span", { class: "conf" });
        const fill = h("span", { class: "conf__fill" });
        fill.style.setProperty("--v", String(Math.max(0, Math.min(1, row.conf))));
        bar.appendChild(h("span", { class: "conf__track" }, fill));
        bar.appendChild(h("span", { class: "conf__num", text: fmt4(row.conf) }));
        confCell.appendChild(bar);
      }
      tr.appendChild(confCell);
      tr.appendChild(h(
        "td",
        { class: "c-lat" },
        row.latency === null ? h("span", { class: "muted", text: "\u2014" }) : h("span", { class: "lat", text: fmtMs(row.latency) })
      ));
      tr.appendChild(h("td", { class: "c-res" }, resultChip(row)));
      tbody.appendChild(tr);
    });
    wrap.hidden = false;
    pager.hidden = false;
    const totalText = p.total !== null && p.total !== p.rows.length ? "\uFF08\u540E\u7AEF\u58F0\u660E\u603B\u6570 " + fmtInt(p.total) + "\uFF09" : "";
    const countEl = $("#pred-count");
    countEl.textContent = "\u7B5B\u9009\u540E " + fmtInt(view.length) + " \u6761 / \u5171 " + fmtInt(p.rows.length) + " \u6761" + totalText + "\uFF0C\u663E\u793A\u7B2C " + fmtInt(start + 1) + "\u2013" + fmtInt(start + pageRows.length) + " \u6761";
    $("#pred-page").textContent = p.page + " / " + totalPages;
    $("#pred-prev").disabled = p.page <= 1;
    $("#pred-next").disabled = p.page >= totalPages;
  }
  function resetFilters() {
    const f = state.predictions.filters;
    f.q = "";
    f.label = "all";
    f.pred = "all";
    f.correct = "all";
    f.slice = "all";
    f.sort = "conf_desc";
    $("#f-q").value = "";
    $("#f-label").value = "all";
    $("#f-pred").value = "all";
    $("#f-correct").value = "all";
    $("#f-slice").value = "all";
    $("#f-sort").value = "conf_desc";
    state.predictions.page = 1;
    const hadLink = activeLink !== null;
    activeLink = null;
    renderPredictions();
    if (hadLink) notifyLink();
  }
  function openDetail(rowIndex) {
    const view = state.predictions.view;
    let pos = -1;
    for (let i = 0; i < view.length; i++) {
      if (view[i].index === rowIndex) {
        pos = i;
        break;
      }
    }
    if (pos < 0) return;
    state.detail.pos = pos;
    renderDetail(view[pos], pos, view.length);
    openDialog($("#detail-dialog"));
  }
  function stepDetail(delta) {
    const view = state.predictions.view;
    const next = state.detail.pos + delta;
    if (next < 0 || next >= view.length) return;
    state.detail.pos = next;
    renderDetail(view[next], next, view.length);
  }
  function renderDetail(row, pos, total) {
    $("#detail-title").textContent = row.id;
    $("#detail-pos").textContent = pos + 1 + " / " + total;
    $("#detail-prev").disabled = pos <= 0;
    $("#detail-next").disabled = pos >= total - 1;
    const body = $("#detail-body");
    clear(body);
    const chips = h("div", { class: "detail-chips" });
    chips.appendChild(h("span", { class: "chip chip--muted", text: "\u771F\u5B9E " + row.label.text }));
    chips.appendChild(h("span", { class: "chip chip--muted", text: "\u9884\u6D4B " + row.pred.text }));
    chips.appendChild(resultChip(row));
    if (row.slice) chips.appendChild(h("span", { class: "chip chip--muted", text: SLICE_NAMES[row.slice] || row.slice }));
    body.appendChild(chips);
    const reviewBox = h("div");
    reviewBox.appendChild(h("p", { class: "group-label", text: "\u5B8C\u6574\u8BC4\u8BBA" }));
    reviewBox.appendChild(h("p", { class: "detail-review", text: row.review || "\uFF08\u7A7A\u8BC4\u8BBA\uFF09" }));
    body.appendChild(reviewBox);
    if (row.probPos !== null) {
      const probBox = h("div");
      probBox.appendChild(h("p", { class: "group-label", text: "\u6B63\u7C7B\u6982\u7387\uFF08\u53EA\u8BFB\uFF09" }));
      const bar = h("div", { class: "probbar" });
      const track = h("div", { class: "probbar__track" });
      const fill = h("span", { class: "probbar__fill" });
      fill.style.width = (Math.max(0, Math.min(1, row.probPos)) * 100).toFixed(2) + "%";
      track.appendChild(fill);
      const threshold = state.overview ? state.overview.threshold : null;
      if (threshold !== null && threshold > 0 && threshold < 1) {
        const tick = h("span", { class: "probbar__tick" });
        tick.style.left = (threshold * 100).toFixed(2) + "%";
        tick.title = "\u5224\u5B9A\u9608\u503C " + threshold;
        track.appendChild(tick);
      }
      bar.appendChild(track);
      bar.appendChild(h(
        "div",
        { class: "probbar__legend" },
        h("span", { text: "p(\u6B63\u5411) = " + fmt4(row.probPos) }),
        h("span", { text: "p(\u8D1F\u5411) = " + fmt4(row.probNeg) })
      ));
      probBox.appendChild(bar);
      body.appendChild(probBox);
    }
    const dl = h("dl", { class: "kv kv--compact" });
    appendKv(dl, "\u771F\u5B9E\u6807\u7B7E", row.label.text);
    appendKv(dl, "\u9884\u6D4B\u6807\u7B7E", row.pred.text);
    appendKv(dl, "\u7F6E\u4FE1\u5EA6", row.conf === null ? null : fmt4(row.conf), "is-num");
    appendKv(dl, "\u6B63\u7C7B\u6982\u7387", row.probPos === null ? null : fmt4(row.probPos), "is-num");
    appendKv(dl, "\u5EF6\u8FDF", row.latency === null ? null : fmtMs(row.latency) + " ms", "is-num");
    appendKv(dl, "\u8BC4\u8BBA\u957F\u5EA6", row.reviewLength === null ? null : fmtInt(row.reviewLength) + " \u5B57\u7B26", "is-num");
    appendKv(dl, "\u8BED\u8A00\u5207\u7247", row.slice ? SLICE_NAMES[row.slice] || row.slice : null);
    appendKv(dl, "\u5426\u5B9A\u6807\u8BB0", row.negation === null ? null : row.negation ? "\u547D\u4E2D" : "\u672A\u547D\u4E2D");
    appendKv(dl, "\u8F6C\u6298\u6807\u8BB0", row.contrast === null ? null : row.contrast ? "\u547D\u4E2D" : "\u672A\u547D\u4E2D");
    appendKv(dl, "\u9519\u8BEF\u7C7B\u578B", row.errorType);
    appendKv(dl, "\u539F\u56E0\u6807\u8BB0", row.reasonTag);
    appendKv(dl, "\u590D\u6838\u72B6\u6001", row.reviewStatus);
    appendKv(dl, "\u9519\u8BEF\u4FE1\u606F", row.errorMessage);
    const extraKeys = Object.keys(row.raw).filter((key) => {
      if (row.consumed.has(key)) return false;
      const value = row.raw[key];
      return typeof value === "string" || typeof value === "number" || typeof value === "boolean";
    });
    extraKeys.forEach((key) => {
      const value = row.raw[key];
      appendKv(
        dl,
        fieldLabel(key),
        typeof value === "boolean" ? value ? "\u662F" : "\u5426" : value,
        typeof value === "number" ? "is-num" : looksMono(value) ? "is-mono" : ""
      );
    });
    const infoBox = h("div");
    infoBox.appendChild(h("p", { class: "group-label", text: "\u5B57\u6BB5\u660E\u7EC6" }));
    infoBox.appendChild(dl);
    body.appendChild(infoBox);
    if (row.correct === false) {
      body.appendChild(h("p", { class: "hint", text: "\u8BE5\u6761\u4E3A\u9884\u6D4B\u9519\u8BEF\u6837\u672C\u3002\u9519\u8BEF\u539F\u56E0\u6807\u8BB0\u7531\u540E\u7AEF\u89C4\u5219\u7ED9\u51FA\uFF0C\u4EC5\u4F9B\u4EBA\u5DE5\u590D\u6838\u3002" }));
    }
  }

  // src/export.ts
  var EXPORT_PROPS = [
    "fill",
    "fill-opacity",
    "fill-rule",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "stroke-dasharray",
    "stroke-dashoffset",
    "stroke-linecap",
    "stroke-linejoin",
    "font-family",
    "font-size",
    "font-weight",
    "font-style",
    "font-variant-numeric",
    "letter-spacing",
    "text-anchor",
    "dominant-baseline",
    "paint-order",
    "opacity",
    "visibility"
  ];
  var EXPORT_SCALE = 2;
  var PAPER = "#ffffff";
  function svgSize(svg) {
    const vb = svg.viewBox && svg.viewBox.baseVal;
    if (vb && vb.width > 0 && vb.height > 0) return { w: vb.width, h: vb.height };
    const rect = svg.getBoundingClientRect();
    return { w: Math.max(1, rect.width), h: Math.max(1, rect.height) };
  }
  function inlineStyles(source, clone) {
    const from = [source].concat(Array.from(source.querySelectorAll("*")));
    const to = [clone].concat(Array.from(clone.querySelectorAll("*")));
    const len = Math.min(from.length, to.length);
    for (let i = 0; i < len; i++) {
      const src = from[i];
      const dst = to[i];
      const computed = window.getComputedStyle(src);
      let css = "";
      for (const prop of EXPORT_PROPS) {
        const value = computed.getPropertyValue(prop);
        if (value) css += prop + ":" + value + ";";
      }
      dst.setAttribute("style", css);
    }
  }
  function serialize(svg, w, h2) {
    const clone = svg.cloneNode(true);
    inlineStyles(svg, clone);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(w * EXPORT_SCALE));
    clone.setAttribute("height", String(h2 * EXPORT_SCALE));
    if (!clone.getAttribute("viewBox")) clone.setAttribute("viewBox", "0 0 " + w + " " + h2);
    clone.setAttribute("preserveAspectRatio", "xMidYMid meet");
    const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    bg.setAttribute("x", "0");
    bg.setAttribute("y", "0");
    bg.setAttribute("width", String(w));
    bg.setAttribute("height", String(h2));
    bg.setAttribute("fill", PAPER);
    clone.insertBefore(bg, clone.firstChild);
    const text = new XMLSerializer().serializeToString(clone);
    return '<?xml version="1.0" encoding="UTF-8"?>' + text;
  }
  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("\u6D4F\u89C8\u5668\u65E0\u6CD5\u628A SVG \u6E32\u67D3\u4E3A\u56FE\u7247"));
      img.src = url;
    });
  }
  function canvasToBlob(canvas) {
    return new Promise((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error("\u6D4F\u89C8\u5668\u672A\u8FD4\u56DE PNG \u6570\u636E"));
      }, "image/png");
    });
  }
  function stamp() {
    const d = /* @__PURE__ */ new Date();
    const p = (n) => String(n).padStart(2, "0");
    return d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) + "-" + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
  }
  async function exportSvgPng(svg, slug) {
    const size = svgSize(svg);
    const markup = serialize(svg, size.w, size.h);
    const svgUrl = URL.createObjectURL(new Blob([markup], { type: "image/svg+xml;charset=utf-8" }));
    try {
      const img = await loadImage(svgUrl);
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(size.w * EXPORT_SCALE);
      canvas.height = Math.round(size.h * EXPORT_SCALE);
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("\u6D4F\u89C8\u5668\u4E0D\u652F\u6301 canvas 2D\uFF0C\u65E0\u6CD5\u5BFC\u51FA PNG");
      ctx.fillStyle = PAPER;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      const pngUrl = URL.createObjectURL(await canvasToBlob(canvas));
      try {
        const link = document.createElement("a");
        link.href = pngUrl;
        link.download = (slug || "chart") + "-" + stamp() + ".png";
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      } finally {
        window.setTimeout(() => URL.revokeObjectURL(pngUrl), 2e3);
      }
    } finally {
      URL.revokeObjectURL(svgUrl);
    }
  }
  function refreshExportButtons(root) {
    $$(".chart-export", root).forEach((btn) => {
      const host = btn.closest("figure") || btn.closest(".card");
      const hasSvg = !!(host && host.querySelector(".chart svg"));
      btn.hidden = !hasSvg;
    });
  }
  function bindExportButtons() {
    document.addEventListener("click", (e) => {
      const target = e.target;
      const btn = target.closest ? target.closest(".chart-export") : null;
      if (!btn || btn.disabled) return;
      const host = btn.closest("figure") || btn.closest(".card");
      const svg = host ? host.querySelector(".chart svg") : null;
      if (!svg) return;
      const label = btn.textContent || "";
      btn.disabled = true;
      btn.textContent = "\u5BFC\u51FA\u4E2D\u2026";
      exportSvgPng(svg, btn.dataset.slug || "chart").then(() => {
        btn.textContent = "\u5DF2\u5BFC\u51FA";
        window.setTimeout(() => {
          btn.textContent = label;
          btn.disabled = false;
        }, 1200);
      }).catch((err) => {
        const message = err instanceof Error ? err.message : String(err);
        btn.textContent = "\u5BFC\u51FA\u5931\u8D25";
        btn.title = message;
        window.setTimeout(() => {
          btn.textContent = label;
          btn.disabled = false;
        }, 2400);
      });
    });
  }
  function bindPrintButton() {
    const btn = $("#print-page");
    if (btn) btn.addEventListener("click", () => window.print());
  }

  // src/charts.ts
  function orientConfusion(matrix, labels) {
    if (!Array.isArray(matrix) || matrix.length < 2) return null;
    const base = [0, 1].map((i) => [0, 1].map((j) => num(matrix[i] && matrix[i][j]) || 0));
    let order = [0, 1];
    let ordered = false;
    if (Array.isArray(labels) && labels.length >= 2) {
      const codes = labels.map(normalizeLabel);
      const negIdx = codes.findIndex((c) => c.code === 0);
      const posIdx = codes.findIndex((c) => c.code === 1);
      if (negIdx >= 0 && posIdx >= 0) {
        order = [negIdx, posIdx];
        ordered = true;
      }
    }
    const out = [[0, 0], [0, 0]];
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) out[r][c] = base[order[r]][order[c]];
    }
    return { matrix: out, ordered };
  }
  function normalizeConfusion(raw) {
    if (!raw) return null;
    if (Array.isArray(raw)) {
      if (Array.isArray(raw[0])) return orientConfusion(raw, null);
      const m = [[0, 0], [0, 0]];
      let hit = false;
      raw.forEach((entry) => {
        if (!isObj(entry)) return;
        const t = num(pick(entry, "true_label", "label", "true", "y_true", "actual"));
        const p = num(pick(entry, "pred_label", "prediction", "pred", "y_pred", "predicted"));
        const c = num(pick(entry, "count", "n", "value"));
        if (t === null || p === null || t < 0 || t > 1 || p < 0 || p > 1) return;
        m[t][p] += c === null ? 0 : c;
        hit = true;
      });
      return hit ? orientConfusion(m, null) : null;
    }
    if (!isObj(raw)) return null;
    const matrix = pick(raw, "matrix", "confusion_matrix", "values", "counts");
    const labels = firstArray(raw, ["labels", "class_labels", "classes"]);
    if (Array.isArray(matrix) && Array.isArray(matrix[0])) return orientConfusion(matrix, labels);
    const tn = num(pick(raw, "tn", "true_negative", "true_negatives"));
    const fp = num(pick(raw, "fp", "false_positive", "false_positives"));
    const fn = num(pick(raw, "fn", "false_negative", "false_negatives"));
    const tp = num(pick(raw, "tp", "true_positive", "true_positives"));
    if (tn !== null || fp !== null || fn !== null || tp !== null) {
      return orientConfusion([[tn || 0, fp || 0], [fn || 0, tp || 0]], labels);
    }
    return null;
  }
  function normalizeReliability(raw) {
    if (!raw) return null;
    const src = isObj(raw) ? raw : {};
    const nBins = num(pick(src, "n_bins", "num_bins", "bins_count"));
    const edges = firstArray(src, ["bin_edges", "edges", "boundaries"]);
    let bins = [];
    const objBins = Array.isArray(raw) ? raw : firstArray(src, ["bins", "data", "points", "items"]);
    if (objBins && objBins.length && isObj(objBins[0])) {
      bins = objBins.map((b, i) => {
        const count = num(pick(b, "count", "n", "n_samples", "samples"));
        let acc = num(pick(b, "accuracy", "acc", "observed_accuracy", "correct_rate", "empirical_accuracy"));
        if (acc === null) {
          const sum = num(pick(b, "correct_sum", "n_correct", "sum_correct"));
          if (sum !== null && count) acc = sum / count;
        }
        const conf = num(pick(b, "confidence", "mean_confidence", "avg_confidence", "conf", "mean_conf"));
        let lower = num(pick(b, "lower", "bin_lower", "bin_low", "start", "lo", "left"));
        let upper = num(pick(b, "upper", "bin_upper", "bin_high", "end", "hi", "right"));
        const center = num(pick(b, "center", "bin_center", "midpoint"));
        if (lower === null && edges && edges.length > i) lower = num(edges[i]);
        if (upper === null && edges && edges.length > i + 1) upper = num(edges[i + 1]);
        if (lower !== null && upper === null && nBins) upper = lower + 1 / nBins;
        return { count, acc, conf, lower, upper, center };
      });
    } else {
      const counts = firstArray(src, ["counts", "bin_counts", "n"]);
      const accs = firstArray(src, ["accuracies", "accuracy", "acc", "bin_accuracy"]);
      const confs = firstArray(src, ["confidences", "confidence", "mean_confidences", "bin_confidence"]);
      const len = Math.max(counts ? counts.length : 0, accs ? accs.length : 0);
      if (!len) return null;
      for (let i = 0; i < len; i++) {
        bins.push({
          count: counts ? num(counts[i]) : null,
          acc: accs ? num(accs[i]) : null,
          conf: confs ? num(confs[i]) : null,
          lower: edges && edges.length > i ? num(edges[i]) : null,
          upper: edges && edges.length > i + 1 ? num(edges[i + 1]) : null,
          center: null
        });
      }
    }
    if (!bins.length) return null;
    const width = nBins ? 1 / nBins : null;
    let inferred = false;
    bins.forEach((b, i) => {
      if (b.lower === null && b.upper === null) {
        if (b.center !== null) {
          b.lower = b.center - (width || 0.04) / 2;
          b.upper = b.center + (width || 0.04) / 2;
        } else if (b.conf !== null) {
          b.lower = b.conf - (width || 0.04) / 2;
          b.upper = b.conf + (width || 0.04) / 2;
          inferred = true;
        } else if (width) {
          b.lower = i * width;
          b.upper = (i + 1) * width;
          inferred = true;
        }
      }
    });
    const usable = bins.filter((b) => b.acc !== null && b.lower !== null && b.upper !== null);
    if (!usable.length) return null;
    return { bins, nBins, inferred };
  }
  function parseRiskPoint(p) {
    if (!isObj(p)) return null;
    const coverage = num(pick(p, "coverage", "cov", "x"));
    let risk = num(pick(p, "risk", "error_rate", "error", "y"));
    const threshold = num(pick(p, "threshold", "conf_threshold", "t"));
    if (risk === null) {
      const errors = num(pick(p, "errors", "n_errors"));
      const n = num(pick(p, "n", "count", "n_samples"));
      if (errors !== null && n) risk = errors / n;
    }
    if (coverage === null || risk === null) return null;
    return {
      coverage,
      risk,
      threshold,
      kept: num(pick(p, "n_kept", "kept", "n_retained", "retained")),
      rejected: num(pick(p, "n_rejected", "rejected", "n_abstained"))
    };
  }
  function parseBaseline(raw) {
    if (!isObj(raw)) return null;
    const points = (firstArray(raw, ["points", "data", "items"]) || []).map(parseRiskPoint).filter((p) => p !== null);
    let risk = num(pick(raw, "risk", "error_rate", "value", "y"));
    if (risk === null && points.length) risk = points[0].risk;
    if (risk === null && !points.length) return null;
    return {
      risk,
      description: str(pick(raw, "description", "note", "text", "label")),
      points
    };
  }
  function normalizeRiskCoverage(raw) {
    if (!raw) return null;
    const src = isObj(raw) ? raw : {};
    let points = Array.isArray(raw) ? raw : firstArray(src, ["points", "curve", "data", "items", "rows"]);
    if (!points && Array.isArray(src.coverage)) {
      const cov = src.coverage;
      const risk = firstArray(src, ["risk", "risks", "error_rate"]);
      const thr = firstArray(src, ["threshold", "thresholds", "conf_threshold"]);
      points = cov.map((c, i) => ({
        coverage: c,
        risk: risk ? risk[i] : null,
        threshold: thr ? thr[i] : null
      }));
    }
    if (!points || !points.length) return null;
    const out = points.map(parseRiskPoint).filter((p) => p !== null);
    if (!out.length) return null;
    out.sort((a, b) => a.coverage - b.coverage);
    const op = firstObj(src, ["operating_point", "current", "current_point"]);
    const operating = op ? parseRiskPoint(op) : null;
    return {
      points: out,
      operating,
      operatingProvided: op !== null,
      baseline: parseBaseline(pick(src, "random_baseline", "baseline", "random")),
      overallErrorRate: num(pick(src, "overall_error_rate", "overall_risk", "error_rate")),
      criterion: str(pick(src, "criterion", "method", "description"))
    };
  }
  function normalizeSlices(raw) {
    if (!raw) return [];
    let entries = [];
    if (Array.isArray(raw)) {
      entries = raw.map((item, i) => ({ key: str(pick(item, "slice", "name", "key")) || "slice_" + i, value: item }));
    } else if (isObj(raw)) {
      entries = Object.keys(raw).map((key) => ({ key, value: raw[key] }));
    }
    return entries.map((entry) => {
      const v = isObj(entry.value) ? entry.value : {};
      const name = str(pick(v, "slice", "name", "key")) || entry.key;
      return {
        key: entry.key,
        name: SLICE_NAMES[name] || name,
        rawName: name,
        n: num(pick(v, "n", "n_samples", "count", "num_samples")),
        accuracy: num(pick(v, "accuracy", "acc")),
        macroF1: num(pick(v, "macro_f1", "macroF1")),
        negRecall: num(pick(v, "negative_recall", "recall_negative")),
        posRecall: num(pick(v, "positive_recall", "recall_positive")),
        ece: num(pick(v, "ece")),
        errors: num(pick(v, "n_errors", "errors", "error_count")),
        sufficient: toBool(pick(v, "sufficient_sample", "sufficient", "reliable")),
        notes: toStrings(pick(v, "notes", "note", "warning"))
      };
    });
  }
  function normalizeOodEntry(key, value) {
    if (!isObj(value)) {
      const text = str(value);
      return text ? { key, name: OOD_NAMES[key] || key, metrics: { n: null, accuracy: null, macroF1: null, negRecall: null, posRecall: null, ece: null, errors: null }, notes: [text], reference: null, rows: [], source: null } : null;
    }
    return {
      key,
      name: str(pick(value, "name", "title", "label", "dataset")) || OOD_NAMES[key] || key,
      metrics: {
        n: num(pick(value, "n_samples", "num_samples", "n", "count", "rows")),
        accuracy: num(pick(value, "accuracy", "acc")),
        macroF1: num(pick(value, "macro_f1", "macroF1")),
        negRecall: num(pick(value, "negative_recall", "recall_negative")),
        posRecall: num(pick(value, "positive_recall", "recall_positive")),
        ece: num(pick(value, "ece")),
        errors: num(pick(value, "n_errors", "errors", "error_count"))
      },
      notes: toStrings(pick(value, "notes", "note", "comment", "comments", "disclaimer", "conclusion", "summary", "definition")),
      reference: firstObj(value, ["internal_test_reference", "internal_reference", "reference"]),
      rows: firstArray(value, ["rows", "items", "predictions", "samples", "cases"]) || [],
      source: str(pick(value, "source", "origin", "path", "csv", "dataset_path"))
    };
  }
  function normalizeOod(root) {
    const containers = ["ood", "out_of_domain", "ood_diagnostics", "external", "external_diagnostics", "diagnostics", "domain_shift", "transfer"];
    let entries = [];
    for (let i = 0; i < containers.length; i++) {
      const value = root[containers[i]];
      if (!value) continue;
      if (Array.isArray(value)) {
        entries = value.map((item, idx) => ({ key: str(pick(item, "key", "name", "id")) || "entry_" + idx, value: item }));
      } else if (isObj(value)) {
        const looksLikeEntry = ["n_samples", "accuracy", "macro_f1", "n", "num_samples"].some((k) => k in value);
        if (looksLikeEntry) entries = [{ key: containers[i], value }];
        else entries = Object.keys(value).map((k) => ({ key: k, value: value[k] }));
      }
      if (entries.length) break;
    }
    if (!entries.length) {
      for (const k of ["maide", "sample", "official_sample", "kaggle", "online_shopping"]) {
        if (root[k]) entries.push({ key: k, value: root[k] });
      }
    }
    return entries.map((e) => normalizeOodEntry(e.key, e.value)).filter((e) => e !== null);
  }
  function normalizeExternalDiagnostic(raw) {
    if (!isObj(raw)) return null;
    return {
      exists: toBool(pick(raw, "exists")),
      summary: isObj(raw.summary) ? raw.summary : null,
      source: str(pick(raw, "source", "path", "origin")),
      note: str(pick(raw, "note", "notes", "description"))
    };
  }
  var EXTERNAL_GROUP_NAMES = {
    by_side_group: "\u6309\u8BC4\u8BBA\u5206\u9762",
    by_score_band: "\u6309\u8BC4\u5206\u5E26",
    negative_by_upside_presence: "\u8D1F\u8BC4\u4E2D\u662F\u5426\u542B\u8912\u4E49\u6BB5"
  };
  var EXTERNAL_ITEM_NAMES = {
    overall: "\u57DF\u5916\u8FC1\u79FB\u96C6 \xB7 \u603B\u4F53",
    clear_label_subset: "\u660E\u786E\u6807\u7B7E\u5B50\u96C6",
    both: "\u540C\u65F6\u542B\u8912/\u8D2C\u4E24\u6BB5",
    downside_only: "\u53EA\u6709\u8D2C\u4E49\u6BB5",
    upside_only: "\u53EA\u6709\u8912\u4E49\u6BB5",
    True: "\u542B\u8912\u4E49\u6BB5",
    False: "\u4E0D\u542B\u8912\u4E49\u6BB5"
  };
  function externalEntryName(groupKey, itemKey, value) {
    const custom = isObj(value) ? str(pick(value, "name", "title", "label", "dataset")) : null;
    if (custom) return custom;
    const item = EXTERNAL_ITEM_NAMES[itemKey] || itemKey;
    if (groupKey === "overall" || groupKey === "clear_label_subset") return item;
    return (EXTERNAL_GROUP_NAMES[groupKey] || groupKey) + " \xB7 " + item;
  }
  function normalizeExternalSummary(summary) {
    const entries = [];
    const reference = firstObj(summary, ["internal_test_reference", "internal_reference", "reference"]);
    const nestedGroups = ["by_side_group", "by_score_band", "negative_by_upside_presence"];
    Object.keys(summary).forEach((groupKey) => {
      if (groupKey === "internal_test_reference" || groupKey === "internal_reference" || groupKey === "reference") return;
      const value = summary[groupKey];
      if (nestedGroups.indexOf(groupKey) >= 0 && isObj(value)) {
        Object.keys(value).forEach((itemKey) => {
          const entry2 = normalizeOodEntry(groupKey + "." + itemKey, value[itemKey]);
          if (!entry2) return;
          entry2.name = externalEntryName(groupKey, itemKey, value[itemKey]);
          entries.push(entry2);
        });
        return;
      }
      const entry = normalizeOodEntry(groupKey, value);
      if (!entry) return;
      entry.name = externalEntryName(groupKey, groupKey, value);
      if (groupKey === "overall") entry.reference = reference;
      entries.push(entry);
    });
    return entries;
  }
  function parseAnalysis(raw) {
    const root = unwrap(raw);
    if (!isObj(root)) return null;
    return {
      raw: root,
      confusion: normalizeConfusion(pick(root, "confusion_matrix", "confusion", "cm", "confusionMatrix")),
      reliability: normalizeReliability(pick(root, "reliability", "reliability_diagram", "calibration_curve", "reliability_bins")),
      riskCoverage: normalizeRiskCoverage(pick(root, "risk_coverage", "risk_coverage_curve", "riskCoverage", "rc_curve")),
      slices: normalizeSlices(pick(root, "slices", "slice_metrics", "language_slices")),
      slicesNote: str(pick(root, "rule_disclaimer", "slice_disclaimer", "slices_note", "slices_disclaimer")),
      ood: normalizeOod(root),
      externalDiagnostic: normalizeExternalDiagnostic(pick(root, "external_diagnostic", "externalDiagnostic"))
    };
  }
  function setChartMeta(container, capEl, visible) {
    if (capEl) capEl.hidden = !visible;
    const figure = container && container.closest ? container.closest("figure") : null;
    if (!figure) return;
    const details = figure.querySelector(".datatable");
    if (details) details.hidden = !visible;
  }
  function niceMax(v) {
    if (!(v > 0)) return 0.1;
    const exp = Math.pow(10, Math.floor(Math.log10(v)));
    const f = v / exp;
    const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
    return nice * exp;
  }
  function legend(items) {
    const box = h("div", { class: "chart-legend" });
    items.forEach((it) => {
      box.appendChild(h(
        "span",
        { class: "chart-legend__item" },
        h("span", { class: "chart-legend__swatch " + it.cls }),
        h("span", { text: it.text })
      ));
    });
    return box;
  }
  function makeHit(group, link, ariaLabel) {
    const active = getActiveLinkKey() === link.key;
    group.setAttribute("class", "chart-hit" + (active ? " is-active" : ""));
    group.setAttribute("role", "button");
    group.setAttribute("tabindex", "0");
    group.setAttribute("aria-pressed", active ? "true" : "false");
    group.setAttribute("aria-label", ariaLabel);
    group.setAttribute("data-link-key", link.key);
    const activate = () => applyChartLink(link);
    group.addEventListener("click", activate);
    group.addEventListener("keydown", (ev) => {
      const ke = ev;
      if (ke.key === "Enter" || ke.key === " ") {
        ke.preventDefault();
        activate();
      }
    });
  }
  function ensureTip(container) {
    let tip = container.querySelector(".chart-tip");
    if (!tip) {
      tip = h("div", { class: "chart-tip", "aria-hidden": "true", hidden: true });
      container.appendChild(tip);
    }
    return tip;
  }
  function showTip(tip, container, clientX, clientY, title, lines) {
    clear(tip);
    tip.appendChild(h("p", { class: "chart-tip__title", text: title }));
    lines.forEach((line) => tip.appendChild(h("p", { text: line })));
    tip.hidden = false;
    const rect = container.getBoundingClientRect();
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    let left = clientX - rect.left + 14;
    if (left + tw > rect.width) left = clientX - rect.left - tw - 14;
    if (left < 0) left = 0;
    let top = clientY - rect.top - th - 12;
    if (top < 0) top = clientY - rect.top + 18;
    tip.style.left = Math.round(left) + "px";
    tip.style.top = Math.round(top) + "px";
  }
  function hideTip(tip) {
    tip.hidden = true;
  }
  function renderConfusion(container, capEl, tableEl, cm) {
    clear(container);
    clear(tableEl);
    if (!cm) {
      capEl.textContent = "";
      setChartMeta(container, capEl, false);
      renderState(container, { kind: "empty", compact: true, title: "\u672A\u63D0\u4F9B\u6DF7\u6DC6\u77E9\u9635", message: "/api/analysis \u672A\u5305\u542B\u53EF\u8BC6\u522B\u7684 confusion_matrix \u5B57\u6BB5\u3002" });
      return;
    }
    setChartMeta(container, capEl, true);
    const m = cm.matrix;
    const rowTotals = [m[0][0] + m[0][1], m[1][0] + m[1][1]];
    const colTotals = [m[0][0] + m[1][0], m[0][1] + m[1][1]];
    const max = Math.max(1, m[0][0], m[0][1], m[1][0], m[1][1]);
    const classNames = ["\u8D1F\u5411 (0)", "\u6B63\u5411 (1)"];
    const shortNames = ["\u8D1F\u5411", "\u6B63\u5411"];
    const W = 430;
    const left = 116;
    const top = 58;
    const cell = 120;
    const gap = 6;
    const H = top + cell * 2 + gap + 44;
    const svg = s("svg", {
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-labelledby": "cm-title cm-desc"
    });
    svg.appendChild(s("title", { id: "cm-title" }, "\u6DF7\u6DC6\u77E9\u9635\uFF1A\u884C\u662F\u771F\u5B9E\u6807\u7B7E\uFF0C\u5217\u662F\u9884\u6D4B\u6807\u7B7E"));
    svg.appendChild(s(
      "desc",
      { id: "cm-desc" },
      "\u771F\u5B9E\u8D1F\u5411\u9884\u6D4B\u4E3A\u8D1F\u5411 " + m[0][0] + " \u6761\uFF0C\u8BEF\u5224\u4E3A\u6B63\u5411 " + m[0][1] + " \u6761\uFF1B\u771F\u5B9E\u6B63\u5411\u9884\u6D4B\u4E3A\u6B63\u5411 " + m[1][1] + " \u6761\uFF0C\u8BEF\u5224\u4E3A\u8D1F\u5411 " + m[1][0] + " \u6761\u3002"
    ));
    svg.appendChild(s("text", { class: "svg-label", x: left + cell + gap / 2, y: 18, "text-anchor": "middle" }, "\u9884\u6D4B\u7C7B\u522B"));
    svg.appendChild(s("text", { class: "svg-label", x: 20, y: top + cell + gap / 2, "text-anchor": "middle", transform: "rotate(-90 20 " + (top + cell + gap / 2) + ")" }, "\u771F\u5B9E\u7C7B\u522B"));
    for (let c = 0; c < 2; c++) {
      svg.appendChild(s("text", {
        class: "svg-axis",
        x: left + c * (cell + gap) + cell / 2,
        y: top - 12,
        "text-anchor": "middle"
      }, classNames[c]));
    }
    for (let r = 0; r < 2; r++) {
      svg.appendChild(s("text", {
        class: "svg-axis",
        x: left - 12,
        y: top + r * (cell + gap) + cell / 2 + 4,
        "text-anchor": "end"
      }, classNames[r]));
    }
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        const value = m[r][c];
        const isDiag = r === c;
        const alpha = 0.08 + 0.72 * (value / max);
        const x = left + c * (cell + gap);
        const y = top + r * (cell + gap);
        const group = s("g");
        const shareText = rowTotals[r] ? (value / rowTotals[r] * 100).toFixed(1) + "%" : "\u2014";
        group.appendChild(s(
          "title",
          null,
          "\u771F\u5B9E " + classNames[r] + " \u2192 \u9884\u6D4B " + classNames[c] + "\uFF1A" + value + " \u6761" + (rowTotals[r] ? "\uFF08\u5360\u8BE5\u884C " + (value / rowTotals[r] * 100).toFixed(1) + "%\uFF09" : "") + "\u3002\u70B9\u51FB\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009\u3002"
        ));
        group.appendChild(s("rect", {
          class: "svg-cell",
          x,
          y,
          width: cell,
          height: cell,
          rx: 8,
          fill: isDiag ? "#1c4e80" : "#b3261e",
          "fill-opacity": alpha.toFixed(3),
          stroke: isDiag ? "#1c4e80" : "#b3261e",
          "stroke-opacity": 0.25
        }));
        const textColor = alpha > 0.52 ? "#ffffff" : "#15181c";
        const subColor = alpha > 0.52 ? "rgba(255,255,255,0.86)" : "#474d55";
        group.appendChild(s("text", {
          class: "svg-big",
          x: x + cell / 2,
          y: y + cell / 2 + 4,
          "text-anchor": "middle",
          fill: textColor
        }, String(value)));
        group.appendChild(s("text", {
          class: "svg-small",
          x: x + cell / 2,
          y: y + cell / 2 + 26,
          "text-anchor": "middle",
          fill: subColor
        }, isDiag ? "\u6B63\u786E \xB7 " + shareText : "\u8BEF\u5224 \xB7 " + shareText));
        const kindText = isDiag ? "\u6B63\u786E" : r === 1 ? "FN" : "FP";
        makeHit(group, {
          key: "cm:" + r + ":" + c,
          source: "\u6DF7\u6DC6\u77E9\u9635",
          label: "\u771F\u5B9E" + shortNames[r] + " \u2192 \u9884\u6D4B" + shortNames[c] + "\uFF08" + kindText + "\uFF09",
          filters: {
            label: String(r),
            pred: String(c),
            correct: isDiag ? "correct" : "wrong",
            sort: isDiag ? "conf_desc" : "error_first"
          }
        }, "\u771F\u5B9E" + shortNames[r] + "\u3001\u9884\u6D4B" + shortNames[c] + "\uFF1A" + value + " \u6761\uFF0C\u70B9\u51FB\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009");
        svg.appendChild(group);
      }
    }
    const legendY = top + cell * 2 + gap + 24;
    svg.appendChild(s("rect", { x: left, y: legendY - 9, width: 10, height: 10, rx: 2, fill: "#1c4e80" }));
    svg.appendChild(s("text", { class: "svg-axis", x: left + 16, y: legendY }, "\u9884\u6D4B\u6B63\u786E"));
    svg.appendChild(s("rect", { x: left + 92, y: legendY - 9, width: 10, height: 10, rx: 2, fill: "#b3261e" }));
    svg.appendChild(s("text", { class: "svg-axis", x: left + 108, y: legendY }, "\u9884\u6D4B\u9519\u8BEF"));
    container.appendChild(svg);
    capEl.textContent = "\u884C\u662F\u771F\u5B9E\u6807\u7B7E\uFF0C\u5217\u662F\u9884\u6D4B\u6807\u7B7E\uFF1B\u6BCF\u683C\u4E0B\u65B9\u4E3A\u5360\u8BE5\u884C\uFF08\u771F\u5B9E\u7C7B\u522B\uFF09\u7684\u6BD4\u4F8B\u3002" + (cm.ordered ? "\u7C7B\u522B\u987A\u5E8F\u6765\u81EA\u540E\u7AEF labels \u5B57\u6BB5\u3002" : "\u540E\u7AEF\u672A\u63D0\u4F9B\u7C7B\u522B\u987A\u5E8F\uFF0C\u6B64\u5904\u6309 \u8D1F\u5411 (0)\u3001\u6B63\u5411 (1) \u6392\u5217\u3002") + "\u70B9\u51FB\u4EFB\u4E00\u5355\u5143\u683C\u53EF\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009\u5BF9\u5E94\u6837\u672C\uFF0C\u518D\u6B21\u70B9\u51FB\u53D6\u6D88\u3002";
    const table = h("table", { class: "minitable" });
    table.appendChild(h("thead", null, h(
      "tr",
      null,
      h("th", { scope: "col", text: "\u771F\u5B9E \\ \u9884\u6D4B" }),
      h("th", { scope: "col", text: classNames[0] }),
      h("th", { scope: "col", text: classNames[1] }),
      h("th", { scope: "col", text: "\u5408\u8BA1" })
    )));
    const tb = h("tbody");
    for (let r = 0; r < 2; r++) {
      tb.appendChild(h(
        "tr",
        null,
        h("th", { scope: "row", text: classNames[r] }),
        h("td", { text: fmtInt(m[r][0]) }),
        h("td", { text: fmtInt(m[r][1]) }),
        h("td", { text: fmtInt(rowTotals[r]) })
      ));
    }
    tb.appendChild(h(
      "tr",
      null,
      h("th", { scope: "row", text: "\u5408\u8BA1" }),
      h("td", { text: fmtInt(colTotals[0]) }),
      h("td", { text: fmtInt(colTotals[1]) }),
      h("td", { text: fmtInt(colTotals[0] + colTotals[1]) })
    ));
    table.appendChild(tb);
    tableEl.appendChild(table);
  }
  function renderReliability(container, capEl, tableEl, rel) {
    clear(container);
    clear(tableEl);
    if (!rel) {
      capEl.textContent = "";
      setChartMeta(container, capEl, false);
      renderState(container, { kind: "empty", compact: true, title: "\u672A\u63D0\u4F9B\u53EF\u9760\u6027\u6570\u636E", message: "/api/analysis \u672A\u5305\u542B\u53EF\u8BC6\u522B\u7684 reliability \u5B57\u6BB5\u3002" });
      return;
    }
    setChartMeta(container, capEl, true);
    const bins = rel.bins;
    let d0 = Infinity;
    let d1 = -Infinity;
    bins.forEach((b) => {
      if (b.lower !== null) d0 = Math.min(d0, b.lower);
      if (b.upper !== null) d1 = Math.max(d1, b.upper);
    });
    if (!Number.isFinite(d0) || !Number.isFinite(d1) || d1 <= d0) {
      d0 = 0.5;
      d1 = 1;
    }
    if (d0 < 0) d0 = 0;
    if (d1 > 1) d1 = 1;
    if (d0 >= 0.5 - 1e-9) d0 = 0.5;
    const W = 460;
    const H = 352;
    const x0 = 56;
    const x1 = 446;
    const yTop = 18;
    const yBot = 226;
    const stripTop = 280;
    const stripBot = 312;
    const sx = (v) => x0 + (v - d0) / (d1 - d0) * (x1 - x0);
    const sy = (v) => yBot - v * (yBot - yTop);
    const svg = s("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-labelledby": "rel-title rel-desc" });
    svg.appendChild(s("title", { id: "rel-title" }, "\u53EF\u9760\u6027\u56FE\uFF1A\u5404\u7F6E\u4FE1\u5EA6\u5206\u7BB1\u7684\u5B9E\u9645\u51C6\u786E\u7387"));
    const usableBins = bins.filter((b) => b.acc !== null && b.count !== 0);
    svg.appendChild(s(
      "desc",
      { id: "rel-desc" },
      "\u5171 " + bins.length + " \u4E2A\u5206\u7BB1\uFF0C\u5176\u4E2D " + usableBins.length + " \u4E2A\u6709\u6837\u672C\uFF1B\u865A\u7EBF\u4E3A\u7406\u60F3\u6821\u51C6\uFF1B\u7EA2\u8272\u67F1\u4E3A\u8FC7\u5EA6\u81EA\u4FE1\uFF08\u51C6\u786E\u7387\u4F4E\u4E8E\u5E73\u5747\u7F6E\u4FE1\u5EA6\uFF09\uFF0C\u84DD\u8272\u67F1\u4E3A\u4E0D\u8DB3\u81EA\u4FE1\u3002"
    ));
    for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
      svg.appendChild(s("line", { class: "svg-grid", x1: x0, x2: x1, y1: sy(tick), y2: sy(tick) }));
      svg.appendChild(s("text", { class: "svg-axis", x: x0 - 8, y: sy(tick) + 4, "text-anchor": "end" }, tick.toFixed(2)));
    }
    const step = d1 - d0 > 0.6 ? 0.2 : 0.1;
    for (let v = d0; v <= d1 + 1e-9; v += step) {
      svg.appendChild(s("line", { class: "svg-axis-line", x1: sx(v), x2: sx(v), y1: yBot, y2: yBot + 5 }));
      svg.appendChild(s("text", { class: "svg-axis", x: sx(v), y: yBot + 19, "text-anchor": "middle" }, v.toFixed(2)));
    }
    const idealStart = Math.max(d0, 0.5);
    svg.appendChild(s("line", { class: "svg-ideal", x1: sx(idealStart), y1: sy(idealStart), x2: sx(d1), y2: sy(d1) }));
    svg.appendChild(s("text", {
      class: "svg-axis svg-halo",
      x: sx(idealStart) + 6,
      y: sy(idealStart) - 8,
      "text-anchor": "start"
    }, "\u7406\u60F3\u6821\u51C6"));
    const maxCount = Math.max(1, ...bins.map((b) => b.count === null ? 0 : b.count));
    let over = 0;
    let under = 0;
    bins.forEach((b) => {
      if (b.lower === null || b.upper === null) return;
      const bx = Math.max(x0, sx(b.lower));
      const bw = Math.max(1, Math.min(x1, sx(b.upper)) - bx - 1);
      if (b.count !== 0 && b.acc !== null) {
        const by = sy(Math.max(0, Math.min(1, b.acc)));
        const gap = b.conf === null ? null : b.acc - b.conf;
        const tone = gap === null ? "" : gap < -1e-9 ? " svg-bar--over" : gap > 1e-9 ? " svg-bar--under" : " svg-bar--even";
        if (gap !== null && gap < -1e-9) over += 1;
        if (gap !== null && gap > 1e-9) under += 1;
        const rect = s("rect", {
          class: "svg-bar" + tone,
          x: bx,
          y: by,
          width: bw,
          height: Math.max(0, yBot - by),
          rx: 2
        });
        const toneText = gap === null ? "" : (gap < -1e-9 ? "\uFF0C\u8FC7\u5EA6\u81EA\u4FE1 " : gap > 1e-9 ? "\uFF0C\u4E0D\u8DB3\u81EA\u4FE1 " : "\uFF0C\u4E0E\u7F6E\u4FE1\u5EA6\u6301\u5E73 ") + (gap === null ? "" : Math.abs(gap).toFixed(3));
        rect.appendChild(s(
          "title",
          null,
          "\u7F6E\u4FE1\u5EA6 " + b.lower.toFixed(3) + "\u2013" + b.upper.toFixed(3) + "\uFF1A\u51C6\u786E\u7387 " + (b.acc === null ? "\u2014" : b.acc.toFixed(3)) + "\uFF0C\u5E73\u5747\u7F6E\u4FE1\u5EA6 " + (b.conf === null ? "\u2014" : b.conf.toFixed(3)) + "\uFF0C\u6837\u672C " + (b.count === null ? "\u2014" : b.count) + " \u6761" + toneText
        ));
        svg.appendChild(rect);
        if (gap !== null && Math.abs(gap) > 1e-9) {
          svg.appendChild(s("line", {
            class: "svg-gap",
            x1: sx(b.conf),
            x2: sx(b.conf),
            y1: sy(Math.max(0, Math.min(1, b.conf))),
            y2: by
          }));
        }
      }
      if (b.count !== null && b.count > 0) {
        const ch = b.count / maxCount * (stripBot - stripTop);
        svg.appendChild(s("rect", {
          class: "svg-bar--muted",
          x: bx,
          y: stripBot - ch,
          width: bw,
          height: ch,
          rx: 1
        }));
      }
    });
    svg.appendChild(s("line", { class: "svg-axis-line", x1: x0, x2: x1, y1: yBot, y2: yBot }));
    svg.appendChild(s("line", { class: "svg-axis-line", x1: x0, x2: x1, y1: stripBot, y2: stripBot }));
    svg.appendChild(s("text", { class: "svg-axis", x: x0, y: stripTop - 12 }, "\u5404\u7BB1\u6837\u672C\u6570\uFF08\u6700\u9AD8 " + fmtInt(maxCount) + " \u6761\uFF09"));
    svg.appendChild(s("text", { class: "svg-label", x: (x0 + x1) / 2, y: H - 12, "text-anchor": "middle" }, "\u9884\u6D4B\u7C7B\u522B\u7F6E\u4FE1\u5EA6"));
    svg.appendChild(s("text", {
      class: "svg-label",
      x: 16,
      y: (yTop + yBot) / 2,
      "text-anchor": "middle",
      transform: "rotate(-90 16 " + (yTop + yBot) / 2 + ")"
    }, "\u5B9E\u9645\u51C6\u786E\u7387"));
    container.appendChild(svg);
    container.appendChild(legend([
      { cls: "swatch--over", text: "\u8FC7\u5EA6\u81EA\u4FE1\uFF08\u51C6\u786E\u7387 < \u5E73\u5747\u7F6E\u4FE1\u5EA6\uFF09" + (over ? " " + over + " \u7BB1" : "") },
      { cls: "swatch--under", text: "\u4E0D\u8DB3\u81EA\u4FE1\uFF08\u51C6\u786E\u7387 > \u5E73\u5747\u7F6E\u4FE1\u5EA6\uFF09" + (under ? " " + under + " \u7BB1" : "") }
    ]));
    capEl.textContent = "\u67F1\u9AD8\u4E3A\u5404\u5206\u7BB1\u7684\u5B9E\u9645\u51C6\u786E\u7387\uFF0C\u865A\u7EBF\u4E3A\u7406\u60F3\u6821\u51C6\uFF1B\u67F1\u8272\u8868\u793A\u51C6\u786E\u7387\u4E0E\u5E73\u5747\u7F6E\u4FE1\u5EA6\u7684\u9AD8\u4F4E\u5173\u7CFB\uFF0C\u7EC6\u7AD6\u7EBF\u8FDE\u63A5\u67F1\u9876\u4E0E\u7406\u60F3\u6821\u51C6\u7EBF\uFF08\u6821\u51C6\u5DEE\u8DDD\uFF09\u3002\u4E0B\u65B9\u7070\u8272\u6761\u4E3A\u7BB1\u5185\u6837\u672C\u6570\u3002" + (rel.nBins ? "\u5206\u7BB1\u6570 " + rel.nBins + "\uFF08\u7B49\u5BBD\uFF09\u3002" : "") + (rel.inferred ? "\u540E\u7AEF\u672A\u63D0\u4F9B\u5206\u7BB1\u8FB9\u754C\uFF0C\u6A2A\u8F74\u4F4D\u7F6E\u6309\u7B49\u5BBD\u533A\u95F4\u63A8\u65AD\u3002" : "");
    const table = h("table", { class: "minitable" });
    table.appendChild(h("thead", null, h(
      "tr",
      null,
      h("th", { scope: "col", text: "\u533A\u95F4" }),
      h("th", { scope: "col", text: "\u6837\u672C\u6570" }),
      h("th", { scope: "col", text: "\u51C6\u786E\u7387" }),
      h("th", { scope: "col", text: "\u5E73\u5747\u7F6E\u4FE1\u5EA6" }),
      h("th", { scope: "col", text: "\u51C6\u786E\u7387 \u2212 \u7F6E\u4FE1\u5EA6" })
    )));
    const tb = h("tbody");
    bins.forEach((b) => {
      const rangeText = b.lower !== null && b.upper !== null ? b.lower.toFixed(3) + "\u2013" + b.upper.toFixed(3) : "\u2014";
      const gap = b.acc !== null && b.conf !== null ? b.acc - b.conf : null;
      tb.appendChild(h(
        "tr",
        null,
        h("th", { scope: "row", text: rangeText }),
        h("td", { text: b.count === null ? "\u2014" : fmtInt(b.count) }),
        h("td", { text: b.acc === null ? "\u2014" : fmt4(b.acc) }),
        h("td", { text: b.conf === null ? "\u2014" : fmt4(b.conf) }),
        h("td", { text: gap === null ? "\u2014" : (gap > 0 ? "+" : "") + gap.toFixed(4) })
      ));
    });
    table.appendChild(tb);
    tableEl.appendChild(table);
  }
  function nearestPointIndex(pts, coverage) {
    let lo = 0;
    let hi = pts.length - 1;
    while (lo < hi) {
      const mid = lo + hi >> 1;
      if (pts[mid].coverage < coverage) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(pts[lo - 1].coverage - coverage) < Math.abs(pts[lo].coverage - coverage)) return lo - 1;
    return lo;
  }
  function analysisTotal() {
    const a = state.analysis;
    if (a) {
      const n = num(pick(a.raw, "n_samples", "n", "total", "count"));
      if (n !== null) return n;
    }
    return state.overview ? state.overview.n : null;
  }
  function renderRiskCoverage(container, capEl, tableEl, rc) {
    clear(container);
    clear(tableEl);
    if (!rc) {
      capEl.textContent = "";
      setChartMeta(container, capEl, false);
      renderState(container, { kind: "empty", compact: true, title: "\u672A\u63D0\u4F9B\u98CE\u9669\u2014\u8986\u76D6\u6570\u636E", message: "/api/analysis \u672A\u5305\u542B\u53EF\u8BC6\u522B\u7684 risk_coverage \u5B57\u6BB5\u3002" });
      return;
    }
    setChartMeta(container, capEl, true);
    const pts = rc.points;
    const baselineRisk = rc.baseline && rc.baseline.risk !== null ? rc.baseline.risk : rc.overallErrorRate;
    const maxRisk = Math.max.apply(null, pts.map((p) => p.risk).concat([baselineRisk === null ? 0 : baselineRisk]));
    const yMax = niceMax(maxRisk);
    const nTotal = analysisTotal();
    const W = 460;
    const H = 336;
    const x0 = 56;
    const x1 = 446;
    const yTop = 18;
    const yBot = 282;
    const sx = (v) => x0 + v * (x1 - x0);
    const sy = (v) => yBot - v / yMax * (yBot - yTop);
    const svg = s("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-labelledby": "rc-title rc-desc" });
    svg.appendChild(s("title", { id: "rc-title" }, "\u98CE\u9669\u2014\u8986\u76D6\u66F2\u7EBF"));
    svg.appendChild(s(
      "desc",
      { id: "rc-desc" },
      "\u5171 " + pts.length + " \u4E2A\u70B9\uFF1B\u8986\u76D6\u7387\u4ECE " + pts[0].coverage.toFixed(2) + " \u5230 " + pts[pts.length - 1].coverage.toFixed(2) + "\uFF0C\u98CE\u9669\u6700\u9AD8 " + maxRisk.toFixed(4) + (baselineRisk === null ? "\uFF1B\u540E\u7AEF\u672A\u63D0\u4F9B\u968F\u673A\u62D2\u7B54\u57FA\u7EBF\u3002" : "\uFF1B\u865A\u7EBF\u4E3A\u968F\u673A\u62D2\u7B54\u57FA\u7EBF " + baselineRisk.toFixed(4) + "\u3002")
    ));
    const tickCount = 4;
    for (let i = 0; i <= tickCount; i++) {
      const v = yMax / tickCount * i;
      svg.appendChild(s("line", { class: "svg-grid", x1: x0, x2: x1, y1: sy(v), y2: sy(v) }));
      svg.appendChild(s("text", { class: "svg-axis", x: x0 - 8, y: sy(v) + 4, "text-anchor": "end" }, v.toFixed(yMax < 0.1 ? 3 : 2)));
    }
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      svg.appendChild(s("line", { class: "svg-axis-line", x1: sx(v), x2: sx(v), y1: yBot, y2: yBot + 5 }));
      svg.appendChild(s("text", { class: "svg-axis", x: sx(v), y: yBot + 19, "text-anchor": "middle" }, v.toFixed(2)));
    }
    const first = pts[0];
    const last = pts[pts.length - 1];
    const linePath = pts.map((p, i) => (i === 0 ? "M" : "L") + sx(p.coverage).toFixed(2) + " " + sy(p.risk).toFixed(2)).join(" ");
    const areaPath = linePath + " L" + sx(last.coverage).toFixed(2) + " " + yBot + " L" + sx(first.coverage).toFixed(2) + " " + yBot + " Z";
    svg.appendChild(s("path", { class: "svg-area", d: areaPath }));
    if (baselineRisk !== null) {
      svg.appendChild(s("line", { class: "svg-baseline", x1: x0, x2: x1, y1: sy(baselineRisk), y2: sy(baselineRisk) }));
      svg.appendChild(s("text", {
        class: "svg-axis svg-halo",
        x: x0 + 6,
        y: sy(baselineRisk) - 6,
        "text-anchor": "start"
      }, "\u968F\u673A\u62D2\u7B54\u57FA\u7EBF " + fmtPct(baselineRisk, 2)));
    }
    svg.appendChild(s("path", { class: "svg-line", d: linePath }));
    if (pts.length <= 60) {
      pts.forEach((p) => {
        const dot = s("circle", { class: "svg-dot", cx: sx(p.coverage), cy: sy(p.risk), r: 2.4 });
        dot.appendChild(s(
          "title",
          null,
          "\u8986\u76D6\u7387 " + p.coverage.toFixed(3) + "\uFF0C\u98CE\u9669 " + p.risk.toFixed(4) + (p.kept === null ? "" : "\uFF0C\u4FDD\u7559 " + p.kept + " \u6761") + (p.threshold === null ? "" : "\uFF0C\u9608\u503C " + p.threshold)
        ));
        svg.appendChild(dot);
      });
    }
    if (last.coverage >= 0.99) {
      svg.appendChild(s("text", {
        class: "svg-axis",
        x: sx(last.coverage) - 6,
        y: sy(last.risk) - 10,
        "text-anchor": "end"
      }, "\u5168\u8986\u76D6"));
    }
    if (rc.operating) {
      const op = rc.operating;
      svg.appendChild(s("circle", { class: "svg-dot--op", cx: sx(op.coverage), cy: sy(op.risk), r: 5 }));
      svg.appendChild(s("text", {
        class: "svg-axis",
        x: sx(op.coverage) - 10,
        y: sy(op.risk) - 10,
        "text-anchor": "end"
      }, op.threshold === null ? "\u5F53\u524D\u5DE5\u4F5C\u70B9" : "\u9608\u503C " + op.threshold + "\uFF08\u53EA\u8BFB\u6807\u8BB0\uFF09"));
    }
    svg.appendChild(s("line", { class: "svg-axis-line", x1: x0, x2: x1, y1: yBot, y2: yBot }));
    svg.appendChild(s("text", { class: "svg-label", x: (x0 + x1) / 2, y: H - 12, "text-anchor": "middle" }, "\u8986\u76D6\u7387\uFF08\u4FDD\u7559\u6837\u672C\u6BD4\u4F8B\uFF09"));
    svg.appendChild(s("text", {
      class: "svg-label",
      x: 16,
      y: (yTop + yBot) / 2,
      "text-anchor": "middle",
      transform: "rotate(-90 16 " + (yTop + yBot) / 2 + ")"
    }, "\u98CE\u9669\uFF08\u9519\u8BEF\u7387\uFF09"));
    const guide = s("line", { class: "svg-guide", x1: x0, x2: x0, y1: yTop, y2: yBot, visibility: "hidden" });
    const focus = s("circle", { class: "svg-dot--focus", cx: x0, cy: yBot, r: 4.5, visibility: "hidden" });
    const overlay = s("rect", { class: "svg-hit-area", x: x0, y: yTop, width: x1 - x0, height: yBot - yTop, fill: "transparent" });
    svg.appendChild(guide);
    svg.appendChild(focus);
    svg.appendChild(overlay);
    container.appendChild(svg);
    const tip = ensureTip(container);
    const setHover = (ev) => {
      const me = ev;
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const vx = (me.clientX - rect.left) / rect.width * W;
      const cov = Math.max(0, Math.min(1, (vx - x0) / (x1 - x0)));
      const p = pts[nearestPointIndex(pts, cov)];
      const px = sx(p.coverage);
      guide.setAttribute("x1", String(px));
      guide.setAttribute("x2", String(px));
      guide.setAttribute("visibility", "visible");
      focus.setAttribute("cx", String(px));
      focus.setAttribute("cy", String(sy(p.risk)));
      focus.setAttribute("visibility", "visible");
      const keptText = p.kept !== null ? fmtInt(p.kept) + " \u6761" : nTotal !== null ? "\u2248 " + fmtInt(Math.round(p.coverage * nTotal)) + " \u6761\uFF08\u6309\u8986\u76D6\u7387\u6298\u7B97\uFF09" : "\u540E\u7AEF\u672A\u63D0\u4F9B";
      const lines = [
        "\u98CE\u9669\uFF08\u9519\u8BEF\u7387\uFF09 " + fmtPct(p.risk, 2),
        "\u4FDD\u7559\u6570 " + keptText
      ];
      if (p.rejected !== null) lines.push("\u62D2\u7B54\u6570 " + fmtInt(p.rejected) + " \u6761");
      if (p.threshold !== null) lines.push("\u7F6E\u4FE1\u5EA6\u9608\u503C " + p.threshold);
      if (baselineRisk !== null) lines.push("\u968F\u673A\u57FA\u7EBF " + fmtPct(baselineRisk, 2));
      showTip(tip, container, me.clientX, me.clientY, "\u8986\u76D6\u7387 " + fmtPct(p.coverage, 2), lines);
    };
    const clearHover = () => {
      guide.setAttribute("visibility", "hidden");
      focus.setAttribute("visibility", "hidden");
      hideTip(tip);
    };
    overlay.addEventListener("mousemove", setHover);
    overlay.addEventListener("mouseleave", clearHover);
    const opText = rc.operating ? "\u7EA2\u5708\u4E3A\u540E\u7AEF\u6807\u6CE8\u7684\u5F53\u524D\u5DE5\u4F5C\u70B9\uFF08\u8986\u76D6 " + fmtPct(rc.operating.coverage, 2) + "\u3001\u98CE\u9669 " + fmtPct(rc.operating.risk, 2) + "\uFF09\uFF0C\u4EC5\u4F5C\u4F4D\u7F6E\u6807\u8BB0\uFF0C\u754C\u9762\u4E0D\u63D0\u4F9B\u9608\u503C\u8C03\u8282\u3002" : rc.operatingProvided ? "\u540E\u7AEF\u63D0\u4F9B\u4E86 operating_point \u5B57\u6BB5\u4F46\u65E0\u6CD5\u89E3\u6790\uFF0C\u56FE\u4E2D\u4E0D\u6807\u6CE8\u5DE5\u4F5C\u70B9\u3002" : "\u540E\u7AEF\u672A\u63D0\u4F9B\u5DE5\u4F5C\u70B9\uFF08operating_point\uFF09\uFF0C\u56FE\u4E2D\u4E0D\u6807\u6CE8\u5DE5\u4F5C\u70B9\u3002";
    capEl.textContent = "\u6309\u7F6E\u4FE1\u5EA6\u4ECE\u9AD8\u5230\u4F4E\u4FDD\u7559\u6837\u672C\uFF1A\u6A2A\u8F74\u4E3A\u4FDD\u7559\u6BD4\u4F8B\uFF0C\u7EB5\u8F74\u4E3A\u4FDD\u7559\u6837\u672C\u4E2D\u7684\u9519\u8BEF\u7387\uFF0C\u66F2\u7EBF\u8D8A\u4F4E\u8D8A\u597D\uFF1B\u6D45\u8272\u9634\u5F71\u4E3A\u66F2\u7EBF\u4E0B\u9762\u79EF\u3002" + (baselineRisk !== null ? "\u865A\u7EBF\u4E3A\u968F\u673A\u62D2\u7B54\u57FA\u7EBF\uFF08" + fmtPct(baselineRisk, 2) + "\uFF09" + (rc.baseline && rc.baseline.description ? "\uFF1A" + rc.baseline.description + "\u3002" : "\uFF0C\u5373\u6574\u4F53\u9519\u8BEF\u7387\u5E38\u6570\u7EBF\u3002") : "\u540E\u7AEF\u672A\u63D0\u4F9B\u968F\u673A\u62D2\u7B54\u57FA\u7EBF\uFF0C\u56FE\u4E2D\u4E0D\u7ED8\u5236\u57FA\u7EBF\u3002") + opText + "\u60AC\u505C\u53EF\u67E5\u770B\u8BE5\u70B9\u7684\u8986\u76D6\u7387\u3001\u98CE\u9669\u4E0E\u4FDD\u7559\u6570\u3002";
    const table = h("table", { class: "minitable" });
    table.appendChild(h("thead", null, h(
      "tr",
      null,
      h("th", { scope: "col", text: "\u8986\u76D6\u7387" }),
      h("th", { scope: "col", text: "\u98CE\u9669" }),
      h("th", { scope: "col", text: "\u4FDD\u7559\u6570" }),
      h("th", { scope: "col", text: "\u62D2\u7B54\u6570" }),
      h("th", { scope: "col", text: "\u9608\u503C" })
    )));
    const tb = h("tbody");
    pts.forEach((p) => {
      tb.appendChild(h(
        "tr",
        null,
        h("th", { scope: "row", text: p.coverage.toFixed(3) }),
        h("td", { text: p.risk.toFixed(4) }),
        h("td", { text: p.kept === null ? "\u2014" : fmtInt(p.kept) }),
        h("td", { text: p.rejected === null ? "\u2014" : fmtInt(p.rejected) }),
        h("td", { text: p.threshold === null ? "\u2014" : String(p.threshold) })
      ));
    });
    table.appendChild(tb);
    tableEl.appendChild(table);
  }
  var MECH_ORDER = ["negation", "contrast", "both", "plain"];
  var MECH_LABELS = {
    negation: "\u542B\u5426\u5B9A",
    contrast: "\u542B\u8F6C\u6298",
    both: "\u5426\u5B9A + \u8F6C\u6298",
    plain: "\u65E0\u6807\u8BB0"
  };
  var LENGTH_EDGES = [0, 50, 100, 200, 400];
  var LENGTH_LABELS = ["< 50", "50\u201399", "100\u2013199", "200\u2013399", "\u2265 400"];
  function errorKindOf(row) {
    if (row.label.code === null || row.pred.code === null) return null;
    if (row.label.code === row.pred.code) return null;
    return row.label.code === 1 ? "fn" : "fp";
  }
  function mechanismOf(row) {
    const raw = row.slice ? row.slice.trim().toLowerCase() : null;
    if (raw && MECH_ORDER.indexOf(raw) >= 0) return raw;
    if (row.negation === null && row.contrast === null) return null;
    if (row.negation && row.contrast) return "both";
    if (row.negation) return "negation";
    if (row.contrast) return "contrast";
    return "plain";
  }
  function lengthBinIndex(len) {
    for (let i = LENGTH_EDGES.length - 1; i >= 0; i--) {
      if (len >= LENGTH_EDGES[i]) return i;
    }
    return 0;
  }
  function buildErrorHistogram(rows) {
    const errors = rows.filter((r) => errorKindOf(r) !== null && r.conf !== null);
    const confs = errors.map((r) => r.conf);
    const minConf = confs.length ? Math.min.apply(null, confs) : 1;
    const lo = minConf >= 0.5 ? 0.5 : 0;
    const hi = 1;
    const nBins = 10;
    const bins = [];
    for (let i = 0; i < nBins; i++) {
      bins.push({ lo: lo + (hi - lo) * i / nBins, hi: lo + (hi - lo) * (i + 1) / nBins, fn: 0, fp: 0 });
    }
    let fn = 0;
    let fp = 0;
    errors.forEach((r) => {
      const conf = r.conf;
      const idx = Math.min(nBins - 1, Math.max(0, Math.floor((conf - lo) / (hi - lo) * nBins)));
      if (errorKindOf(r) === "fn") {
        bins[idx].fn += 1;
        fn += 1;
      } else {
        bins[idx].fp += 1;
        fp += 1;
      }
    });
    return { bins, lo, hi, fn, fp };
  }
  function buildMechanismStats(rows) {
    const acc = {};
    MECH_ORDER.forEach((k) => {
      acc[k] = { n: 0, errors: 0 };
    });
    let covered = 0;
    rows.forEach((r) => {
      const key = mechanismOf(r);
      if (!key) return;
      covered += 1;
      acc[key].n += 1;
      if (errorKindOf(r) !== null) acc[key].errors += 1;
    });
    const groups = MECH_ORDER.map((key) => ({
      key,
      name: MECH_LABELS[key] || key,
      n: acc[key].n,
      errors: acc[key].errors,
      rate: acc[key].n ? acc[key].errors / acc[key].n : null
    }));
    return { groups, covered };
  }
  function buildLengthStats(rows) {
    const bins = LENGTH_EDGES.map((lo, i) => ({
      key: "len:" + i,
      label: LENGTH_LABELS[i] || String(lo),
      lo,
      hi: i + 1 < LENGTH_EDGES.length ? LENGTH_EDGES[i + 1] : null,
      n: 0,
      errors: 0,
      rate: null
    }));
    let covered = 0;
    let errors = 0;
    rows.forEach((r) => {
      if (r.reviewLength === null) return;
      const bin = bins[lengthBinIndex(r.reviewLength)];
      covered += 1;
      bin.n += 1;
      if (errorKindOf(r) !== null) {
        bin.errors += 1;
        errors += 1;
      }
    });
    bins.forEach((b) => {
      b.rate = b.n ? b.errors / b.n : null;
    });
    return { bins, overall: covered ? errors / covered : null, covered };
  }
  function renderErrorHistogram(container, capEl, tableEl, rows) {
    clear(container);
    clear(tableEl);
    const data = buildErrorHistogram(rows);
    if (!data.fn && !data.fp) {
      capEl.textContent = "";
      setChartMeta(container, capEl, false);
      renderState(container, {
        kind: "empty",
        compact: true,
        title: "\u6CA1\u6709\u53EF\u7EDF\u8BA1\u7684\u9519\u8BEF\u6837\u672C",
        message: "\u9884\u6D4B\u660E\u7EC6\u4E2D\u6CA1\u6709\u5E26\u771F\u5B9E\u6807\u7B7E\u7684\u9884\u6D4B\u9519\u8BEF\u6837\u672C\uFF0C\u6216\u6CA1\u6709\u53EF\u7528\u7684\u7F6E\u4FE1\u5EA6\u3002"
      });
      return;
    }
    setChartMeta(container, capEl, true);
    const W = 460;
    const H = 300;
    const x0 = 48;
    const x1 = 446;
    const yTop = 22;
    const yBot = 232;
    const maxCount = Math.max(1, ...data.bins.map((b) => Math.max(b.fn, b.fp)));
    const yMax = Math.max(4, Math.ceil(maxCount / 4) * 4);
    const sx = (v) => x0 + (v - data.lo) / (data.hi - data.lo) * (x1 - x0);
    const sy = (v) => yBot - v / yMax * (yBot - yTop);
    const svg = s("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-labelledby": "eh-title eh-desc" });
    svg.appendChild(s("title", { id: "eh-title" }, "FN \u4E0E FP \u7684\u7F6E\u4FE1\u5EA6\u5206\u5E03"));
    svg.appendChild(s(
      "desc",
      { id: "eh-desc" },
      "\u5171 " + (data.fn + data.fp) + " \u6761\u9519\u8BEF\uFF1AFN " + data.fn + " \u6761\uFF0CFP " + data.fp + " \u6761\uFF1B\u6A2A\u8F74\u4E3A\u9884\u6D4B\u7C7B\u522B\u7F6E\u4FE1\u5EA6\u3002"
    ));
    for (let i = 0; i <= 4; i++) {
      const v = yMax / 4 * i;
      svg.appendChild(s("line", { class: "svg-grid", x1: x0, x2: x1, y1: sy(v), y2: sy(v) }));
      svg.appendChild(s("text", { class: "svg-axis", x: x0 - 8, y: sy(v) + 4, "text-anchor": "end" }, String(Math.round(v))));
    }
    data.bins.forEach((b, i) => {
      const bx = sx(b.lo);
      const bw = sx(b.hi) - bx;
      const inner = Math.max(2, bw - 6);
      const half = inner / 2 - 1;
      const pairs = [
        { kind: "fp", count: b.fp, x: bx + 3 },
        { kind: "fn", count: b.fn, x: bx + 3 + half + 2 }
      ];
      pairs.forEach((pair) => {
        if (!pair.count) return;
        const y = sy(pair.count);
        const group = s("g");
        const rect = s("rect", {
          class: "svg-bar " + (pair.kind === "fn" ? "svg-bar--fn" : "svg-bar--fp"),
          x: pair.x,
          y,
          width: half,
          height: Math.max(0, yBot - y),
          rx: 2
        });
        const kindText = pair.kind === "fn" ? "FN\uFF08\u771F\u5B9E\u6B63\u5411 \u2192 \u9884\u6D4B\u8D1F\u5411\uFF09" : "FP\uFF08\u771F\u5B9E\u8D1F\u5411 \u2192 \u9884\u6D4B\u6B63\u5411\uFF09";
        const rangeText = b.lo.toFixed(2) + "\u2013" + b.hi.toFixed(2);
        group.appendChild(s("title", null, kindText + "\uFF0C\u7F6E\u4FE1\u5EA6 " + rangeText + "\uFF1A" + pair.count + " \u6761\u3002\u70B9\u51FB\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009\u3002"));
        group.appendChild(rect);
        const isLast = i === data.bins.length - 1;
        const lo = b.lo;
        const hi = b.hi;
        makeHit(group, {
          key: "hist:" + pair.kind + ":" + i,
          source: "FN/FP \u7F6E\u4FE1\u5EA6\u5206\u5E03",
          label: kindText + " \xB7 \u7F6E\u4FE1\u5EA6 " + rangeText,
          filters: {
            correct: "wrong",
            label: pair.kind === "fn" ? "1" : "0",
            pred: pair.kind === "fn" ? "0" : "1",
            sort: "conf_desc"
          },
          test: (row) => row.conf !== null && row.conf >= lo && (isLast ? row.conf <= hi : row.conf < hi)
        }, kindText + "\uFF0C\u7F6E\u4FE1\u5EA6 " + rangeText + "\uFF0C" + pair.count + " \u6761\uFF0C\u70B9\u51FB\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009");
        svg.appendChild(group);
      });
    });
    svg.appendChild(s("line", { class: "svg-axis-line", x1: x0, x2: x1, y1: yBot, y2: yBot }));
    data.bins.forEach((b, i) => {
      if (i % 2 !== 0) return;
      svg.appendChild(s("text", { class: "svg-axis", x: sx(b.lo), y: yBot + 18, "text-anchor": "middle" }, b.lo.toFixed(2)));
    });
    svg.appendChild(s("text", { class: "svg-axis", x: x1, y: yBot + 18, "text-anchor": "end" }, data.hi.toFixed(2)));
    svg.appendChild(s("text", { class: "svg-label", x: (x0 + x1) / 2, y: H - 12, "text-anchor": "middle" }, "\u9884\u6D4B\u7C7B\u522B\u7F6E\u4FE1\u5EA6"));
    svg.appendChild(s("text", {
      class: "svg-label",
      x: 16,
      y: (yTop + yBot) / 2,
      "text-anchor": "middle",
      transform: "rotate(-90 16 " + (yTop + yBot) / 2 + ")"
    }, "\u9519\u8BEF\u6761\u6570"));
    container.appendChild(svg);
    container.appendChild(legend([
      { cls: "swatch--fp", text: "FP\uFF08\u771F\u5B9E\u8D1F\u5411 \u2192 \u9884\u6D4B\u6B63\u5411\uFF09" },
      { cls: "swatch--fn", text: "FN\uFF08\u771F\u5B9E\u6B63\u5411 \u2192 \u9884\u6D4B\u8D1F\u5411\uFF09" }
    ]));
    capEl.textContent = "\u4EC5\u7EDF\u8BA1\u9884\u6D4B\u9519\u8BEF\u7684\u6837\u672C\uFF0C\u5171 " + fmtInt(data.fn + data.fp) + " \u6761\uFF08FN " + fmtInt(data.fn) + " \u6761\u3001FP " + fmtInt(data.fp) + " \u6761\uFF09\uFF1B\u6A2A\u8F74\u4E3A\u9884\u6D4B\u7C7B\u522B\u7F6E\u4FE1\u5EA6\uFF0C\u533A\u95F4 [" + data.lo.toFixed(2) + ", " + data.hi.toFixed(2) + "] \u7B49\u5BBD 10 \u7BB1\u3002\u70B9\u51FB\u67F1\u4F53\u53EF\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009\u5BF9\u5E94\u6837\u672C\uFF0C\u518D\u6B21\u70B9\u51FB\u53D6\u6D88\u3002";
    const table = h("table", { class: "minitable" });
    table.appendChild(h("thead", null, h(
      "tr",
      null,
      h("th", { scope: "col", text: "\u7F6E\u4FE1\u5EA6\u533A\u95F4" }),
      h("th", { scope: "col", text: "FN" }),
      h("th", { scope: "col", text: "FP" }),
      h("th", { scope: "col", text: "\u5408\u8BA1" })
    )));
    const tb = h("tbody");
    data.bins.forEach((b) => {
      tb.appendChild(h(
        "tr",
        null,
        h("th", { scope: "row", text: b.lo.toFixed(2) + "\u2013" + b.hi.toFixed(2) }),
        h("td", { text: fmtInt(b.fn) }),
        h("td", { text: fmtInt(b.fp) }),
        h("td", { text: fmtInt(b.fn + b.fp) })
      ));
    });
    table.appendChild(tb);
    tableEl.appendChild(table);
  }
  function renderMechanismGroups(container, capEl, tableEl, rows) {
    clear(container);
    clear(tableEl);
    const data = buildMechanismStats(rows);
    if (!data.covered) {
      capEl.textContent = "";
      setChartMeta(container, capEl, false);
      renderState(container, {
        kind: "empty",
        compact: true,
        title: "\u672A\u63D0\u4F9B\u8BED\u8A00\u673A\u5236\u5206\u7EC4",
        message: "\u9884\u6D4B\u660E\u7EC6\u672A\u5305\u542B slice\u3001negation \u6216 contrast \u5B57\u6BB5\uFF0C\u65E0\u6CD5\u6309\u8BED\u8A00\u673A\u5236\u5206\u7EC4\u3002"
      });
      return;
    }
    setChartMeta(container, capEl, true);
    const W = 460;
    const labelX = 96;
    const barX0 = 106;
    const barX1 = 300;
    const numX = 448;
    const rowH = 46;
    const top = 30;
    const H = top + rowH * data.groups.length + 30;
    const maxErrors = Math.max(1, ...data.groups.map((g) => g.errors));
    const svg = s("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-labelledby": "mech-title mech-desc" });
    svg.appendChild(s("title", { id: "mech-title" }, "\u8BED\u8A00\u673A\u5236\u5206\u7EC4\u7684\u9519\u8BEF\u6570\u4E0E\u9519\u8BEF\u7387"));
    svg.appendChild(s(
      "desc",
      { id: "mech-desc" },
      data.groups.map((g) => g.name + " " + g.errors + "/" + g.n).join("\uFF1B") + "\u3002"
    ));
    data.groups.forEach((g, i) => {
      const y = top + i * rowH;
      const group = s("g");
      const rateText = g.rate === null ? "\u2014" : fmtPct(g.rate, 1);
      group.appendChild(s(
        "title",
        null,
        g.name + "\uFF1A\u6837\u672C " + g.n + " \u6761\uFF0C\u9519\u8BEF " + g.errors + " \u6761\uFF0C\u9519\u8BEF\u7387 " + rateText + "\u3002\u70B9\u51FB\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009\u3002"
      ));
      group.appendChild(s("text", { class: "svg-label", x: labelX, y: y + 24, "text-anchor": "end" }, g.name));
      group.appendChild(s("rect", { class: "svg-bar--track", x: barX0, y: y + 10, width: barX1 - barX0, height: 18, rx: 3 }));
      if (g.errors > 0) {
        group.appendChild(s("rect", {
          class: "svg-bar svg-bar--err",
          x: barX0,
          y: y + 10,
          width: Math.max(2, (barX1 - barX0) * g.errors / maxErrors),
          height: 18,
          rx: 3
        }));
      }
      group.appendChild(s(
        "text",
        { class: "svg-num", x: numX, y: y + 24, "text-anchor": "end" },
        g.n ? g.errors + " / " + g.n + " \xB7 " + rateText : "\u65E0\u6837\u672C"
      ));
      const key = g.key;
      makeHit(group, {
        key: "mech:" + key,
        source: "\u8BED\u8A00\u673A\u5236\u5206\u7EC4",
        label: g.name + "\uFF08" + g.errors + " / " + g.n + " \u6761\u9519\u8BEF\uFF09",
        filters: { sort: "error_first" },
        test: (row) => mechanismOf(row) === key
      }, g.name + "\uFF1A\u6837\u672C " + g.n + " \u6761\uFF0C\u9519\u8BEF " + g.errors + " \u6761\uFF0C\u70B9\u51FB\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009");
      svg.appendChild(group);
    });
    svg.appendChild(s("text", { class: "svg-axis", x: barX0, y: H - 12 }, "\u6A2A\u6761\u957F\u5EA6 = \u9519\u8BEF\u6761\u6570\uFF08\u6700\u591A " + fmtInt(maxErrors) + " \u6761\uFF09\uFF1B\u53F3\u4FA7\u4E3A \u9519\u8BEF\u6570 / \u6837\u672C\u6570 \xB7 \u9519\u8BEF\u7387"));
    container.appendChild(svg);
    capEl.textContent = "\u6309\u8BED\u8A00\u673A\u5236\u5206\u7EC4\u7EDF\u8BA1\u9884\u6D4B\u660E\u7EC6\uFF1A\u6A2A\u6761\u4E3A\u9519\u8BEF\u6761\u6570\uFF0C\u53F3\u4FA7\u4E3A\u9519\u8BEF\u6570 / \u6837\u672C\u6570\u4E0E\u9519\u8BEF\u7387\u3002\u5206\u7EC4\u6807\u8BB0\u6765\u81EA\u540E\u7AEF\u89C4\u5219\u5019\u9009\uFF08slice / negation / contrast\uFF09\uFF0C\u4EC5\u7528\u4E8E\u5B9A\u4F4D\u590D\u67E5\u5BF9\u8C61\u3002\u70B9\u51FB\u4EFB\u4E00\u5206\u7EC4\u53EF\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009\u3002";
    const table = h("table", { class: "minitable" });
    table.appendChild(h("thead", null, h(
      "tr",
      null,
      h("th", { scope: "col", text: "\u5206\u7EC4" }),
      h("th", { scope: "col", text: "\u6837\u672C\u6570" }),
      h("th", { scope: "col", text: "\u9519\u8BEF\u6570" }),
      h("th", { scope: "col", text: "\u9519\u8BEF\u7387" })
    )));
    const tb = h("tbody");
    data.groups.forEach((g) => {
      tb.appendChild(h(
        "tr",
        null,
        h("th", { scope: "row", text: g.name }),
        h("td", { text: fmtInt(g.n) }),
        h("td", { text: fmtInt(g.errors) }),
        h("td", { text: g.rate === null ? "\u2014" : fmt4(g.rate) })
      ));
    });
    table.appendChild(tb);
    tableEl.appendChild(table);
  }
  function renderLengthBins(container, capEl, tableEl, rows) {
    clear(container);
    clear(tableEl);
    const data = buildLengthStats(rows);
    if (!data.covered) {
      capEl.textContent = "";
      setChartMeta(container, capEl, false);
      renderState(container, {
        kind: "empty",
        compact: true,
        title: "\u6CA1\u6709\u53EF\u7528\u7684\u8BC4\u8BBA\u957F\u5EA6",
        message: "\u9884\u6D4B\u660E\u7EC6\u672A\u5305\u542B review_length \u5B57\u6BB5\uFF0C\u4E14\u8BC4\u8BBA\u6587\u672C\u4E3A\u7A7A\u3002"
      });
      return;
    }
    setChartMeta(container, capEl, true);
    const W = 460;
    const H = 300;
    const x0 = 52;
    const x1 = 446;
    const yTop = 26;
    const yBot = 216;
    const maxRate = Math.max.apply(null, data.bins.map((b) => b.rate === null ? 0 : b.rate).concat([data.overall === null ? 0 : data.overall]));
    const yMax = niceMax(maxRate);
    const sy = (v) => yBot - v / yMax * (yBot - yTop);
    const band = (x1 - x0) / data.bins.length;
    const barW = Math.min(46, band - 22);
    const svg = s("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-labelledby": "len-title len-desc" });
    svg.appendChild(s("title", { id: "len-title" }, "\u8BC4\u8BBA\u957F\u5EA6\u5206\u7BB1\u7684\u9519\u8BEF\u7387"));
    svg.appendChild(s(
      "desc",
      { id: "len-desc" },
      data.bins.map((b) => b.label + " \u5B57\u7B26\uFF1A" + (b.rate === null ? "\u65E0\u6837\u672C" : fmtPct(b.rate, 1))).join("\uFF1B") + "\u3002"
    ));
    for (let i = 0; i <= 4; i++) {
      const v = yMax / 4 * i;
      svg.appendChild(s("line", { class: "svg-grid", x1: x0, x2: x1, y1: sy(v), y2: sy(v) }));
      svg.appendChild(s("text", { class: "svg-axis", x: x0 - 8, y: sy(v) + 4, "text-anchor": "end" }, fmtPct(v, 0)));
    }
    if (data.overall !== null) {
      svg.appendChild(s("line", { class: "svg-baseline", x1: x0, x2: x1, y1: sy(data.overall), y2: sy(data.overall) }));
      svg.appendChild(s("text", {
        class: "svg-axis svg-halo",
        x: x1 - 4,
        y: sy(data.overall) - 6,
        "text-anchor": "end"
      }, "\u6574\u4F53\u9519\u8BEF\u7387 " + fmtPct(data.overall, 2)));
    }
    data.bins.forEach((b, i) => {
      const cx = x0 + band * i + band / 2;
      const group = s("g");
      const rateText = b.rate === null ? "\u65E0\u6837\u672C" : fmtPct(b.rate, 1);
      group.appendChild(s(
        "title",
        null,
        "\u8BC4\u8BBA\u957F\u5EA6 " + b.label + " \u5B57\u7B26\uFF1A\u6837\u672C " + b.n + " \u6761\uFF0C\u9519\u8BEF " + b.errors + " \u6761\uFF0C\u9519\u8BEF\u7387 " + rateText + "\u3002\u70B9\u51FB\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009\u3002"
      ));
      if (b.rate !== null) {
        const y = sy(b.rate);
        group.appendChild(s("rect", {
          class: "svg-bar svg-bar--err",
          x: cx - barW / 2,
          y,
          width: barW,
          height: Math.max(0, yBot - y),
          rx: 2
        }));
        group.appendChild(s("text", { class: "svg-num", x: cx, y: y - 6, "text-anchor": "middle" }, rateText));
      } else {
        group.appendChild(s("text", { class: "svg-axis", x: cx, y: yBot - 6, "text-anchor": "middle" }, "\u65E0\u6837\u672C"));
      }
      group.appendChild(s("text", { class: "svg-axis", x: cx, y: yBot + 18, "text-anchor": "middle" }, b.label));
      group.appendChild(s("text", { class: "svg-axis", x: cx, y: yBot + 34, "text-anchor": "middle" }, "n=" + fmtInt(b.n)));
      const lo = b.lo;
      const hi = b.hi;
      makeHit(group, {
        key: b.key,
        source: "\u8BC4\u8BBA\u957F\u5EA6\u5206\u7BB1",
        label: b.label + " \u5B57\u7B26\uFF08" + b.errors + " / " + b.n + " \u6761\u9519\u8BEF\uFF09",
        filters: { sort: "error_first" },
        test: (row) => row.reviewLength !== null && row.reviewLength >= lo && (hi === null || row.reviewLength < hi)
      }, "\u8BC4\u8BBA\u957F\u5EA6 " + b.label + " \u5B57\u7B26\uFF1A\u6837\u672C " + b.n + " \u6761\uFF0C\u9519\u8BEF " + b.errors + " \u6761\uFF0C\u70B9\u51FB\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009");
      svg.appendChild(group);
    });
    svg.appendChild(s("line", { class: "svg-axis-line", x1: x0, x2: x1, y1: yBot, y2: yBot }));
    svg.appendChild(s("text", { class: "svg-label", x: (x0 + x1) / 2, y: H - 10, "text-anchor": "middle" }, "\u8BC4\u8BBA\u957F\u5EA6\uFF08\u5B57\u7B26\uFF09"));
    svg.appendChild(s("text", {
      class: "svg-label",
      x: 16,
      y: (yTop + yBot) / 2,
      "text-anchor": "middle",
      transform: "rotate(-90 16 " + (yTop + yBot) / 2 + ")"
    }, "\u9519\u8BEF\u7387"));
    container.appendChild(svg);
    capEl.textContent = "\u6309\u8BC4\u8BBA\u957F\u5EA6\uFF08\u5B57\u7B26\u6570\uFF0C\u540E\u7AEF review_length\uFF0C\u7F3A\u5931\u65F6\u6309\u8BC4\u8BBA\u6587\u672C\u957F\u5EA6\u8BA1\u7B97\uFF09\u5206\u7BB1\u7EDF\u8BA1\u9519\u8BEF\u7387\uFF1B\u865A\u7EBF\u4E3A\u540C\u4E00\u6279\u6837\u672C\u7684\u6574\u4F53\u9519\u8BEF\u7387" + (data.overall === null ? "" : "\uFF08" + fmtPct(data.overall, 2) + "\uFF09") + "\u3002\u70B9\u51FB\u4EFB\u4E00\u5206\u7BB1\u53EF\u5728\u9884\u6D4B\u660E\u7EC6\u4E2D\u7B5B\u9009\u8BE5\u957F\u5EA6\u533A\u95F4\u7684\u6837\u672C\u3002";
    const table = h("table", { class: "minitable" });
    table.appendChild(h("thead", null, h(
      "tr",
      null,
      h("th", { scope: "col", text: "\u957F\u5EA6\u533A\u95F4\uFF08\u5B57\u7B26\uFF09" }),
      h("th", { scope: "col", text: "\u6837\u672C\u6570" }),
      h("th", { scope: "col", text: "\u9519\u8BEF\u6570" }),
      h("th", { scope: "col", text: "\u9519\u8BEF\u7387" })
    )));
    const tb = h("tbody");
    data.bins.forEach((b) => {
      tb.appendChild(h(
        "tr",
        null,
        h("th", { scope: "row", text: b.label }),
        h("td", { text: fmtInt(b.n) }),
        h("td", { text: fmtInt(b.errors) }),
        h("td", { text: b.rate === null ? "\u2014" : fmt4(b.rate) })
      ));
    });
    table.appendChild(tb);
    tableEl.appendChild(table);
  }
  function renderErrorCharts() {
    const busyBox = $("#analysis-busy");
    if (state.busy) {
      state.pendingRender = true;
      if (busyBox) busyBox.hidden = false;
      return;
    }
    const targets = [$("#chart-errhist"), $("#chart-mech"), $("#chart-length")];
    const caps = [$("#cap-errhist"), $("#cap-mech"), $("#cap-length")];
    const tables = [$("#table-errhist"), $("#table-mech"), $("#table-length")];
    const p = state.predictions;
    if (p.error) {
      caps.forEach((c, i) => {
        c.textContent = "";
        setChartMeta(targets[i], c, false);
      });
      tables.forEach((t) => clear(t));
      targets.forEach((box) => renderState(box, {
        kind: "error",
        compact: true,
        title: "\u9884\u6D4B\u660E\u7EC6\u52A0\u8F7D\u5931\u8D25",
        message: p.error ? p.error.message : "",
        retry: () => {
          void loadPredictions().then(renderErrorCharts);
        }
      }));
      refreshExportButtons();
      return;
    }
    if (!p.loaded) {
      targets.forEach((box, i) => {
        setChartMeta(box, caps[i], false);
        renderState(box, { kind: "loading" });
      });
      tables.forEach((t) => clear(t));
      refreshExportButtons();
      return;
    }
    if (!p.rows.length) {
      caps.forEach((c, i) => {
        c.textContent = "";
        setChartMeta(targets[i], c, false);
      });
      tables.forEach((t) => clear(t));
      targets.forEach((box) => renderState(box, {
        kind: "empty",
        compact: true,
        title: "\u6CA1\u6709\u9884\u6D4B\u660E\u7EC6",
        message: "\u540E\u7AEF\u8FD4\u56DE\u4E86\u7A7A\u5217\u8868\uFF0C\u65E0\u6CD5\u7EDF\u8BA1\u9519\u8BEF\u5206\u5E03\u3002"
      }));
      refreshExportButtons();
      return;
    }
    renderErrorHistogram(targets[0], caps[0], tables[0], p.rows);
    renderMechanismGroups(targets[1], caps[1], tables[1], p.rows);
    renderLengthBins(targets[2], caps[2], tables[2], p.rows);
    refreshExportButtons();
  }
  function renderSlices(a) {
    const body = $("#slices-body");
    const note = $("#slices-note");
    clear(body);
    note.textContent = a.slicesNote || "\u5207\u7247\u7531\u540E\u7AEF\u89C4\u5219\u7ED9\u51FA\uFF0C\u4EC5\u7528\u4E8E\u540C\u4E00\u6A21\u578B\u6539\u52A8\u524D\u540E\u7684\u76F8\u5BF9\u6BD4\u8F83\uFF1B\u6837\u672C\u4E0D\u8DB3\u7684\u5207\u7247\u5DF2\u5728\u8868\u4E2D\u6807\u6CE8\u3002";
    if (!a.slices.length) {
      renderState(body, { kind: "empty", compact: true, title: "\u672A\u63D0\u4F9B\u5207\u7247\u5206\u6790", message: "/api/analysis \u672A\u5305\u542B slices \u5B57\u6BB5\u3002" });
      return;
    }
    const wrap = h("div", { class: "slices__table" });
    const table = h("table");
    table.appendChild(h("thead", null, h(
      "tr",
      null,
      h("th", { scope: "col", text: "\u5207\u7247" }),
      h("th", { scope: "col", text: "\u6837\u672C\u6570" }),
      h("th", { scope: "col", text: "Accuracy" }),
      h("th", { scope: "col", text: "Macro-F1" }),
      h("th", { scope: "col", text: "\u8D1F\u7C7B\u53EC\u56DE" }),
      h("th", { scope: "col", text: "\u6B63\u7C7B\u53EC\u56DE" }),
      h("th", { scope: "col", text: "ECE" }),
      h("th", { scope: "col", text: "\u9519\u8BEF\u6570" }),
      h("th", { scope: "col", text: "\u8BF4\u660E" })
    )));
    const tb = h("tbody");
    a.slices.forEach((sl) => {
      const classes = [];
      if (sl.rawName === "overall") classes.push("is-reference");
      if (sl.sufficient === false) classes.push("is-insufficient");
      const tr = h("tr", { class: classes.join(" ") });
      tr.appendChild(h(
        "th",
        { scope: "row" },
        h("span", { text: sl.name }),
        sl.sufficient === false ? h("span", { class: "chip chip--warn", text: "\u6837\u672C\u4E0D\u8DB3", style: "margin-left:.5em" }) : null
      ));
      tr.appendChild(h("td", { text: fmtInt(sl.n) }));
      tr.appendChild(h("td", { text: fmt4(sl.accuracy) }));
      tr.appendChild(h("td", { text: fmt4(sl.macroF1) }));
      tr.appendChild(h("td", { text: fmt4(sl.negRecall) }));
      tr.appendChild(h("td", { text: fmt4(sl.posRecall) }));
      tr.appendChild(h("td", { text: fmt4(sl.ece) }));
      tr.appendChild(h("td", { text: fmtInt(sl.errors) }));
      tr.appendChild(h("td", { class: "notes-cell", text: sl.notes.join("\uFF1B") }));
      tb.appendChild(tr);
    });
    table.appendChild(tb);
    wrap.appendChild(table);
    body.appendChild(wrap);
  }
  function renderAnalysis() {
    const busyBox = $("#analysis-busy");
    if (state.busy) {
      state.pendingRender = true;
      busyBox.hidden = false;
      return;
    }
    busyBox.hidden = true;
    const targets = [
      $("#chart-confusion"),
      $("#chart-reliability"),
      $("#chart-risk")
    ];
    const caps = [$("#cap-confusion"), $("#cap-reliability"), $("#cap-risk")];
    const tables = [$("#table-confusion"), $("#table-reliability"), $("#table-risk")];
    if (state.analysisError) {
      caps.forEach((c, i) => {
        c.textContent = "";
        setChartMeta(targets[i], c, false);
      });
      tables.forEach((t) => clear(t));
      targets.forEach((box) => renderState(box, {
        kind: "error",
        compact: true,
        title: "\u5206\u6790\u6570\u636E\u52A0\u8F7D\u5931\u8D25",
        message: state.analysisError ? state.analysisError.message : "",
        retry: loadAnalysis
      }));
      renderState($("#slices-body"), {
        kind: "error",
        compact: true,
        title: "\u5207\u7247\u5206\u6790\u4E0D\u53EF\u7528",
        message: state.analysisError ? state.analysisError.message : "",
        retry: loadAnalysis
      });
      renderErrorCharts();
      return;
    }
    if (!state.analysis) {
      targets.forEach((box, i) => {
        setChartMeta(box, caps[i], false);
        renderState(box, { kind: "loading" });
      });
      renderState($("#slices-body"), { kind: "loading" });
      renderErrorCharts();
      return;
    }
    const a = state.analysis;
    renderConfusion(targets[0], caps[0], tables[0], a.confusion);
    renderReliability(targets[1], caps[1], tables[1], a.reliability);
    renderRiskCoverage(targets[2], caps[2], tables[2], a.riskCoverage);
    renderSlices(a);
    renderErrorCharts();
    refreshExportButtons();
  }
  function renderOod() {
    const stateBox = $("#ood-state");
    const body = $("#ood-body");
    if (busyGuard(stateBox)) {
      body.hidden = true;
      return;
    }
    if (state.analysisError) {
      body.hidden = true;
      renderState(stateBox, {
        kind: "error",
        title: "\u57DF\u5916\u8BCA\u65AD\u6570\u636E\u52A0\u8F7D\u5931\u8D25",
        message: state.analysisError.message,
        retry: loadAnalysis
      });
      return;
    }
    if (!state.analysis) {
      body.hidden = true;
      renderState(stateBox, { kind: "loading" });
      return;
    }
    const analysis = state.analysis;
    const ext = analysis.externalDiagnostic;
    let entries = analysis.ood;
    if (ext) {
      if (ext.exists === false) {
        body.hidden = true;
        clear(body);
        renderState(stateBox, {
          kind: "empty",
          title: "\u6CA1\u6709\u57DF\u5916\u8BCA\u65AD\u6570\u636E",
          message: (ext.note ? ext.note + " " : "") + "\u540E\u7AEF\u62A5\u544A external_diagnostic.exists=false\uFF0Ctransfer_summary \u4E0D\u5B58\u5728\u3002",
          detail: ext.source ? "\u6765\u6E90\u8DEF\u5F84\uFF1A" + ext.source : "",
          retry: loadAnalysis
        });
        return;
      }
      if (!ext.summary) {
        body.hidden = true;
        clear(body);
        renderState(stateBox, {
          kind: "empty",
          title: "\u57DF\u5916\u8BCA\u65AD\u6CA1\u6709\u53EF\u5C55\u793A\u7684\u6570\u636E",
          message: ext.exists === true ? "\u540E\u7AEF\u62A5\u544A external_diagnostic.exists=true\uFF0C\u4F46 summary \u7F3A\u5931\u6216\u4E0D\u662F\u5BF9\u8C61\u3002" : "external_diagnostic \u672A\u63D0\u4F9B\u53EF\u8BC6\u522B\u7684 summary \u5BF9\u8C61\u3002",
          detail: ext.source ? "\u6765\u6E90\u8DEF\u5F84\uFF1A" + ext.source : "",
          retry: loadAnalysis
        });
        return;
      }
      entries = normalizeExternalSummary(ext.summary);
    }
    if (!entries.length) {
      body.hidden = true;
      renderState(stateBox, {
        kind: "empty",
        title: "\u6CA1\u6709\u57DF\u5916\u8BCA\u65AD\u6570\u636E",
        message: ext ? "/api/analysis \u7684 external_diagnostic.summary \u6CA1\u6709\u53EF\u8BC6\u522B\u7684\u6307\u6807\u6761\u76EE\u3002" : "/api/analysis \u672A\u5305\u542B ood\uFF08\u6216\u540C\u7C7B\uFF09\u5B57\u6BB5\u3002",
        retry: loadAnalysis
      });
      return;
    }
    clear(stateBox);
    if (ext && (ext.note || ext.source)) {
      const meta = h("div", { style: "margin-bottom: var(--sp-4)" });
      if (ext.note) meta.appendChild(h("p", { class: "card__hint", text: ext.note }));
      if (ext.source) meta.appendChild(h("p", { class: "card__hint mono", text: "\u6765\u6E90\uFF1A" + ext.source }));
      stateBox.appendChild(meta);
    }
    clear(body);
    body.hidden = false;
    entries.forEach((entry) => {
      const card = h("article", { class: "card ood-card" });
      const head = h("div", { class: "ood-card__head" });
      head.appendChild(h("h3", { class: "ood-card__name", text: entry.name }));
      head.appendChild(h("span", { class: "chip chip--warn", text: "\u4EC5\u4F5C\u8BCA\u65AD" }));
      card.appendChild(head);
      if (entry.source) card.appendChild(h("p", { class: "card__hint mono", text: entry.source }));
      const metricDefs = [
        ["\u6837\u672C\u6570", entry.metrics.n === null ? null : fmtInt(entry.metrics.n)],
        ["Accuracy", entry.metrics.accuracy === null ? null : fmt4(entry.metrics.accuracy)],
        ["Macro-F1", entry.metrics.macroF1 === null ? null : fmt4(entry.metrics.macroF1)],
        ["\u8D1F\u7C7B\u53EC\u56DE", entry.metrics.negRecall === null ? null : fmt4(entry.metrics.negRecall)],
        ["\u6B63\u7C7B\u53EC\u56DE", entry.metrics.posRecall === null ? null : fmt4(entry.metrics.posRecall)],
        ["ECE", entry.metrics.ece === null ? null : fmt4(entry.metrics.ece)],
        ["\u9519\u8BEF\u6570", entry.metrics.errors === null ? null : fmtInt(entry.metrics.errors)]
      ].filter((pair) => pair[1] !== null);
      if (metricDefs.length) {
        const grid = h("div", { class: "ood-card__metrics" });
        metricDefs.forEach((pair) => {
          grid.appendChild(h(
            "div",
            null,
            h("p", { class: "ood-metric__label", text: pair[0] }),
            h("p", { class: "ood-metric__value", text: pair[1] })
          ));
        });
        card.appendChild(grid);
      } else {
        card.appendChild(h("p", { class: "card__hint", text: "\u8BE5\u6761\u76EE\u672A\u63D0\u4F9B\u53EF\u5C55\u793A\u7684\u6307\u6807\u5B57\u6BB5\u3002" }));
      }
      if (entry.notes.length) {
        const ul = h("ul", { class: "ood-card__notes" });
        entry.notes.forEach((n) => ul.appendChild(h("li", { text: n })));
        card.appendChild(ul);
      }
      if (entry.reference) {
        const ref = entry.reference;
        const parts = [];
        const rn = num(pick(ref, "n_samples", "num_samples", "n"));
        const racc = num(pick(ref, "accuracy", "acc"));
        const rf1 = num(pick(ref, "macro_f1", "macroF1"));
        if (rn !== null) parts.push(fmtInt(rn) + " \u6761");
        if (racc !== null) parts.push("Accuracy " + fmt4(racc));
        if (rf1 !== null) parts.push("Macro-F1 " + fmt4(rf1));
        card.appendChild(h(
          "p",
          { class: "ood-reference" },
          h("strong", { text: "\u53C2\u8003\uFF08\u5185\u90E8\u7559\u51FA\u96C6\uFF0C\u4E0D\u53C2\u4E0E\u8BCA\u65AD\u7ED3\u8BBA\uFF09\uFF1A" }),
          parts.length ? parts.join(" \xB7 ") : "\u540E\u7AEF\u63D0\u4F9B\u4E86\u53C2\u8003\u5BF9\u8C61\uFF0C\u4F46\u672A\u5305\u542B\u53EF\u8BC6\u522B\u5B57\u6BB5\u3002"
        ));
      }
      if (entry.rows.length) {
        const wrap = h("div", { class: "ood-rows" });
        const table = h("table", { class: "minitable" });
        table.appendChild(h("thead", null, h(
          "tr",
          null,
          h("th", { scope: "col", text: "ID" }),
          h("th", { scope: "col", text: "\u771F\u5B9E" }),
          h("th", { scope: "col", text: "\u9884\u6D4B" }),
          h("th", { scope: "col", text: "\u7F6E\u4FE1\u5EA6" })
        )));
        const tb = h("tbody");
        entry.rows.slice(0, 12).forEach((row) => {
          if (!isObj(row)) return;
          tb.appendChild(h(
            "tr",
            null,
            h("th", { scope: "row", text: str(pick(row, "id", "sample_id")) || "\u2014" }),
            h("td", { text: normalizeLabel(pick(row, "label", "true_label")).text }),
            h("td", { text: normalizeLabel(pick(row, "prediction", "pred_label")).text }),
            h("td", { text: fmt4(num(pick(row, "confidence", "conf"))) })
          ));
        });
        table.appendChild(tb);
        wrap.appendChild(table);
        card.appendChild(wrap);
        if (entry.rows.length > 12) {
          card.appendChild(h("p", { class: "card__hint", text: "\u4EC5\u5C55\u793A\u524D 12 \u6761\uFF0C\u5171 " + fmtInt(entry.rows.length) + " \u6761\u3002" }));
        }
      }
      body.appendChild(card);
    });
  }
  async function loadAnalysis() {
    setEndpointStatus("analysis", "loading");
    state.analysisError = null;
    try {
      state.analysis = parseAnalysis(await request(API.analysis));
      if (!state.analysis) throw new Error("\u5206\u6790\u63A5\u53E3\u8FD4\u56DE\u7684\u5185\u5BB9\u65E0\u6CD5\u89E3\u6790\u3002");
      setEndpointStatus("analysis", "ok");
    } catch (err) {
      const e = asError(err);
      state.analysis = null;
      state.analysisError = e;
      setEndpointStatus("analysis", "error", e.message);
    }
    renderAnalysis();
    renderOod();
  }

  // src/provenance.ts
  function parseProvenance(raw) {
    const root = unwrap(raw);
    if (!isObj(root)) return null;
    return {
      raw: root,
      model: firstObj(root, ["model", "model_info", "model_meta"]),
      data: firstObj(root, ["data", "dataset", "data_info", "data_lineage"]),
      config: firstObj(root, ["config", "configuration", "run_config", "settings"]),
      environment: firstObj(root, ["environment", "env", "runtime"]),
      decisions: pick(root, "decisions", "decision_log", "experiments", "experiment_decisions", "decision_records")
    };
  }
  function renderProvenance() {
    const stateBox = $("#prov-state");
    const body = $("#prov-body");
    const rawBox = $("#prov-raw");
    if (busyGuard(stateBox)) {
      body.hidden = true;
      rawBox.hidden = true;
      return;
    }
    if (state.provenanceError) {
      body.hidden = true;
      rawBox.hidden = true;
      renderState(stateBox, {
        kind: "error",
        title: "\u8840\u7F18\u6570\u636E\u52A0\u8F7D\u5931\u8D25",
        message: state.provenanceError.message,
        retry: loadProvenance
      });
      return;
    }
    if (!state.provenance) {
      body.hidden = true;
      rawBox.hidden = true;
      renderState(stateBox, { kind: "loading" });
      return;
    }
    const p = state.provenance;
    clear(stateBox);
    clear(body);
    body.hidden = false;
    const cards = [];
    const modelCard = h("section", { class: "card prov-card" });
    modelCard.appendChild(h("h3", { class: "card__title", text: "\u6A21\u578B" }));
    if (p.model) {
      const dl = h("dl", { class: "kv kv--compact" });
      appendKv(dl, "\u6A21\u578B", str(pick(p.model, "model_id", "id", "name", "model")));
      appendKv(dl, "revision", str(pick(p.model, "revision", "commit", "sha")), "is-mono");
      const frozen = toBool(pick(p.model, "encoder_frozen", "frozen", "is_frozen"));
      if (frozen !== null) {
        dl.appendChild(h("dt", { text: "\u7F16\u7801\u5668\u51BB\u7ED3" }));
        dl.appendChild(h("dd", null, h("span", { class: "chip " + (frozen ? "chip--ok" : "chip--warn"), text: frozen ? "\u662F" : "\u5426" })));
      }
      const frozenParams = num(pick(p.model, "frozen_params", "frozen_parameters"));
      const trainable = num(pick(p.model, "trainable_params", "trainable_parameters"));
      appendKv(dl, "\u51BB\u7ED3\u53C2\u6570\u91CF", frozenParams === null ? null : fmtInt(frozenParams), "is-num");
      appendKv(dl, "\u53EF\u8BAD\u7EC3\u53C2\u6570\u91CF", trainable === null ? null : fmtInt(trainable), "is-num");
      appendKv(dl, "\u51B3\u7B56\u5934", str(pick(p.model, "head", "head_path")));
      appendKv(dl, "\u7F16\u7801\u5668\u6307\u7EB9", str(pick(p.model, "encoder_fingerprint", "fingerprint")), "is-mono");
      appendKv(dl, "\u7CBE\u5EA6", str(pick(p.model, "precision", "dtype")));
      appendKv(dl, "\u8BBE\u5907", str(pick(p.model, "device")));
      const skip = /* @__PURE__ */ new Set([
        "model_id",
        "id",
        "name",
        "model",
        "revision",
        "commit",
        "sha",
        "encoder_frozen",
        "frozen",
        "is_frozen",
        "frozen_params",
        "frozen_parameters",
        "trainable_params",
        "trainable_parameters",
        "head",
        "head_path",
        "encoder_fingerprint",
        "fingerprint",
        "precision",
        "dtype",
        "device"
      ]);
      for (const key of Object.keys(p.model)) {
        if (skip.has(key)) continue;
        const value = p.model[key];
        if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
          appendKv(
            dl,
            fieldLabel(key),
            typeof value === "boolean" ? value ? "\u662F" : "\u5426" : value,
            typeof value === "number" ? "is-num" : looksMono(value) ? "is-mono" : ""
          );
        }
      }
      modelCard.appendChild(dl);
    } else {
      modelCard.appendChild(h("p", { class: "card__hint", text: "\u540E\u7AEF\u672A\u63D0\u4F9B model \u5B57\u6BB5\u3002" }));
    }
    cards.push(modelCard);
    const dataCard = h("section", { class: "card prov-card" });
    dataCard.appendChild(h("h3", { class: "card__title", text: "\u6570\u636E" }));
    if (p.data) {
      const dl = h("dl", { class: "kv kv--compact" });
      appendKv(dl, "\u6570\u636E\u6765\u6E90", str(pick(p.data, "source", "path", "csv", "file")), "is-mono");
      appendKv(dl, "\u6E90\u6587\u4EF6 SHA-256", str(pick(p.data, "source_sha256", "sha256", "hash")), "is-mono");
      appendKv(dl, "\u603B\u884C\u6570", num(pick(p.data, "total_rows", "rows", "n_rows")) === null ? null : fmtInt(num(pick(p.data, "total_rows", "rows", "n_rows"))), "is-num");
      appendKv(dl, "\u968F\u673A\u79CD\u5B50", num(pick(p.data, "seed")), "is-num");
      dataCard.appendChild(dl);
      const splits = pick(p.data, "splits", "split_sizes");
      if (isObj(splits)) {
        const table = h("table", { class: "minitable", style: "margin-top:.8rem" });
        table.appendChild(h("thead", null, h(
          "tr",
          null,
          h("th", { scope: "col", text: "\u5212\u5206" }),
          h("th", { scope: "col", text: "\u884C\u6570" }),
          h("th", { scope: "col", text: "\u6B63\u4F8B" }),
          h("th", { scope: "col", text: "\u8D1F\u4F8B" })
        )));
        const tb = h("tbody");
        for (const key of Object.keys(splits)) {
          const v = splits[key];
          const row = isObj(v) ? v : { rows: v };
          tb.appendChild(h(
            "tr",
            null,
            h("th", { scope: "row", text: splitLabel(key) || key }),
            h("td", { text: fmtInt(num(pick(row, "rows", "n", "count"))) }),
            h("td", { text: fmtInt(num(pick(row, "positive", "pos", "n_positive"))) }),
            h("td", { text: fmtInt(num(pick(row, "negative", "neg", "n_negative"))) })
          ));
        }
        table.appendChild(tb);
        dataCard.appendChild(table);
      }
      const checks = pick(p.data, "checks", "audit_checks");
      if (isObj(checks)) {
        const dl2 = h("dl", { class: "kv kv--compact", style: "margin-top:.8rem" });
        for (const key of Object.keys(checks)) {
          const value = toBool(checks[key]);
          dl2.appendChild(h("dt", { text: key }));
          dl2.appendChild(h("dd", null, h("span", {
            class: "chip " + (value === true ? "chip--ok" : value === false ? "chip--err" : "chip--muted"),
            text: value === true ? "\u901A\u8FC7" : value === false ? "\u672A\u901A\u8FC7" : String(checks[key])
          })));
        }
        dataCard.appendChild(dl2);
      }
    } else {
      dataCard.appendChild(h("p", { class: "card__hint", text: "\u540E\u7AEF\u672A\u63D0\u4F9B data \u5B57\u6BB5\u3002" }));
    }
    cards.push(dataCard);
    const configCard = h("section", { class: "card prov-card" });
    configCard.appendChild(h("h3", { class: "card__title", text: "\u8FD0\u884C\u914D\u7F6E" }));
    if (p.config) configCard.appendChild(kvFromObject(p.config, 0));
    else configCard.appendChild(h("p", { class: "card__hint", text: "\u540E\u7AEF\u672A\u63D0\u4F9B config \u5B57\u6BB5\u3002" }));
    cards.push(configCard);
    if (p.environment) {
      const envCard = h("section", { class: "card prov-card" });
      envCard.appendChild(h("h3", { class: "card__title", text: "\u8FD0\u884C\u73AF\u5883" }));
      envCard.appendChild(kvFromObject(p.environment, 0));
      cards.push(envCard);
    }
    const decisionCard = h("section", { class: "card prov-card prov-card--wide" });
    decisionCard.appendChild(h("h3", { class: "card__title", text: "\u5B9E\u9A8C\u51B3\u7B56\u8BB0\u5F55" }));
    const decisions = p.decisions;
    if (Array.isArray(decisions) && decisions.length) {
      const list = h("div", { class: "decisions" });
      decisions.forEach((item) => {
        if (typeof item === "string") {
          list.appendChild(h("div", { class: "decision" }, h("p", { class: "decision__title", text: item })));
          return;
        }
        if (!isObj(item)) return;
        const box = h("div", { class: "decision" });
        const title = str(pick(item, "title", "name", "attempt", "experiment", "change"));
        if (title) box.appendChild(h("p", { class: "decision__title", text: title }));
        const meta = h("div", { class: "decision__meta" });
        const pairs = [
          ["\u505A\u6CD5", str(pick(item, "method", "approach", "change", "description", "what"))],
          ["\u7ED3\u679C", str(pick(item, "result", "outcome", "evidence", "metrics"))],
          ["\u7ED3\u8BBA", str(pick(item, "conclusion", "decision", "verdict", "status"))],
          ["\u8BC1\u636E", str(pick(item, "evidence_path", "path", "report", "branch"))]
        ];
        pairs.forEach((pair) => {
          if (!pair[1]) return;
          meta.appendChild(h("p", null, h("b", { text: pair[0] }), pair[1]));
        });
        if (meta.childNodes.length) box.appendChild(meta);
        if (!title && !meta.childNodes.length) box.appendChild(kvFromObject(item, 1));
        list.appendChild(box);
      });
      decisionCard.appendChild(list);
    } else if (isObj(decisions) && Object.keys(decisions).length) {
      decisionCard.appendChild(kvFromObject(decisions, 0));
    } else {
      decisionCard.appendChild(h("p", { class: "card__hint", text: "\u540E\u7AEF\u672A\u63D0\u4F9B\u5B9E\u9A8C\u51B3\u7B56\u8BB0\u5F55\uFF08decisions \u5B57\u6BB5\uFF09\u3002" }));
    }
    cards.push(decisionCard);
    cards.forEach((card) => body.appendChild(card));
    rawBox.hidden = false;
    const rawBody = $("#prov-raw-body");
    clear(rawBody);
    const tree = h("div", { class: "tree rawjson__tree" });
    tree.appendChild(kvFromObject(p.raw, 0));
    rawBody.appendChild(tree);
  }
  async function loadProvenance() {
    setEndpointStatus("provenance", "loading");
    state.provenanceError = null;
    try {
      state.provenance = parseProvenance(await request(API.provenance));
      if (!state.provenance) throw new Error("\u8840\u7F18\u63A5\u53E3\u8FD4\u56DE\u7684\u5185\u5BB9\u65E0\u6CD5\u89E3\u6790\u3002");
      setEndpointStatus("provenance", "ok");
    } catch (err) {
      const e = asError(err);
      state.provenance = null;
      state.provenanceError = e;
      setEndpointStatus("provenance", "error", e.message);
    }
    renderProvenance();
  }

  // src/run-panel.ts
  function inspectCsv(text) {
    const rows = parseCSV(text).filter((r) => r.some((c) => c.trim() !== ""));
    if (!rows.length) {
      return { header: [], n: 0, issues: [{ level: "fatal", text: "\u6587\u4EF6\u4E3A\u7A7A\uFF0C\u672A\u627E\u5230\u4EFB\u4F55\u5185\u5BB9\u3002" }], fatal: true };
    }
    const header = rows[0].map((c) => c.trim());
    const lower = header.map((c) => c.toLowerCase());
    const idIdx = lower.indexOf("id");
    const reviewIdx = lower.indexOf("review");
    const dataRows = rows.slice(1);
    const issues = [];
    if (idIdx < 0 || reviewIdx < 0) {
      issues.push({ level: "fatal", text: "\u8868\u5934\u5FC5\u987B\u5305\u542B id \u4E0E review \u4E24\u5217\uFF1B\u5F53\u524D\u8868\u5934\uFF1A" + (header.join(" , ") || "\uFF08\u7A7A\uFF09") });
    }
    if (!dataRows.length) issues.push({ level: "fatal", text: "\u6CA1\u6709\u6570\u636E\u884C\u3002" });
    if (idIdx >= 0 && reviewIdx >= 0) {
      const seen = /* @__PURE__ */ new Set();
      let dup = 0;
      let emptyReviews = 0;
      dataRows.forEach((r) => {
        const id = (r[idIdx] || "").trim();
        if (seen.has(id)) dup += 1;
        else seen.add(id);
        if (!(r[reviewIdx] || "").trim()) emptyReviews += 1;
      });
      if (dup) issues.push({ level: "warn", text: "\u68C0\u6D4B\u5230 " + dup + " \u4E2A\u91CD\u590D id\uFF0C\u670D\u52A1\u7AEF\u4F1A\u6309\u683C\u5F0F\u9519\u8BEF\u5904\u7406\u3002" });
      if (emptyReviews) issues.push({ level: "warn", text: "\u6709 " + emptyReviews + " \u6761\u8BC4\u8BBA\u4E3A\u7A7A\uFF0C\u5C06\u6309\u7A7A\u8BC4\u8BBA\u56DE\u9000\u5904\u7406\u3002" });
    }
    if (text.indexOf("\uFFFD") >= 0) issues.push({ level: "warn", text: "\u6587\u4EF6\u4F3C\u4E4E\u4E0D\u662F UTF-8 \u7F16\u7801\uFF0C\u53EF\u80FD\u5BFC\u81F4\u89E3\u6790\u5931\u8D25\u3002" });
    if (!issues.length) issues.push({ level: "ok", text: dataRows.length + " \u6761\u8BB0\u5F55\uFF0C\u5217\u540D\u4E0E\u683C\u5F0F\u7B26\u5408\u8981\u6C42\u3002" });
    return { header, n: dataRows.length, issues, fatal: issues.some((i) => i.level === "fatal") };
  }
  function renderFileCard() {
    const card = $("#file-card");
    const f = state.run.file;
    clear(card);
    if (!f) {
      card.hidden = true;
      return;
    }
    card.hidden = false;
    card.appendChild(h("p", { class: "filecard__name", text: f.name }));
    const dl = h("dl", { class: "kv kv--compact", style: "margin-top:.5rem" });
    appendKv(dl, "\u5927\u5C0F", fmtBytes(f.size), "is-num");
    appendKv(dl, "\u8BB0\u5F55\u6570", f.info ? fmtInt(f.info.n) : "\u2014", "is-num");
    appendKv(dl, "\u8868\u5934", f.info && f.info.header.length ? f.info.header.join(" , ") : "\u2014", "is-mono");
    appendKv(dl, "SHA-256\uFF08\u6D4F\u89C8\u5668\u8BA1\u7B97\uFF09", f.sha256 || "\u5F53\u524D\u73AF\u5883\u4E0D\u652F\u6301\u8BA1\u7B97", "is-mono");
    card.appendChild(dl);
    if (f.info && f.info.issues.length) {
      const ul = h("ul", { class: "filecard__issues" });
      const LEVEL_TEXT = { fatal: "\u9519\u8BEF", warn: "\u6CE8\u610F", ok: "\u901A\u8FC7" };
      const LEVEL_CHIP = { fatal: "chip--err", warn: "chip--warn", ok: "chip--ok" };
      f.info.issues.forEach((issue) => {
        const li = h("li", { class: "is-" + issue.level });
        li.appendChild(h("span", {
          class: "chip " + (LEVEL_CHIP[issue.level] || "chip--muted"),
          text: LEVEL_TEXT[issue.level] || "\u63D0\u793A"
        }));
        li.appendChild(h("span", { text: issue.text }));
        ul.appendChild(li);
      });
      card.appendChild(ul);
    }
  }
  function updateRunControls() {
    const r = state.run;
    const f = r.file;
    const startBtn = $("#run-start");
    const formal = r.mode === "formal";
    startBtn.textContent = r.phase === "submitting" ? "\u63D0\u4EA4\u4E2D\u2026" : r.active ? "\u8FD0\u884C\u4E2D\u2026" : formal ? "\u7533\u8BF7\u6B63\u5F0F\u8FD0\u884C" : "\u5F00\u59CB\u6F14\u7EC3\u8FD0\u884C";
    const canStart = !r.active && !!f && !!f.text && !(f.info && f.info.fatal);
    startBtn.disabled = !canStart;
    $("#file-input").disabled = r.active;
    $("#pick-file").disabled = r.active;
    $$('input[name="mode"]').forEach((radio) => {
      radio.disabled = r.active;
    });
    $("#dropzone").classList.toggle("is-disabled", r.active);
    $("#run-lock-note").hidden = !r.active;
    $("#reload-all").disabled = r.active;
    const historyBtn = $("#run-history-refresh");
    if (historyBtn) historyBtn.disabled = r.active;
    $("#analysis-busy").hidden = !r.active;
    document.body.setAttribute("data-busy", r.active ? "true" : "false");
    const hint = $("#run-hint");
    if (r.active) hint.textContent = "\u4EFB\u52A1\u8FDB\u884C\u4E2D\uFF0C\u5B8C\u6210\u540E\u53EF\u518D\u6B21\u53D1\u8D77\u65B0\u7684\u8FD0\u884C\u3002";
    else if (!f) hint.textContent = "\u5148\u9009\u62E9\u8F93\u5165\u6587\u4EF6\uFF0C\u518D\u542F\u52A8\u8FD0\u884C\u3002";
    else if (f.info && f.info.fatal) hint.textContent = "\u8F93\u5165\u6587\u4EF6\u672A\u901A\u8FC7\u683C\u5F0F\u68C0\u67E5\uFF0C\u65E0\u6CD5\u63D0\u4EA4\u3002";
    else hint.textContent = formal ? "\u6B63\u5F0F\u8FD0\u884C\u4F1A\u5728\u63D0\u4EA4\u524D\u518D\u6B21\u786E\u8BA4\u3002" : "\u6F14\u7EC3\u8FD0\u884C\u4E0D\u4F1A\u5F71\u54CD\u6B63\u5F0F\u4EA7\u7269\u3002";
  }
  function renderRunStatus() {
    const box = $("#run-status");
    clear(box);
    const r = state.run;
    const pillClass = r.phase === "success" ? "pill--ok" : r.phase === "failed" || r.phase === "cancelled" ? "pill--err" : r.phase === "running" || r.phase === "queued" || r.phase === "submitting" ? "pill--run" : "pill--idle";
    box.appendChild(h("span", { class: "pill " + pillClass, text: STATUS_TEXT[r.phase] || STATUS_TEXT.unknown }));
    if (r.phase === "idle" && !r.runId) {
      box.appendChild(h("p", { class: "runstatus__msg", text: "\u6682\u65E0\u8FD0\u884C\u3002\u9009\u62E9\u8F93\u5165\u5E76\u542F\u52A8\u540E\uFF0C\u8FD9\u91CC\u663E\u793A\u4EFB\u52A1\u72B6\u6001\u3001\u5B9E\u6D4B\u8BA1\u65F6\u4E0E\u4EA7\u7269\u4E0B\u8F7D\u3002" }));
    }
    if (r.runId) {
      box.appendChild(h("p", { class: "runstatus__msg mono", text: "run_id\uFF1A" + r.runId }));
    }
    if (r.message) box.appendChild(h("p", { class: "runstatus__msg", text: r.message }));
    if (r.active) {
      box.appendChild(h("div", { class: "progress", role: "presentation" }, h("span", { class: "progress__bar" })));
      box.appendChild(h("p", { class: "runstatus__elapsed", id: "run-elapsed", text: elapsedText() }));
    }
    if (r.errorLog) {
      box.appendChild(h("pre", { class: "errorlog", text: r.errorLog }));
    }
  }
  function elapsedText() {
    if (!state.run.startedAt) return "";
    return "\u6D4F\u89C8\u5668\u5DF2\u7B49\u5F85 " + fmtDuration(Date.now() - state.run.startedAt) + "\uFF08\u4EC5\u72B6\u6001\u5C55\u793A\uFF0C\u4E0D\u662F\u6A21\u578B\u8017\u65F6\uFF09";
  }
  function startElapsed() {
    stopElapsed();
    state.run.elapsedTimer = window.setInterval(() => {
      const el = $("#run-elapsed");
      if (el) el.textContent = elapsedText();
    }, 1e3);
  }
  function stopElapsed() {
    if (state.run.elapsedTimer !== null) {
      window.clearInterval(state.run.elapsedTimer);
      state.run.elapsedTimer = null;
    }
  }
  function downloadUrl(runId, kind) {
    return API.runs + "/" + encodeURIComponent(runId) + "/download?kind=" + encodeURIComponent(kind);
  }
  function normalizeStatus(detail) {
    const rawValue = pick(detail, "status", "state", "phase", "run_status");
    const raw = str(rawValue);
    const key = raw ? raw.trim().toLowerCase() : "";
    const mapped = Object.prototype.hasOwnProperty.call(STATUS_MAP, key) ? STATUS_MAP[key] : null;
    return {
      raw,
      state: mapped || "unknown",
      terminal: mapped === "success" || mapped === "failed" || mapped === "cancelled"
    };
  }
  function workerCandidates(detail) {
    const out = [];
    const summaryObj = isObj(detail.summary) ? detail.summary : null;
    const worker = summaryObj && isObj(summaryObj.worker) ? summaryObj.worker : null;
    if (worker) {
      const workerTiming = isObj(worker.timing) ? worker.timing : null;
      const workerSummary = isObj(worker.summary) ? worker.summary : null;
      const metaContent = workerSummary && isObj(workerSummary.meta_content) ? workerSummary.meta_content : null;
      const serviceStartup = isObj(worker.service_startup) ? worker.service_startup : null;
      if (workerTiming) out.push(workerTiming);
      if (metaContent) out.push(metaContent);
      if (serviceStartup) out.push(serviceStartup);
      if (workerSummary) out.push(workerSummary);
      out.push(worker);
    }
    for (const key of ["timing", "timings", "metrics", "meta", "metadata", "result"]) {
      const obj = isObj(detail[key]) ? detail[key] : null;
      if (obj) out.push(obj);
    }
    out.push(detail);
    return out;
  }
  function pickChain(candidates, keys) {
    for (const c of candidates) {
      const value = pick(c, ...keys);
      if (value !== void 0 && value !== null) return value;
    }
    return void 0;
  }
  function numChain(candidates, keys) {
    for (const c of candidates) {
      const value = num(pick(c, ...keys));
      if (value !== null) return value;
    }
    return null;
  }
  function strChain(candidates, keys) {
    for (const c of candidates) {
      const value = str(pick(c, ...keys));
      if (value !== null) return value;
    }
    return null;
  }
  function extractTiming(detail) {
    const candidates = workerCandidates(detail);
    const reusedRaw = pickChain(candidates, ["model_reused", "reused", "model_cached"]);
    return {
      wallSec: numChain(candidates, ["total_wall_sec", "wall_sec", "elapsed_sec", "run_sec", "total_sec", "duration_sec"]),
      validationSec: numChain(candidates, ["format_validation_sec", "format_validation_seconds", "validation_sec"]),
      inferenceSec: numChain(candidates, ["inference_sec", "inference_seconds"]),
      avgMs: numChain(candidates, ["avg_inference_ms", "mean_inference_ms", "avg_ms", "mean_ms"]),
      medianMs: numChain(candidates, ["median_inference_ms", "median_ms", "p50_ms"]),
      p95Ms: numChain(candidates, ["p95_inference_ms", "p95_ms", "p95"]),
      modelLoadSec: numChain(candidates, ["model_load_sec", "load_sec", "load_seconds"]),
      serviceStartSec: numChain(candidates, ["service_start_sec", "service_startup_sec", "startup_total_sec", "startup_sec", "service_start_seconds"]),
      modelReused: toBool(reusedRaw),
      batchSize: numChain(candidates, ["batch_size", "batch"]),
      device: strChain(candidates, ["device"]),
      precision: strChain(candidates, ["precision", "dtype"])
    };
  }
  function extractSummary(detail) {
    const candidates = workerCandidates(detail);
    const artifactsChain = [];
    const summaryObj = isObj(detail.summary) ? detail.summary : null;
    const worker = summaryObj && isObj(summaryObj.worker) ? summaryObj.worker : null;
    if (worker && isObj(worker.paths)) artifactsChain.push(worker.paths);
    const legacyArtifacts = firstObj(detail, ["artifacts", "files", "paths", "outputs"]);
    if (legacyArtifacts) artifactsChain.push(legacyArtifacts);
    return {
      n: numChain(candidates, ["num_samples", "n_samples", "rows", "count", "n"]),
      pos: numChain(candidates, ["positive", "n_positive", "pred_positive", "positive_count"]),
      neg: numChain(candidates, ["negative", "n_negative", "pred_negative", "negative_count"]),
      fallback: numChain(candidates, ["empty_review_fallback_count", "empty_fallback_count"]),
      topic: numChain(candidates, ["topic"]),
      csvPath: strChain(artifactsChain, ["csv", "output", "predictions", "output_csv"]) || strChain(candidates, ["output_csv", "csv", "predictions_csv", "output"]),
      metaPath: strChain(artifactsChain, ["meta", "meta_json"]) || strChain(candidates, ["meta_json", "meta_path"]),
      inputPath: strChain(artifactsChain, ["input", "input_csv"]) || strChain(candidates, ["input_csv", "input_path"]),
      runDir: strChain(artifactsChain, ["run_dir", "dir", "directory"]) || strChain(candidates, ["run_dir", "dir", "directory"])
    };
  }
  function statsFromCsv(rows) {
    if (rows.length < 2) return null;
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const iId = header.indexOf("id");
    const iPred = header.indexOf("pred_label");
    const iConf = header.indexOf("confidence");
    const iLat = header.indexOf("latency_ms");
    const data = rows.slice(1);
    const preds = data.map((r) => normalizeLabel(iPred >= 0 ? r[iPred] : null));
    const confs = data.map((r) => num(iConf >= 0 ? r[iConf] : null)).filter((v) => v !== null);
    const lats = data.map((r) => num(iLat >= 0 ? r[iLat] : null)).filter((v) => v !== null);
    const sorted = lats.slice().sort((a, b) => a - b);
    const pickIdx = (q) => Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
    const sum = (arr) => arr.reduce((acc, v) => acc + v, 0);
    const preview = data.slice(0, 10).map((r) => ({
      id: iId >= 0 ? r[iId] : "",
      pred: normalizeLabel(iPred >= 0 ? r[iPred] : null),
      conf: num(iConf >= 0 ? r[iConf] : null),
      lat: num(iLat >= 0 ? r[iLat] : null)
    }));
    return {
      n: data.length,
      pos: preds.filter((p) => p.code === 1).length,
      neg: preds.filter((p) => p.code === 0).length,
      unknown: preds.filter((p) => p.code === null).length,
      confMin: confs.length ? Math.min.apply(null, confs) : null,
      confMax: confs.length ? Math.max.apply(null, confs) : null,
      confMean: confs.length ? sum(confs) / confs.length : null,
      latMean: lats.length ? sum(lats) / lats.length : null,
      latMedian: sorted.length ? sorted[pickIdx(0.5)] : null,
      latP95: sorted.length ? sorted[pickIdx(0.95)] : null,
      latMax: sorted.length ? sorted[sorted.length - 1] : null,
      preview
    };
  }
  function renderRunResult() {
    const box = $("#run-result");
    clear(box);
    const r = state.run;
    if (!r.result || r.phase !== "success" || !r.runId) return;
    const detail = r.result;
    const timing = extractTiming(detail);
    const summary = extractSummary(detail);
    const timingBlock = h("div", { class: "resultblock" });
    timingBlock.appendChild(h("p", { class: "resultblock__title", text: "\u5B9E\u6D4B\u8BA1\u65F6\uFF08worker \u62A5\u544A\uFF09" }));
    const tdl = h("dl", { class: "kv kv--compact" });
    appendKv(tdl, "\u8FD0\u884C\u5899\u949F\u8017\u65F6", timing.wallSec === null ? null : fmtSec(timing.wallSec), "is-num");
    appendKv(tdl, "\u683C\u5F0F\u6821\u9A8C\u8017\u65F6", timing.validationSec === null ? null : fmtSec(timing.validationSec), "is-num");
    appendKv(tdl, "\u7EAF\u63A8\u7406\u8017\u65F6", timing.inferenceSec === null ? null : fmtSec(timing.inferenceSec), "is-num");
    appendKv(tdl, "\u5E73\u5747\u5355\u6761", timing.avgMs === null ? null : fmtMs(timing.avgMs) + " ms", "is-num");
    appendKv(tdl, "\u4E2D\u4F4D\u5355\u6761", timing.medianMs === null ? null : fmtMs(timing.medianMs) + " ms", "is-num");
    appendKv(tdl, "P95 \u5355\u6761", timing.p95Ms === null ? null : fmtMs(timing.p95Ms) + " ms", "is-num");
    appendKv(tdl, "\u6A21\u578B\u52A0\u8F7D\u8017\u65F6", timing.modelLoadSec === null ? null : fmtSec(timing.modelLoadSec), "is-num");
    appendKv(tdl, "\u670D\u52A1\u542F\u52A8\u8017\u65F6", timing.serviceStartSec === null ? null : fmtSec(timing.serviceStartSec), "is-num");
    if (timing.modelReused === null) {
      appendKv(tdl, "\u6A21\u578B\u590D\u7528", "\u540E\u7AEF\u672A\u63D0\u4F9B model_reused");
    } else {
      tdl.appendChild(h("dt", { text: "\u6A21\u578B\u590D\u7528" }));
      tdl.appendChild(h("dd", null, h("span", {
        class: "chip " + (timing.modelReused ? "chip--ok" : "chip--muted"),
        text: timing.modelReused ? "\u662F\uFF08\u5E38\u9A7B\u670D\u52A1\u5DF2\u52A0\u8F7D\u6A21\u578B\uFF09" : "\u5426\uFF08\u672C\u6B21\u8FD0\u884C\u91CD\u65B0\u52A0\u8F7D\uFF09"
      })));
    }
    appendKv(tdl, "\u6279\u5927\u5C0F", timing.batchSize, "is-num");
    appendKv(tdl, "\u8BBE\u5907", timing.device);
    appendKv(tdl, "\u7CBE\u5EA6", timing.precision);
    timingBlock.appendChild(tdl);
    if (timing.modelReused === true && (timing.modelLoadSec === null || timing.modelLoadSec === 0)) {
      timingBlock.appendChild(h("p", { class: "hint", text: "\u672C\u6B21\u8FD0\u884C\u590D\u7528\u5E38\u9A7B\u670D\u52A1\u5DF2\u52A0\u8F7D\u7684\u6A21\u578B\uFF0C\u56E0\u6B64\u6CA1\u6709\u65B0\u7684\u6A21\u578B\u52A0\u8F7D\u8017\u65F6\uFF1B\u670D\u52A1\u542F\u52A8\u8017\u65F6\u5355\u72EC\u8BB0\u5F55\u3002" }));
    }
    box.appendChild(timingBlock);
    const summaryBlock = h("div", { class: "resultblock" });
    summaryBlock.appendChild(h("p", { class: "resultblock__title", text: "\u7ED3\u679C\u6458\u8981" }));
    const sdl = h("dl", { class: "kv kv--compact" });
    appendKv(sdl, "\u8BB0\u5F55\u6570", summary.n === null ? null : fmtInt(summary.n), "is-num");
    appendKv(sdl, "\u9884\u6D4B\u4E3A\u6B63\u5411", summary.pos === null ? null : fmtInt(summary.pos), "is-num");
    appendKv(sdl, "\u9884\u6D4B\u4E3A\u8D1F\u5411", summary.neg === null ? null : fmtInt(summary.neg), "is-num");
    appendKv(sdl, "\u7A7A\u8BC4\u8BBA\u56DE\u9000", summary.fallback === null ? null : fmtInt(summary.fallback), "is-num");
    appendKv(sdl, "\u8FD0\u884C\u76EE\u5F55", summary.runDir, "is-mono");
    appendKv(sdl, "\u4EA7\u7269 CSV", summary.csvPath, "is-mono");
    appendKv(sdl, "\u4EA7\u7269 meta", summary.metaPath, "is-mono");
    appendKv(sdl, "\u8F93\u5165\u526F\u672C", summary.inputPath, "is-mono");
    summaryBlock.appendChild(sdl);
    box.appendChild(summaryBlock);
    if (r.csvStats) {
      const st = r.csvStats;
      const csvBlock = h("div", { class: "resultblock" });
      csvBlock.appendChild(h("p", { class: "resultblock__title", text: "\u7531\u4EA7\u7269 CSV \u8BA1\u7B97\uFF08latency_ms \u5B9E\u6D4B\u5217\uFF09" }));
      const cdl = h("dl", { class: "kv kv--compact" });
      appendKv(cdl, "\u884C\u6570", fmtInt(st.n), "is-num");
      appendKv(cdl, "\u6B63\u5411 / \u8D1F\u5411", st.pos + " / " + st.neg, "is-num");
      appendKv(cdl, "\u7F6E\u4FE1\u5EA6\u8303\u56F4", st.confMin === null ? null : fmt4(st.confMin) + " \u2013 " + fmt4(st.confMax), "is-num");
      appendKv(cdl, "\u7F6E\u4FE1\u5EA6\u5747\u503C", st.confMean === null ? null : fmt4(st.confMean), "is-num");
      appendKv(cdl, "\u5355\u6761\u5747\u503C", st.latMean === null ? null : fmtMs(st.latMean) + " ms", "is-num");
      appendKv(cdl, "\u5355\u6761\u4E2D\u4F4D", st.latMedian === null ? null : fmtMs(st.latMedian) + " ms", "is-num");
      appendKv(cdl, "\u5355\u6761 P95\uFF08\u6700\u8FD1\u79E9\uFF09", st.latP95 === null ? null : fmtMs(st.latP95) + " ms", "is-num");
      csvBlock.appendChild(cdl);
      box.appendChild(csvBlock);
    } else if (r.csvError) {
      box.appendChild(h("p", { class: "hint", text: "\u672A\u80FD\u8BFB\u53D6\u4EA7\u7269 CSV \u8FDB\u884C\u7EDF\u8BA1\uFF1A" + r.csvError }));
    }
    const dlBlock = h("div", { class: "resultblock" });
    dlBlock.appendChild(h("p", { class: "resultblock__title", text: "\u4E0B\u8F7D\u4EA7\u7269" }));
    const links = h("div", { class: "downloads" });
    for (const pair of [["csv", "\u9884\u6D4B\u7ED3\u679C CSV"], ["meta", "meta.json"], ["input", "\u8F93\u5165\u526F\u672C"]]) {
      links.appendChild(h("a", {
        href: downloadUrl(r.runId, pair[0]),
        download: "",
        text: pair[1]
      }));
    }
    dlBlock.appendChild(links);
    box.appendChild(dlBlock);
    if (r.csvStats && r.csvStats.preview.length) {
      const details = h("details", { class: "datatable" });
      details.appendChild(h("summary", { text: "\u67E5\u770B\u524D " + r.csvStats.preview.length + " \u884C" }));
      const wrap = h("div", { class: "preview" });
      const table = h("table");
      table.appendChild(h("thead", null, h(
        "tr",
        null,
        h("th", { scope: "col", text: "id" }),
        h("th", { scope: "col", text: "pred_label" }),
        h("th", { scope: "col", text: "confidence" }),
        h("th", { scope: "col", text: "latency_ms" })
      )));
      const tb = h("tbody");
      r.csvStats.preview.forEach((row) => {
        tb.appendChild(h(
          "tr",
          null,
          h("th", { scope: "row", text: row.id || "\u2014" }),
          h("td", { text: row.pred.text }),
          h("td", { text: row.conf === null ? "\u2014" : fmt4(row.conf) }),
          h("td", { text: row.lat === null ? "\u2014" : fmtMs(row.lat) })
        ));
      });
      table.appendChild(tb);
      wrap.appendChild(table);
      details.appendChild(wrap);
      box.appendChild(details);
    }
    if (r.metaJson) {
      const details = h("details", { class: "datatable" });
      details.appendChild(h("summary", { text: "\u67E5\u770B meta.json \u539F\u59CB\u5B57\u6BB5" }));
      details.appendChild(kvFromObject(r.metaJson, 0));
      box.appendChild(details);
    }
  }
  function persistRunId(runId) {
    try {
      window.sessionStorage.setItem(RUN_KEY, runId);
    } catch {
    }
  }
  function clearPersistedRun() {
    try {
      window.sessionStorage.removeItem(RUN_KEY);
    } catch {
    }
  }
  function restoreRunId() {
    try {
      return window.sessionStorage.getItem(RUN_KEY);
    } catch {
      return null;
    }
  }
  function resumeRun(runId) {
    const r = state.run;
    r.active = true;
    r.runId = runId;
    r.phase = "running";
    r.startedAt = Date.now();
    r.pollStartedAt = Date.now();
    r.message = "\u68C0\u6D4B\u5230\u672A\u5B8C\u6210\u7684\u4EFB\u52A1\uFF0C\u6B63\u5728\u6062\u590D\u72B6\u6001\u67E5\u8BE2\u3002";
    setBusy(true);
    startElapsed();
    renderRunStatus();
    schedulePoll(POLL_FIRST_MS);
  }
  function confirmFormal(file) {
    return new Promise((resolve) => {
      const dlg = $("#confirm-dialog");
      const body = $("#confirm-body");
      const check = $("#confirm-check");
      const okBtn = $("#confirm-ok");
      const cancelBtn = $("#confirm-cancel");
      clear(body);
      body.appendChild(h("p", { text: "\u63D0\u4EA4\u540E\u7531\u672C\u673A\u5E38\u9A7B\u63A8\u7406\u670D\u52A1\u79BB\u7EBF\u9884\u6D4B\u3002\u540C\u4E00\u65F6\u95F4\u53EA\u5141\u8BB8\u4E00\u4E2A\u4EFB\u52A1\uFF0C\u8FD0\u884C\u671F\u95F4\u4E0D\u53EF\u91CD\u590D\u542F\u52A8\u3002" }));
      const dl = h("dl", { class: "kv kv--compact" });
      appendKv(dl, "\u6587\u4EF6\u540D", file.name);
      appendKv(dl, "\u8BB0\u5F55\u6570", file.info ? fmtInt(file.info.n) : "\u2014", "is-num");
      appendKv(dl, "\u6587\u4EF6\u5927\u5C0F", fmtBytes(file.size), "is-num");
      appendKv(dl, "SHA-256\uFF08\u6D4F\u89C8\u5668\u8BA1\u7B97\uFF09", file.sha256 || "\u5F53\u524D\u73AF\u5883\u4E0D\u652F\u6301\u8BA1\u7B97", "is-mono");
      appendKv(dl, "\u8FD0\u884C\u65B9\u5F0F", "\u6B63\u5F0F\u8FD0\u884C");
      body.appendChild(dl);
      check.checked = false;
      okBtn.disabled = true;
      let settled = false;
      const finish = (value) => {
        if (settled) return;
        settled = true;
        check.removeEventListener("change", onCheck);
        okBtn.removeEventListener("click", onOk);
        cancelBtn.removeEventListener("click", onCancel);
        dlg.removeEventListener("close", onClose);
        closeDialog(dlg);
        resolve(value);
      };
      const onCheck = () => {
        okBtn.disabled = !check.checked;
      };
      const onOk = () => finish(true);
      const onCancel = () => finish(false);
      const onClose = () => finish(false);
      check.addEventListener("change", onCheck);
      okBtn.addEventListener("click", onOk);
      cancelBtn.addEventListener("click", onCancel);
      dlg.addEventListener("close", onClose);
      openDialog(dlg);
      check.focus();
    });
  }
  async function startRun() {
    const r = state.run;
    if (r.active) return;
    const file = r.file;
    if (!file || !file.text || file.info && file.info.fatal) return;
    if (r.mode === "formal") {
      const confirmed = await confirmFormal(file);
      if (!confirmed) return;
    }
    r.active = true;
    r.phase = "submitting";
    r.runId = null;
    r.result = null;
    r.csvStats = null;
    r.csvError = "";
    r.metaJson = null;
    r.errorLog = "";
    r.message = "\u6B63\u5728\u63D0\u4EA4\u8F93\u5165\u2026";
    setBusy(true);
    renderRunStatus();
    try {
      const data = await request(API.runs, {
        method: "POST",
        body: { filename: file.name, content: file.text, mode: r.mode },
        timeout: POST_TIMEOUT_MS
      });
      const runId = str(pick(isObj(data) ? data : {}, "run_id", "id", "runId", "run"));
      if (!runId) throw new Error("\u540E\u7AEF\u672A\u8FD4\u56DE run_id\uFF0C\u65E0\u6CD5\u8DDF\u8E2A\u4EFB\u52A1\u72B6\u6001\u3002");
      r.runId = runId;
      r.phase = "queued";
      r.startedAt = Date.now();
      r.pollStartedAt = Date.now();
      r.pollErrors = 0;
      r.message = "\u5DF2\u63D0\u4EA4\uFF0C\u7B49\u5F85\u63A8\u7406\u670D\u52A1\u5904\u7406\u3002";
      persistRunId(runId);
      startElapsed();
      updateRunControls();
      renderRunStatus();
      schedulePoll(POLL_FIRST_MS);
    } catch (err) {
      const e = asError(err);
      r.active = false;
      r.phase = "failed";
      r.message = e.status === 409 || e.status === 423 ? "\u63A8\u7406\u670D\u52A1\u5DF2\u6709\u4EFB\u52A1\u5728\u8FD0\u884C\uFF0C\u8BF7\u7B49\u5F85\u5176\u5B8C\u6210\u540E\u518D\u8BD5\u3002" : "\u63D0\u4EA4\u5931\u8D25\uFF1A" + e.message;
      r.errorLog = e.payload ? JSON.stringify(e.payload, null, 2) : "";
      setBusy(false);
      renderRunStatus();
    }
  }
  function schedulePoll(delay) {
    if (state.run.pollTimer !== null) window.clearTimeout(state.run.pollTimer);
    state.run.pollTimer = window.setTimeout(pollOnce, delay);
  }
  async function pollOnce() {
    const r = state.run;
    if (!r.active || !r.runId) return;
    if (Date.now() - r.pollStartedAt > POLL_LIMIT_MS) {
      r.message = "\u5DF2\u8F6E\u8BE2\u8F83\u957F\u65F6\u95F4\u4ECD\u672A\u7ED3\u675F\u3002\u53EF\u70B9\u51FB\u300C\u7EE7\u7EED\u67E5\u8BE2\u300D\u624B\u52A8\u5237\u65B0\u72B6\u6001\u3002";
      renderRunStatus();
      const box = $("#run-status");
      box.appendChild(h("button", {
        class: "btn btn--ghost btn--sm",
        type: "button",
        text: "\u7EE7\u7EED\u67E5\u8BE2",
        onClick: () => {
          r.pollStartedAt = Date.now();
          r.pollErrors = 0;
          schedulePoll(200);
        }
      }));
      return;
    }
    let data;
    try {
      data = await request(API.runs + "/" + encodeURIComponent(r.runId), { timeout: 15e3 });
      r.pollErrors = 0;
    } catch (err) {
      const e = asError(err);
      r.pollErrors += 1;
      if (e.status === 404) {
        finishRun("failed", "\u8FD0\u884C\u8BB0\u5F55\u4E0D\u5B58\u5728\uFF08\u670D\u52A1\u53EF\u80FD\u5DF2\u91CD\u542F\uFF09\u3002", "");
        clearPersistedRun();
        return;
      }
      r.message = "\u67E5\u8BE2\u72B6\u6001\u5931\u8D25\uFF1A" + e.message + "\uFF08\u7EE7\u7EED\u91CD\u8BD5 " + (POLL_MAX_ERRORS - r.pollErrors) + " \u6B21\uFF09";
      renderRunStatus();
      if (r.pollErrors >= POLL_MAX_ERRORS) {
        finishRun("failed", "\u8FDE\u7EED\u591A\u6B21\u65E0\u6CD5\u67E5\u8BE2\u8FD0\u884C\u72B6\u6001\uFF0C\u5DF2\u505C\u6B62\u8F6E\u8BE2\u3002", "");
        clearPersistedRun();
        return;
      }
      schedulePoll(Math.min(POLL_MAX_MS, POLL_FIRST_MS + r.pollErrors * 600));
      return;
    }
    const detail = isObj(data) ? data : {};
    r.detail = detail;
    const st = normalizeStatus(detail);
    r.phase = st.state === "unknown" ? "running" : st.state;
    r.message = st.raw ? "\u540E\u7AEF\u72B6\u6001\uFF1A" + st.raw : "\u4EFB\u52A1\u5904\u7406\u4E2D\u3002";
    if (st.state === "unknown") r.message = "\u540E\u7AEF\u8FD4\u56DE\u4E86\u672A\u8BC6\u522B\u7684\u72B6\u6001\u300C" + (st.raw || "\u7A7A") + "\u300D\uFF0C\u7EE7\u7EED\u8F6E\u8BE2\u3002";
    renderRunStatus();
    if (st.terminal) {
      if (st.state === "success") {
        r.result = detail;
        finishRun("success", "\u8FD0\u884C\u5B8C\u6210\u3002", "");
        loadRunArtifacts(r.runId);
      } else {
        const log = str(pick(detail, "error", "error_message", "message", "error_log", "logs", "stderr"));
        finishRun(st.state, st.state === "cancelled" ? "\u8FD0\u884C\u5DF2\u53D6\u6D88\u3002" : "\u8FD0\u884C\u5931\u8D25\u3002", log || JSON.stringify(detail, null, 2));
      }
      clearPersistedRun();
      return;
    }
    schedulePoll(POLL_MAX_MS);
  }
  function finishRun(phase, message, errorLog) {
    const r = state.run;
    if (r.pollTimer !== null) window.clearTimeout(r.pollTimer);
    r.pollTimer = null;
    stopElapsed();
    r.active = false;
    r.phase = phase;
    r.message = message;
    r.errorLog = errorLog || "";
    setBusy(false);
    renderRunStatus();
    renderRunResult();
    void loadRunHistory();
  }
  async function loadRunArtifacts(runId) {
    const r = state.run;
    try {
      const res = await fetch(downloadUrl(runId, "csv"), { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const text = await res.text();
      const rows = parseCSV(text).filter((row) => row.some((c) => c.trim() !== ""));
      r.csvStats = statsFromCsv(rows);
      r.csvError = r.csvStats ? "" : "\u4EA7\u7269 CSV \u6CA1\u6709\u6570\u636E\u884C\u3002";
    } catch (err) {
      r.csvStats = null;
      r.csvError = asError(err).message;
    }
    try {
      const res = await fetch(downloadUrl(runId, "meta"), { cache: "no-store" });
      if (res.ok) {
        const text = await res.text();
        r.metaJson = JSON.parse(text);
      }
    } catch {
      r.metaJson = null;
    }
    if (r.phase === "success" && r.runId === runId) renderRunResult();
  }
  var historyItems = [];
  var historyError = null;
  var historyLoaded = false;
  function mapStatusKey(raw) {
    const key = raw ? raw.trim().toLowerCase() : "";
    return Object.prototype.hasOwnProperty.call(STATUS_MAP, key) ? STATUS_MAP[key] : "unknown";
  }
  function historyCandidates(item) {
    const out = [];
    const push = (v) => {
      if (isObj(v)) out.push(v);
    };
    push(item.timing);
    push(item.timings);
    push(item.metrics);
    const summary = isObj(item.summary) ? item.summary : null;
    if (summary) {
      push(summary.meta_content);
      const worker = isObj(summary.worker) ? summary.worker : null;
      if (worker) {
        push(worker.timing);
        const ws = isObj(worker.summary) ? worker.summary : null;
        if (ws) {
          push(ws.meta_content);
          push(ws);
        }
        push(worker.service_startup);
        push(worker);
      }
      push(summary);
    }
    push(item.meta);
    push(item.meta_content);
    push(item.worker);
    push(item);
    return out;
  }
  function parseTimeMs(value) {
    if (!value) return null;
    const ms = Date.parse(value);
    return Number.isFinite(ms) ? ms : null;
  }
  function normalizeHistoryItem(raw) {
    if (!isObj(raw)) return null;
    const candidates = historyCandidates(raw);
    const statusRaw = str(pick(raw, "status", "state", "phase", "run_status"));
    const createdAt = str(pick(raw, "created_at", "created", "submitted_at", "started_at"));
    const summaryObj = isObj(raw.summary) ? raw.summary : null;
    const finishedAt = str(pick(raw, "finished_at", "completed_at", "ended_at", "end_at")) || (summaryObj ? str(pick(summaryObj, "finished_at", "completed_at", "ended_at")) : null);
    const inferenceSec = numChain(candidates, ["inference_sec", "inference_seconds"]);
    const rows = numChain(candidates, ["num_samples", "n_samples", "rows", "n_rows", "count", "n"]);
    let avgMs = numChain(candidates, ["avg_inference_ms", "mean_inference_ms", "avg_ms", "mean_ms"]);
    let avgMsDerived = false;
    if (avgMs === null && inferenceSec !== null && rows) {
      avgMs = inferenceSec * 1e3 / rows;
      avgMsDerived = true;
    }
    return {
      runId: str(pick(raw, "run_id", "id", "runId", "run")),
      mode: str(pick(raw, "mode", "run_mode")),
      filename: str(pick(raw, "filename", "file_name", "input_filename", "input_name")) || strChain(candidates, ["input_filename", "filename"]),
      status: mapStatusKey(statusRaw),
      statusRaw,
      createdAt,
      finishedAt,
      timeMs: parseTimeMs(finishedAt || createdAt),
      wallSec: numChain(candidates, ["total_wall_sec", "wall_sec", "elapsed_sec", "run_sec", "total_sec", "duration_sec"]),
      validationSec: numChain(candidates, ["format_validation_sec", "format_validation_seconds", "validation_sec"]),
      inferenceSec,
      avgMs,
      avgMsDerived,
      medianMs: numChain(candidates, ["median_inference_ms", "median_ms", "p50_ms"]),
      p95Ms: numChain(candidates, ["p95_inference_ms", "p95_ms", "p95"]),
      modelLoadSec: numChain(candidates, ["model_load_sec", "load_sec", "load_seconds"]),
      modelReused: toBool(pickChain(candidates, ["model_reused", "reused", "model_cached"])),
      rows
    };
  }
  function parseRunHistory(raw) {
    const list = Array.isArray(raw) ? raw : firstArray(isObj(raw) ? raw : {}, ["items", "runs", "data", "records", "results"]) || [];
    return list.map(normalizeHistoryItem).filter((x) => x !== null);
  }
  function recentSuccessful(items, limit) {
    const ok = items.filter((it) => it.status === "success");
    const sorted = ok.slice().sort((a, b) => {
      if (a.timeMs === null && b.timeMs === null) return 0;
      if (a.timeMs === null) return 1;
      if (b.timeMs === null) return -1;
      return b.timeMs - a.timeMs;
    });
    return sorted.slice(0, limit);
  }
  function fmtTimeText(iso) {
    if (!iso) return "\u2014";
    const ms = Date.parse(iso);
    if (!Number.isFinite(ms)) return iso;
    const d = new Date(ms);
    const p = (n) => String(n).padStart(2, "0");
    return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()) + " " + p(d.getHours()) + ":" + p(d.getMinutes()) + ":" + p(d.getSeconds());
  }
  function middleTruncate(text, max) {
    if (text.length <= max) return text;
    const head = Math.ceil((max - 1) / 2);
    const tail = max - 1 - head;
    return text.slice(0, head) + "\u2026" + text.slice(text.length - tail);
  }
  function reuseText(it) {
    if (it.modelReused === null) return "";
    return it.modelReused ? " \xB7 \u590D\u7528" : " \xB7 \u91CD\u8F7D";
  }
  function legendText(it, index) {
    const name = middleTruncate(it.filename || it.runId || "\u8FD0\u884C", 28);
    const time = shortTime(it);
    return "#" + (index + 1) + " \xB7 " + name + (time ? " \xB7 " + time : "") + reuseText(it);
  }
  function shortTime(it) {
    if (it.timeMs === null) return it.statusRaw || "";
    const d = new Date(it.timeMs);
    const p = (n) => String(n).padStart(2, "0");
    return p(d.getMonth() + 1) + "-" + p(d.getDate()) + " " + p(d.getHours()) + ":" + p(d.getMinutes());
  }
  function niceMaxHistory(v) {
    if (!(v > 0)) return 1;
    const exp = Math.pow(10, Math.floor(Math.log10(v)));
    const f = v / exp;
    const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
    return nice * exp;
  }
  function renderHistoryChart(box, capEl, runs) {
    clear(box);
    if (!runs.length) {
      capEl.textContent = "";
      capEl.hidden = true;
      renderState(box, {
        kind: "empty",
        compact: true,
        title: "\u6682\u65E0\u53EF\u6BD4\u8F83\u7684\u6210\u529F\u8FD0\u884C",
        message: "\u8FD0\u884C\u5386\u53F2\u4E2D\u6CA1\u6709\u72B6\u6001\u4E3A\u6210\u529F\u7684\u8BB0\u5F55\uFF0C\u5B8C\u6210\u4E00\u6B21\u8FD0\u884C\u540E\u81EA\u52A8\u6BD4\u8F83\u6700\u8FD1 3 \u6B21\u7684\u8017\u65F6\u3002"
      });
      return;
    }
    capEl.hidden = false;
    const W = 460;
    const yTop = 46;
    const yBot = 170;
    const axisLabelY = yBot + 17;
    const legendTop = yBot + 42;
    const legendStep = 16;
    const H = legendTop + runs.length * legendStep + 2;
    const panels = [
      {
        title: "\u603B\u5899\u949F\u8017\u65F6 (s)",
        x0: 52,
        x1: 212,
        unit: "s",
        value: (it) => it.wallSec,
        fmt: (v) => v.toFixed(2)
      },
      {
        title: "\u5355\u6761\u8017\u65F6 (ms)",
        x0: 268,
        x1: 428,
        unit: "ms",
        value: (it) => it.avgMs,
        fmt: (v) => v.toFixed(2)
      }
    ];
    const svg = s("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-labelledby": "rh-title rh-desc" });
    svg.appendChild(s("title", { id: "rh-title" }, "\u6700\u8FD1\u6210\u529F\u8FD0\u884C\u7684\u8017\u65F6\u5BF9\u6BD4"));
    svg.appendChild(s(
      "desc",
      { id: "rh-desc" },
      runs.map((it, i) => legendText(it, i) + "\uFF1A\u603B\u5899\u949F " + (it.wallSec === null ? "\u2014" : it.wallSec.toFixed(2) + " s") + "\uFF0C\u5355\u6761 " + (it.avgMs === null ? "\u2014" : it.avgMs.toFixed(2) + " ms")).join("\uFF1B") + "\u3002"
    ));
    panels.forEach((panel) => {
      const values = runs.map(panel.value);
      const maxVal = Math.max.apply(null, values.map((v) => v === null ? 0 : v));
      const yMax = niceMaxHistory(maxVal);
      const sy = (v) => yBot - v / yMax * (yBot - yTop);
      const band = (panel.x1 - panel.x0) / runs.length;
      const barW = Math.min(40, band - 16);
      svg.appendChild(s("text", { class: "svg-label", x: panel.x0, y: 20 }, panel.title));
      for (let i = 0; i <= 2; i++) {
        const v = yMax / 2 * i;
        svg.appendChild(s("line", { class: "svg-grid", x1: panel.x0, x2: panel.x1, y1: sy(v), y2: sy(v) }));
        svg.appendChild(s(
          "text",
          { class: "svg-axis", x: panel.x0 - 6, y: sy(v) + 4, "text-anchor": "end" },
          Number.isInteger(v) ? String(v) : v.toFixed(yMax < 1 ? 2 : 1)
        ));
      }
      runs.forEach((it, i) => {
        const cx = panel.x0 + band * i + band / 2;
        const value = values[i];
        const group = s("g");
        group.appendChild(s(
          "title",
          null,
          "#" + (i + 1) + " " + (it.filename || it.runId || "\u8FD0\u884C") + "\uFF1A" + panel.title + " " + (value === null ? "\u540E\u7AEF\u672A\u63D0\u4F9B" : panel.fmt(value) + " " + panel.unit) + (it.modelReused === null ? "" : it.modelReused ? "\uFF08\u6A21\u578B\u590D\u7528\uFF09" : "\uFF08\u91CD\u65B0\u52A0\u8F7D\uFF09")
        ));
        if (value !== null) {
          const y = sy(value);
          group.appendChild(s("rect", {
            class: "svg-bar",
            x: cx - barW / 2,
            y,
            width: barW,
            height: Math.max(0, yBot - y),
            rx: 2
          }));
          group.appendChild(s(
            "text",
            { class: "svg-num", x: cx, y: y - 6, "text-anchor": "middle" },
            (panel.unit === "ms" && it.avgMsDerived ? "\u2248" : "") + panel.fmt(value)
          ));
        } else {
          group.appendChild(s("text", { class: "svg-axis", x: cx, y: yBot - 6, "text-anchor": "middle" }, "\u2014"));
        }
        group.appendChild(s("text", { class: "svg-num", x: cx, y: axisLabelY, "text-anchor": "middle" }, "#" + (i + 1)));
        svg.appendChild(group);
      });
      svg.appendChild(s("line", { class: "svg-axis-line", x1: panel.x0, x2: panel.x1, y1: yBot, y2: yBot }));
    });
    svg.appendChild(s("line", { class: "svg-grid", x1: 8, x2: W - 8, y1: legendTop - 13, y2: legendTop - 13 }));
    runs.forEach((it, i) => {
      svg.appendChild(s("text", { class: "svg-axis", x: 8, y: legendTop + i * legendStep }, legendText(it, i)));
    });
    box.appendChild(svg);
    const derived = runs.some((it) => it.avgMsDerived);
    capEl.textContent = "\u6700\u8FD1 " + runs.length + " \u6B21\u6210\u529F\u8FD0\u884C\uFF08\u6309\u5B8C\u6210\u65F6\u95F4\u5012\u5E8F\uFF09\u3002\u5DE6\uFF1A\u603B\u5899\u949F\u8017\u65F6\uFF1B\u53F3\uFF1A\u5355\u6761\u8017\u65F6\u3002" + (derived ? "\u5E26\u300C\u2248\u300D\u7684\u6570\u503C\u7531 \u63A8\u7406\u8017\u65F6 / \u884C\u6570 \u6298\u7B97\uFF0C\u540E\u7AEF\u672A\u76F4\u63A5\u63D0\u4F9B avg_inference_ms\u3002" : "") + "\u67F1\u4E0B\u7F16\u53F7\u5BF9\u5E94\u56FE\u5185\u6E05\u5355\uFF08\u6587\u4EF6\u540D\u3001\u5B8C\u6210\u65F6\u95F4\u4E0E\u6A21\u578B\u590D\u7528\u60C5\u51B5\uFF09\uFF0C\u60AC\u505C\u67F1\u5B50\u53EF\u770B\u5B8C\u6574\u6570\u503C\u3002";
  }
  function statusPill(status, raw) {
    const cls = status === "success" ? "pill--ok" : status === "failed" || status === "cancelled" ? "pill--err" : status === "running" || status === "queued" ? "pill--run" : "pill--idle";
    const text = STATUS_TEXT[status] || STATUS_TEXT.unknown;
    return h("span", { class: "pill " + cls, title: raw ? "\u540E\u7AEF\u72B6\u6001\uFF1A" + raw : "", text });
  }
  function historyTable(items) {
    const wrap = h("div", { class: "tablewrap runhistory__tablewrap" });
    const table = h("table", { class: "minitable runtable" });
    table.appendChild(h("thead", null, h(
      "tr",
      null,
      h("th", { scope: "col", text: "\u6587\u4EF6\u540D" }),
      h("th", { scope: "col", text: "\u65B9\u5F0F" }),
      h("th", { scope: "col", text: "\u72B6\u6001" }),
      h("th", { scope: "col", text: "\u5B8C\u6210\u65F6\u95F4" }),
      h("th", { scope: "col", text: "\u603B\u5899\u949F" }),
      h("th", { scope: "col", text: "\u63A8\u7406\u8017\u65F6" }),
      h("th", { scope: "col", text: "\u5355\u6761\u8017\u65F6" }),
      h("th", { scope: "col", text: "\u6A21\u578B\u590D\u7528" })
    )));
    const tb = h("tbody");
    items.forEach((it) => {
      const modeText = it.mode === "sample" ? "\u6837\u4F8B\u6F14\u7EC3" : it.mode === "formal" ? "\u6B63\u5F0F\u8FD0\u884C" : it.mode || "\u2014";
      const timeText = it.finishedAt ? fmtTimeText(it.finishedAt) : it.createdAt ? fmtTimeText(it.createdAt) + "\uFF08\u521B\u5EFA\uFF09" : "\u2014";
      tb.appendChild(h(
        "tr",
        null,
        h("th", { scope: "row", class: "is-mono", title: it.runId || "", text: it.filename || it.runId || "\u2014" }),
        h("td", { class: "is-text", text: modeText }),
        h("td", { class: "is-text" }, statusPill(it.status, it.statusRaw)),
        h("td", { class: "is-text", text: timeText }),
        h("td", { text: it.wallSec === null ? "\u2014" : fmtSec(it.wallSec) }),
        h("td", { text: it.inferenceSec === null ? "\u2014" : fmtSec(it.inferenceSec) }),
        h("td", { text: it.avgMs === null ? "\u2014" : (it.avgMsDerived ? "\u2248 " : "") + fmtMs(it.avgMs) + " ms" }),
        h("td", { class: "is-text" }, it.modelReused === null ? h("span", { class: "muted", text: "\u2014" }) : h("span", { class: "chip " + (it.modelReused ? "chip--ok" : "chip--muted"), text: it.modelReused ? "\u590D\u7528" : "\u91CD\u65B0\u52A0\u8F7D" }))
      ));
    });
    table.appendChild(tb);
    wrap.appendChild(table);
    return wrap;
  }
  function renderRunHistory() {
    const stateBox = $("#run-history-state");
    const body = $("#run-history-body");
    const tableBox = $("#run-history-table");
    const chartBox = $("#chart-runhistory");
    const capEl = $("#cap-runhistory");
    if (!stateBox || !body || !tableBox || !chartBox || !capEl) return;
    clear(stateBox);
    clear(tableBox);
    if (!historyLoaded) {
      body.hidden = true;
      renderState(stateBox, { kind: "loading", compact: true });
      refreshExportButtons();
      return;
    }
    if (historyError) {
      body.hidden = true;
      capEl.textContent = "";
      capEl.hidden = true;
      clear(chartBox);
      renderState(stateBox, {
        kind: "error",
        compact: true,
        title: "\u8FD0\u884C\u5386\u53F2\u4E0D\u53EF\u7528",
        message: historyError,
        retry: loadRunHistory
      });
      refreshExportButtons();
      return;
    }
    if (!historyItems.length) {
      body.hidden = true;
      capEl.textContent = "";
      capEl.hidden = true;
      clear(chartBox);
      renderState(stateBox, {
        kind: "empty",
        compact: true,
        title: "\u6682\u65E0\u8FD0\u884C\u8BB0\u5F55",
        message: "\u5B8C\u6210\u4E00\u6B21\u8FD0\u884C\u540E\uFF0C\u8FD9\u91CC\u4F1A\u5217\u51FA\u5386\u53F2\u8BB0\u5F55\uFF0C\u5E76\u6BD4\u8F83\u6700\u8FD1 3 \u6B21\u6210\u529F\u8FD0\u884C\u7684\u603B\u8017\u65F6\u4E0E\u5355\u6761\u8017\u65F6\u3002"
      });
      refreshExportButtons();
      return;
    }
    body.hidden = false;
    tableBox.appendChild(historyTable(historyItems));
    renderHistoryChart(chartBox, capEl, recentSuccessful(historyItems, 3));
    refreshExportButtons();
  }
  async function loadRunHistory() {
    historyLoaded = false;
    renderRunHistory();
    try {
      const data = await request(API.runs, { timeout: 15e3 });
      historyItems = parseRunHistory(data);
      historyError = null;
    } catch (err) {
      const e = asError(err);
      historyItems = [];
      historyError = e.status === 404 || e.status === 405 ? "\u672C\u673A\u670D\u52A1\u5C1A\u672A\u63D0\u4F9B\u8FD0\u884C\u5386\u53F2\u5217\u8868\uFF08GET /api/runs \u8FD4\u56DE HTTP " + e.status + "\uFF09\u3002" : "\u8BFB\u53D6\u8FD0\u884C\u5386\u53F2\u5931\u8D25\uFF1A" + e.message;
    }
    historyLoaded = true;
    renderRunHistory();
  }
  async function handleFile(file) {
    const r = state.run;
    if (r.active || !file) return;
    if (file.size > MAX_FILE_BYTES) {
      r.file = {
        name: file.name,
        size: file.size,
        text: "",
        sha256: null,
        info: { header: [], n: 0, fatal: true, issues: [{ level: "fatal", text: "\u6587\u4EF6\u8FC7\u5927\uFF08" + fmtBytes(file.size) + "\uFF09\uFF0C\u8D85\u8FC7 " + fmtBytes(MAX_FILE_BYTES) + " \u4E0A\u9650\u3002" }] }
      };
      renderFileCard();
      updateRunControls();
      return;
    }
    let buffer;
    try {
      buffer = await file.arrayBuffer();
    } catch (err) {
      r.file = {
        name: file.name,
        size: file.size,
        text: "",
        sha256: null,
        info: { header: [], n: 0, fatal: true, issues: [{ level: "fatal", text: "\u65E0\u6CD5\u8BFB\u53D6\u6587\u4EF6\uFF1A" + asError(err).message }] }
      };
      renderFileCard();
      updateRunControls();
      return;
    }
    let text = "";
    try {
      text = new TextDecoder("utf-8").decode(buffer);
    } catch {
      text = String.fromCharCode.apply(null, Array.from(new Uint8Array(buffer.slice(0, 1024))));
    }
    const sha256 = await sha256Hex(buffer);
    r.file = { name: file.name, size: file.size, text, sha256, info: inspectCsv(text) };
    renderFileCard();
    updateRunControls();
  }
  function bindRunEvents() {
    const dropzone = $("#dropzone");
    const fileInput = $("#file-input");
    $("#pick-file").addEventListener("click", () => {
      if (!state.run.active) fileInput.click();
    });
    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) handleFile(file);
      fileInput.value = "";
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!state.run.active) dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      if (state.run.active) return;
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleFile(file);
    });
    $$('input[name="mode"]').forEach((radio) => {
      const input = radio;
      input.addEventListener("change", () => {
        if (input.checked) {
          state.run.mode = input.value === "formal" ? "formal" : "sample";
          updateRunControls();
        }
      });
    });
    window.addEventListener("dragover", (e) => {
      if (e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types || [], "Files") >= 0) e.preventDefault();
    });
    window.addEventListener("drop", (e) => {
      if (e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types || [], "Files") >= 0) e.preventDefault();
    });
    $("#run-start").addEventListener("click", () => void startRun());
    const historyBtn = $("#run-history-refresh");
    if (historyBtn) historyBtn.addEventListener("click", () => {
      if (!state.run.active) void loadRunHistory();
    });
  }

  // src/main.ts
  function renderAll() {
    renderOverview();
    renderPredictions();
    renderAnalysis();
    renderOod();
    renderProvenance();
    renderRunHistory();
  }
  async function loadPredictionsAndCharts() {
    await loadPredictions();
    renderAnalysis();
  }
  async function loadAll() {
    state.pendingRender = false;
    const tasks = [loadOverview(), loadPredictionsAndCharts(), loadAnalysis(), loadProvenance()];
    await Promise.allSettled(tasks);
    state.loadedAt = /* @__PURE__ */ new Date();
    const el = $("#loaded-at");
    if (el) el.textContent = "\u6700\u8FD1\u52A0\u8F7D " + fmtClock(state.loadedAt);
    if (state.busy) state.pendingRender = true;
  }
  function bindEvents() {
    const reload = $("#reload-all");
    reload.addEventListener("click", () => {
      if (!state.busy) loadAll();
    });
    const form = $("#pred-filters");
    form.addEventListener("submit", (e) => e.preventDefault());
    const apply = () => {
      state.predictions.page = 1;
      renderPredictions();
    };
    $("#f-q").addEventListener("input", debounce((e) => {
      state.predictions.filters.q = e.target.value || "";
      apply();
    }, 180));
    const selectFilters = [
      ["#f-label", "label"],
      ["#f-pred", "pred"],
      ["#f-correct", "correct"],
      ["#f-slice", "slice"],
      ["#f-sort", "sort"]
    ];
    selectFilters.forEach((pair) => {
      $(pair[0]).addEventListener("change", (e) => {
        state.predictions.filters[pair[1]] = e.target.value;
        apply();
      });
    });
    $("#f-size").addEventListener("change", (e) => {
      state.predictions.size = num(e.target.value) || 20;
      apply();
    });
    $("#f-reset").addEventListener("click", resetFilters);
    $("#f-errors").addEventListener("click", () => {
      clearChartLink();
      const f = state.predictions.filters;
      f.q = "";
      f.label = "all";
      f.pred = "all";
      f.slice = "all";
      f.correct = "wrong";
      f.sort = "error_first";
      $("#f-q").value = "";
      $("#f-label").value = "all";
      $("#f-pred").value = "all";
      $("#f-slice").value = "all";
      $("#f-correct").value = "wrong";
      $("#f-sort").value = "error_first";
      apply();
    });
    $("#pred-prev").addEventListener("click", () => {
      state.predictions.page -= 1;
      renderPredictions();
    });
    $("#pred-next").addEventListener("click", () => {
      state.predictions.page += 1;
      renderPredictions();
    });
    const tbody = $("#pred-tbody");
    tbody.addEventListener("click", (e) => {
      const target = e.target;
      const tr = target.closest("tr");
      if (!tr) return;
      if (target.closest("button")) {
        openDetail(num(tr.dataset.index));
        return;
      }
      const selection = window.getSelection ? String(window.getSelection()) : "";
      if (selection) return;
      openDetail(num(tr.dataset.index));
    });
    const detailDialog = $("#detail-dialog");
    $("#detail-close").addEventListener("click", () => closeDialog(detailDialog));
    $("#detail-prev").addEventListener("click", () => stepDetail(-1));
    $("#detail-next").addEventListener("click", () => stepDetail(1));
    detailDialog.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepDetail(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepDetail(1);
      }
    });
    setLinkListener(() => {
      renderAnalysis();
    });
    bindExportButtons();
    bindPrintButton();
    bindRunEvents();
  }
  function initSectionNav() {
    const links = $$(".sectionnav__link");
    if (!links.length || !("IntersectionObserver" in window)) return;
    const map = /* @__PURE__ */ new Map();
    links.forEach((link) => {
      const id = (link.getAttribute("href") || "").slice(1);
      const section = document.getElementById(id);
      if (section) map.set(section, link);
    });
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((l) => l.removeAttribute("aria-current"));
        const link = map.get(entry.target);
        if (link) link.setAttribute("aria-current", "true");
      });
    }, { rootMargin: "-15% 0px -70% 0px", threshold: 0 });
    map.forEach((_, section) => observer.observe(section));
  }
  function init() {
    setBusyHooks({ onChange: updateRunControls, onFlush: renderAll });
    bindEvents();
    initSectionNav();
    const resumed = restoreRunId();
    if (resumed) {
      resumeRun(resumed);
    } else {
      updateRunControls();
      renderRunStatus();
    }
    loadAll();
    if (!state.busy) void loadRunHistory();
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
