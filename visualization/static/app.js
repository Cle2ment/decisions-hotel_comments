/*!
 * 酒店评论情感判断 · 结果与诊断工作台
 * vanilla JS，无外部依赖。所有数值来自本机 /api/*，页面不内置任何指标或示例数据；
 * 字段缺失时显示「—」或明确的空状态，不做补全与估算。
 */
(function () {
  'use strict';

  /* ================================================================
   * 0. 常量
   * ================================================================ */

  const API = {
    overview: '/api/overview',
    predictions: '/api/predictions',
    analysis: '/api/analysis',
    provenance: '/api/provenance',
    runs: '/api/runs',
  };

  const REQUEST_TIMEOUT_MS = 20000;
  const POST_TIMEOUT_MS = 60000;
  const PAGE_HINT = 2000;          // 预测明细分页提示（后端不支持时会被忽略）
  const MAX_PAGES = 40;
  const POLL_FIRST_MS = 1200;
  const POLL_MAX_MS = 3000;
  const POLL_LIMIT_MS = 20 * 60 * 1000;
  const POLL_MAX_ERRORS = 5;
  const MAX_FILE_BYTES = 8 * 1024 * 1024;
  const RUN_KEY = 'htl-sentiment-viz:active-run';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  const ENDPOINT_NAMES = {
    overview: '概览',
    predictions: '预测明细',
    analysis: '分析图表',
    provenance: '数据血缘',
  };

  /* 字段中文名（未收录的键按原名展示，不猜测含义） */
  const FIELD_LABELS = {
    accuracy: 'Accuracy',
    acc: 'Accuracy',
    macro_f1: 'Macro-F1',
    macroF1: 'Macro-F1',
    negative_recall: '负类召回',
    positive_recall: '正类召回',
    ece: 'ECE',
    ece_n_bins: 'ECE 分箱数',
    n_samples: '样本数',
    num_samples: '样本数',
    threshold: '判定阈值',
    decision_threshold: '判定阈值',
    negative_support: '负类样本数',
    positive_support: '正类样本数',
    split: '数据划分',
    device: '设备',
    batch_size: '批大小',
    precision: '精度',
    max_len: '最大输入长度',
    head_max_len: '决策头最大长度',
    calibration: '校准',
    inference_option_order: '选项顺序',
    latency_scope: '计时口径',
    empty_review_fallback: '空评论回退',
    empty_review_fallback_count: '空评论回退条数',
    model_load_sec: '模型加载耗时 (s)',
    inference_sec: '纯推理耗时 (s)',
    avg_inference_ms: '平均单条耗时 (ms)',
    median_inference_ms: '中位单条耗时 (ms)',
    p95_inference_ms: 'P95 单条耗时 (ms)',
    total_wall_sec: '运行墙钟耗时 (s)',
    model_reused: '模型复用',
    service_start_sec: '服务启动耗时 (s)',
    revision: '模型 revision',
    model_id: '模型',
    encoder_fingerprint: '编码器指纹',
    encoder_frozen: '编码器冻结',
    frozen_params: '冻结参数量',
    trainable_params: '可训练参数量',
    source: '数据来源',
    source_sha256: '源文件 SHA-256',
    sha256: 'SHA-256',
    split_csv: '划分文件',
    predictions_csv: '预测产物',
    run_dir: '运行目录',
    load_seconds: '模型加载耗时 (s)',
    train_config: '训练配置',
    calibration_scope: '校准范围',
    calibration_model: '校准器',
    baseline_model: '基线模型',
    laya_weight: 'Laya 权重',
    baseline_weight: '基线权重',
    fit_scope: '拟合范围',
    ids_unique_across_splits: '跨划分 ID 唯一',
    no_exact_text_overlap_across_splits: '跨划分无重复文本',
    row_count_preserved: '行数保持一致',
    seed: '随机种子',
    rows: '行数',
    total_rows: '总行数',
    source_rows: '源文件行数',
    best_epoch: '最佳 epoch',
    temperature: '温度',
    confidence_threshold: '置信回退阈值',
    fusion: '融合',
    method: '方法',
    head: '决策头',
    python: 'Python',
    topic: '课题编号',
  };

  const SLICE_NAMES = {
    negation: '含否定',
    contrast: '含转折',
    both: '否定 + 转折',
    plain: '无标记',
    overall: '全量',
  };

  const OOD_NAMES = {
    maide: 'MAiDE-up 真实中文评论',
    maide_up: 'MAiDE-up 真实中文评论',
    maide_up_all_data: 'MAiDE-up 真实中文评论',
    sample: '官方样例',
    official_sample: '官方样例',
    sample_10: '官方样例',
    kaggle: 'Kaggle 携程评论',
    kaggle_ctrip: 'Kaggle 携程评论',
    online_shopping: 'online_shopping 酒店类',
    online_shopping_hotel: 'online_shopping 酒店类',
    transfer: '域外迁移集',
  };

  const STATUS_MAP = {
    queued: 'queued', pending: 'queued', accepted: 'queued', waiting: 'queued', created: 'queued',
    running: 'running', in_progress: 'running', started: 'running', processing: 'running',
    success: 'success', succeeded: 'success', completed: 'success', done: 'success', finished: 'success', ok: 'success',
    failed: 'failed', error: 'failed', failure: 'failed',
    cancelled: 'cancelled', canceled: 'cancelled', aborted: 'cancelled',
  };

  const STATUS_TEXT = {
    idle: '空闲',
    submitting: '提交中',
    queued: '排队中',
    running: '运行中',
    success: '已完成',
    failed: '失败',
    cancelled: '已取消',
    unknown: '状态未知',
  };

  /* ================================================================
   * 1. 基础工具
   * ================================================================ */

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.prototype.slice.call((root || document).querySelectorAll(sel));

  function appendKids(el, kids) {
    for (let i = 0; i < kids.length; i++) {
      const kid = kids[i];
      if (kid === null || kid === undefined || kid === false) continue;
      if (Array.isArray(kid)) { appendKids(el, kid); continue; }
      el.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
  }

  function h(tag, props) {
    const el = document.createElement(tag);
    if (props) {
      Object.keys(props).forEach((key) => {
        const value = props[key];
        if (value === null || value === undefined || value === false) return;
        if (key === 'class') el.className = value;
        else if (key === 'text') el.textContent = value;
        else if (key === 'dataset') Object.assign(el.dataset, value);
        else if (key.slice(0, 2) === 'on' && typeof value === 'function') {
          el.addEventListener(key.slice(2).toLowerCase(), value);
        } else if (value === true) el.setAttribute(key, '');
        else el.setAttribute(key, String(value));
      });
    }
    appendKids(el, Array.prototype.slice.call(arguments, 2));
    return el;
  }

  function s(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach((key) => {
        const value = attrs[key];
        if (value === null || value === undefined || value === false) return;
        el.setAttribute(key, String(value));
      });
    }
    appendKids(el, Array.prototype.slice.call(arguments, 2));
    return el;
  }

  function clear(el) {
    if (!el) return;
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function isObj(v) {
    return v !== null && typeof v === 'object' && !Array.isArray(v);
  }

  function pick(obj) {
    if (!isObj(obj)) return undefined;
    for (let i = 1; i < arguments.length; i++) {
      const key = arguments[i];
      if (obj[key] !== undefined && obj[key] !== null) return obj[key];
    }
    return undefined;
  }

  function firstObj(obj, keys) {
    if (!isObj(obj)) return null;
    for (let i = 0; i < keys.length; i++) {
      if (isObj(obj[keys[i]])) return obj[keys[i]];
    }
    return null;
  }

  function firstArray(obj, keys) {
    if (!isObj(obj)) return null;
    for (let i = 0; i < keys.length; i++) {
      if (Array.isArray(obj[keys[i]])) return obj[keys[i]];
    }
    return null;
  }

  function num(v) {
    if (v === null || v === undefined) return null;
    if (typeof v === 'number') return Number.isFinite(v) ? v : null;
    if (typeof v === 'string') {
      const t = v.trim();
      if (!t) return null;
      const n = Number(t);
      return Number.isFinite(n) ? n : null;
    }
    return null;
  }

  function str(v) {
    if (typeof v === 'string') return v;
    if (typeof v === 'number' && Number.isFinite(v)) return String(v);
    return null;
  }

  function toBool(v) {
    if (v === true || v === false) return v;
    if (v === 1 || v === 0) return v === 1;
    if (typeof v === 'string') {
      const t = v.trim().toLowerCase();
      if (['true', '1', 'yes', 'y', '是'].indexOf(t) >= 0) return true;
      if (['false', '0', 'no', 'n', '否'].indexOf(t) >= 0) return false;
    }
    return null;
  }

  function toStrings(v) {
    if (v === null || v === undefined) return [];
    if (typeof v === 'string') return v.trim() ? [v.trim()] : [];
    if (Array.isArray(v)) {
      return v.map((item) => {
        if (typeof item === 'string') return item.trim();
        if (isObj(item)) return str(pick(item, 'text', 'message', 'note', 'detail', 'content'));
        return str(item);
      }).filter(Boolean);
    }
    if (isObj(v)) {
      const one = str(pick(v, 'text', 'message', 'note', 'detail', 'content'));
      return one ? [one] : [];
    }
    return [];
  }

  const LABEL_ALIASES = {
    0: 0, 1: 1,
    neg: 0, negative: 0, neg_label: 0, '负向': 0, '负': 0, '差评': 0,
    pos: 1, positive: 1, pos_label: 1, '正向': 1, '正': 1, '好评': 1,
  };

  function normalizeLabel(v) {
    if (v === null || v === undefined || v === '') return { code: null, text: '—' };
    if (typeof v === 'number' || (typeof v === 'string' && /^-?\d+$/.test(v.trim()))) {
      const n = Number(v);
      if (n === 0) return { code: 0, text: '负向' };
      if (n === 1) return { code: 1, text: '正向' };
      return { code: null, text: String(v) };
    }
    const key = String(v).trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(LABEL_ALIASES, key)) {
      const code = LABEL_ALIASES[key];
      return { code: code, text: code === 0 ? '负向' : '正向' };
    }
    return { code: null, text: String(v) };
  }

  function fieldLabel(key) {
    return Object.prototype.hasOwnProperty.call(FIELD_LABELS, key) ? FIELD_LABELS[key] : key;
  }

  /* ---------- 数字与文本格式 ---------- */

  const INT_FMT = new Intl.NumberFormat('zh-CN');

  function fmtInt(v) { return v === null || v === undefined ? '—' : INT_FMT.format(v); }
  function fmt4(v) { return v === null || v === undefined ? '—' : v.toFixed(4); }
  function fmtPct(v, digits) { return v === null || v === undefined ? '—' : (v * 100).toFixed(digits === undefined ? 2 : digits) + '%'; }
  function fmtMs(v, digits) { return v === null || v === undefined ? '—' : v.toFixed(digits === undefined ? 2 : digits); }
  function fmtSec(v) { return v === null || v === undefined ? '—' : v.toFixed(2) + ' s'; }

  function fmtBytes(n) {
    if (n === null || n === undefined) return '—';
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
    return (n / 1048576).toFixed(2) + ' MB';
  }

  function fmtDuration(ms) {
    const total = Math.max(0, Math.floor(ms / 1000));
    const mm = String(Math.floor(total / 60)).padStart(2, '0');
    const ss = String(total % 60).padStart(2, '0');
    return mm + ':' + ss;
  }

  function fmtClock(date) {
    const p = (n) => String(n).padStart(2, '0');
    return p(date.getHours()) + ':' + p(date.getMinutes()) + ':' + p(date.getSeconds());
  }

  function splitLabel(v) {
    if (!v) return null;
    const key = String(v).trim().toLowerCase();
    if (key === 'test' || key === 'holdout' || key === 'internal_test') return '内部留出集';
    if (key === 'validation' || key === 'val' || key === 'dev') return '开发池（validation）';
    if (key === 'train' || key === 'training') return '训练集';
    return String(v);
  }

  function looksMono(v) {
    if (typeof v !== 'string') return false;
    return /^[0-9a-f]{16,}$/i.test(v) || /[\\/]/.test(v) || /\.(json|csv|joblib|pt|jsonl|txt|md)$/i.test(v);
  }

  function debounce(fn, wait) {
    let timer = null;
    return function () {
      const args = arguments;
      const self = this;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => fn.apply(self, args), wait);
    };
  }

  /* ================================================================
   * 2. 请求层
   * ================================================================ */

  function errorMessage(data) {
    if (!data) return null;
    if (typeof data === 'string') return data;
    const detail = pick(data, 'detail', 'error', 'message', 'error_message', 'msg');
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) {
      const parts = detail.map((item) => {
        if (isObj(item)) return str(pick(item, 'msg', 'message', 'detail')) || JSON.stringify(item);
        return String(item);
      });
      return parts.join('；');
    }
    if (isObj(detail)) return str(pick(detail, 'msg', 'message', 'detail')) || JSON.stringify(detail);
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
        method: opts.method || 'GET',
        headers: Object.assign({ Accept: 'application/json' }, opts.body ? { 'Content-Type': 'application/json' } : null),
        body: opts.body ? JSON.stringify(opts.body) : undefined,
        signal: controller.signal,
        cache: 'no-store',
      });
    } catch (err) {
      window.clearTimeout(timer);
      if (err && err.name === 'AbortError') {
        throw new Error('请求超时（' + Math.round(timeout / 1000) + ' 秒内未响应）');
      }
      throw new Error('无法连接本机服务：' + (err && err.message ? err.message : '网络错误'));
    }

    let text = '';
    try { text = await res.text(); } finally { window.clearTimeout(timer); }

    let data = null;
    if (text) { try { data = JSON.parse(text); } catch (e) { data = null; } }

    if (!res.ok) {
      const msg = errorMessage(data) ||
        (res.statusText ? res.statusText + '（HTTP ' + res.status + '）' : 'HTTP ' + res.status);
      const err = new Error(msg);
      err.status = res.status;
      err.payload = data;
      throw err;
    }
    if (text && data === null) {
      const err = new Error('接口返回的内容不是合法 JSON');
      err.raw = text.slice(0, 300);
      throw err;
    }
    return data;
  }

  /* ================================================================
   * 3. 状态
   * ================================================================ */

  const state = {
    endpoints: {
      overview: { status: 'idle', message: '' },
      predictions: { status: 'idle', message: '' },
      analysis: { status: 'idle', message: '' },
      provenance: { status: 'idle', message: '' },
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
      filters: { q: '', label: 'all', pred: 'all', correct: 'all', slice: 'all', sort: 'conf_desc' },
    },
    busy: false,
    pendingRender: false,
    loadedAt: null,
    detail: { pos: -1 },
    run: {
      file: null,
      mode: 'sample',
      active: false,
      phase: 'idle',
      runId: null,
      detail: null,
      message: '',
      errorLog: '',
      startedAt: 0,
      elapsedTimer: null,
      pollTimer: null,
      pollErrors: 0,
      pollStartedAt: 0,
      result: null,
    },
  };

  function setEndpointStatus(key, status, message) {
    state.endpoints[key] = { status: status, message: message || '' };
    const li = $('#status-list [data-endpoint="' + key + '"]');
    if (!li) return;
    li.setAttribute('data-status', status);
    const label = $('.statuslist__state', li);
    if (label) {
      label.textContent = status === 'ok' ? '已加载' : status === 'error' ? '加载失败' : status === 'loading' ? '加载中' : '未加载';
    }
    if (message) li.title = message;
  }

  function renderState(container, opts) {
    if (!container) return;
    clear(container);
    const kind = opts.kind || 'info';
    const box = h('div', {
      class: 'state state--' + kind + (opts.compact ? ' state--compact' : ''),
      role: kind === 'error' ? 'alert' : 'status',
    });
    if (kind === 'loading' && !opts.title && !opts.message) {
      box.appendChild(h('span', { class: 'skeleton skeleton--wide' }));
      box.appendChild(h('span', { class: 'skeleton' }));
      box.appendChild(h('span', { class: 'skeleton skeleton--short' }));
    } else {
      if (opts.title) box.appendChild(h('p', { class: 'state__title', text: opts.title }));
      if (opts.message) box.appendChild(h('p', { text: opts.message }));
      if (opts.detail) box.appendChild(h('p', { class: 'state__detail', text: opts.detail }));
      if (opts.retry) {
        box.appendChild(h('div', { class: 'state__actions' },
          h('button', { class: 'btn btn--ghost btn--sm', type: 'button', text: '重试', onClick: opts.retry })));
      }
    }
    container.appendChild(box);
  }

  function busyGuard(container) {
    if (!state.busy) return false;
    state.pendingRender = true;
    if (container) {
      renderState(container, {
        kind: 'info',
        compact: true,
        title: '运行进行中',
        message: '本次运行结束后自动渲染。',
      });
    }
    return true;
  }

  /* ================================================================
   * 4. 概览（核心指标 + 数据说明）
   * ================================================================ */

  const KNOWN_TOP = [
    'metrics', 'meta', 'metadata', 'items', 'rows', 'predictions', 'confusion_matrix', 'confusion',
    'reliability', 'risk_coverage', 'slices', 'model', 'config', 'decisions', 'notes', 'ood',
  ];

  function unwrap(v) {
    let cur = v;
    for (let i = 0; i < 4 && isObj(cur); i++) {
      if (KNOWN_TOP.some((k) => k in cur)) return cur;
      const next = ['data', 'payload', 'result', 'body', 'response']
        .map((k) => cur[k])
        .find((x) => isObj(x));
      if (!next) return cur;
      cur = next;
    }
    return cur;
  }

  function parseLatency(metrics, meta) {
    const raw = pick(metrics, 'latency', 'latency_summary', 'timing');
    const src = isObj(raw) ? raw : {};
    const out = {
      mean: num(pick(src, 'mean_ms', 'avg_ms', 'average_ms', 'mean', 'avg')),
      median: num(pick(src, 'median_ms', 'p50_ms', 'median')),
      p95: num(pick(src, 'p95_ms', 'p95', 'percentile_95')),
      min: num(pick(src, 'min_ms', 'min')),
      max: num(pick(src, 'max_ms', 'max')),
      count: num(pick(src, 'count', 'n')),
    };
    if (out.mean === null && typeof raw === 'number') out.mean = raw;
    if (out.mean === null) out.mean = num(pick(metrics, 'avg_inference_ms', 'mean_latency_ms', 'latency_ms_mean'));
    if (out.mean === null && isObj(meta)) out.mean = num(pick(meta, 'avg_inference_ms', 'mean_latency_ms'));
    if (out.median === null && isObj(meta)) out.median = num(pick(meta, 'median_inference_ms', 'median_ms'));
    if (out.p95 === null && isObj(meta)) out.p95 = num(pick(meta, 'p95_inference_ms', 'p95_ms'));
    return out;
  }

  function parseOverview(raw) {
    const root = unwrap(raw);
    if (!isObj(root)) return null;
    const metrics = firstObj(root, ['metrics', 'final_metrics', 'test_metrics', 'holdout_metrics', 'result', 'results', 'overall']) || root;
    const meta = firstObj(root, ['meta', 'metadata', 'dataset', 'data_meta', 'run']) || {};
    return {
      raw: root,
      accuracy: num(pick(metrics, 'accuracy', 'acc', 'test_accuracy')),
      macroF1: num(pick(metrics, 'macro_f1', 'macroF1', 'f1_macro', 'macro_f1_score')),
      negRecall: num(pick(metrics, 'negative_recall', 'recall_negative', 'neg_recall', 'recall_0')),
      posRecall: num(pick(metrics, 'positive_recall', 'recall_positive', 'pos_recall', 'recall_1')),
      ece: num(pick(metrics, 'ece', 'ece_15', 'ece_15bins', 'expected_calibration_error')),
      eceBins: num(pick(metrics, 'ece_n_bins', 'n_bins', 'ece_bins')),
      n: num(pick(metrics, 'n_samples', 'num_samples', 'n', 'count', 'samples', 'total')),
      negSupport: num(pick(metrics, 'negative_support', 'support_negative', 'n_negative')),
      posSupport: num(pick(metrics, 'positive_support', 'support_positive', 'n_positive')),
      threshold: num(pick(metrics, 'threshold', 'decision_threshold')),
      latency: parseLatency(metrics, meta),
      meta: meta,
      split: str(pick(meta, 'split', 'dataset', 'split_name', 'dataset_name', 'evaluation_split')),
      notes: toStrings(pick(root, 'notes', 'data_notes', 'description', 'disclaimer') || pick(meta, 'notes', 'description')),
    };
  }

  const METRIC_CARDS = [
    {
      key: 'macroF1', label: 'Macro-F1', primary: true, fmt: fmt4,
      sub: (o) => (o.macroF1 === null ? '后端未提供' : fmtPct(o.macroF1) + ' · 首要优化目标'),
    },
    {
      key: 'accuracy', label: 'Accuracy', primary: true, fmt: fmt4,
      sub: (o) => (o.accuracy === null ? '后端未提供' : fmtPct(o.accuracy)),
    },
    {
      key: 'ece', label: 'ECE', primary: true, fmt: fmt4,
      sub: (o) => (o.eceBins === null ? '越低越好' : o.eceBins + ' 个等宽箱 · 越低越好'),
    },
    {
      key: 'negRecall', label: '负类召回', wide: true, fmt: fmt4,
      sub: (o) => (o.negSupport === null ? (o.negRecall === null ? '后端未提供' : fmtPct(o.negRecall)) : '负类样本 ' + fmtInt(o.negSupport)),
    },
    {
      key: 'posRecall', label: '正类召回', wide: true, fmt: fmt4,
      sub: (o) => (o.posSupport === null ? (o.posRecall === null ? '后端未提供' : fmtPct(o.posRecall)) : '正类样本 ' + fmtInt(o.posSupport)),
    },
    {
      key: 'latency', label: '单条耗时', wide: true,
      value: (o) => o.latency.mean,
      fmt: (v) => fmtMs(v) + ' ms',
      sub: (o) => {
        if (o.latency.mean === null) return '后端未提供';
        const parts = [];
        if (o.latency.median !== null) parts.push('中位 ' + fmtMs(o.latency.median) + ' ms');
        if (o.latency.p95 !== null) parts.push('P95 ' + fmtMs(o.latency.p95) + ' ms');
        return parts.length ? parts.join(' · ') : 'batch=1 实测';
      },
    },
    {
      key: 'n', label: '样本数', wide: true, fmt: fmtInt,
      sub: (o) => {
        if (o.n === null) return '后端未提供';
        if (o.negSupport !== null && o.posSupport !== null) return '负 ' + fmtInt(o.negSupport) + ' / 正 ' + fmtInt(o.posSupport);
        return splitLabel(o.split) || '主结果样本';
      },
    },
  ];

  function renderOverview() {
    const stateBox = $('#overview-state');
    const grid = $('#metrics-grid');
    const card = $('#dataset-card');
    const lede = $('#lede');

    if (busyGuard(stateBox)) {
      grid.hidden = true;
      card.hidden = true;
      return;
    }

    if (state.overviewError) {
      grid.hidden = true;
      card.hidden = true;
      lede.textContent = '概览数据加载失败，指标与数据说明不可用。';
      renderState(stateBox, {
        kind: 'error',
        title: '核心指标加载失败',
        message: state.overviewError.message,
        detail: state.overviewError.status ? 'HTTP ' + state.overviewError.status : '',
        retry: loadOverview,
      });
      return;
    }

    if (!state.overview) {
      grid.hidden = true;
      card.hidden = true;
      renderState(stateBox, { kind: 'loading' });
      lede.textContent = '正在读取数据说明…';
      return;
    }

    const o = state.overview;
    clear(stateBox);
    grid.hidden = false;
    clear(grid);
    METRIC_CARDS.forEach((spec) => {
      const value = spec.value ? spec.value(o) : o[spec.key];
      const has = value !== null && value !== undefined;
      const el = h('article', {
        class: 'metric' + (spec.primary ? ' metric--primary' : '') + (spec.wide ? ' metric--wide' : '') + (has ? '' : ' metric--missing'),
      });
      el.appendChild(h('p', { class: 'metric__label', text: spec.label }));
      el.appendChild(h('p', { class: 'metric__value', text: has ? spec.fmt(value) : '—' }));
      el.appendChild(h('p', { class: 'metric__sub', text: spec.sub(o) }));
      grid.appendChild(el);
    });

    renderDatasetNote(o);
    card.hidden = false;

    const ledeParts = [];
    const splitText = splitLabel(o.split);
    if (splitText) ledeParts.push('主结果：' + splitText);
    if (o.n !== null) ledeParts.push(fmtInt(o.n) + ' 条');
    if (o.threshold !== null) ledeParts.push('判定阈值 ' + o.threshold + '（只读）');
    const precision = str(pick(o.meta, 'precision', 'dtype'));
    if (precision) ledeParts.push(precision.toUpperCase());
    const device = str(pick(o.meta, 'device'));
    if (device) ledeParts.push('设备 ' + device);
    lede.textContent = ledeParts.length
      ? ledeParts.join(' · ')
      : '后端未提供数据说明，详见下方「数据说明」。';
  }

  function appendKv(dl, label, value, cls) {
    if (value === null || value === undefined || value === '') return;
    dl.appendChild(h('dt', { text: label }));
    dl.appendChild(h('dd', { class: cls || '', text: String(value) }));
  }

  function renderDatasetNote(o) {
    const box = $('#dataset-note');
    clear(box);
    const meta = isObj(o.meta) ? o.meta : {};
    const consumed = new Set([
      'notes', 'description', 'latency_scope', 'empty_review_fallback',
      'split', 'dataset', 'split_name', 'dataset_name', 'evaluation_split',
      'device', 'batch_size', 'batch', 'precision', 'dtype', 'max_len', 'max_length',
      'calibration', 'inference_option_order', 'empty_review_fallback_count',
      'revision', 'predictions_csv', 'predictions_path', 'source', 'source_csv',
      'split_csv', 'source_sha256', 'sha256', 'decision_threshold', 'threshold',
    ]);

    const dl = h('dl', { class: 'kv' });
    appendKv(dl, '数据划分', splitLabel(o.split));
    appendKv(dl, '样本数', o.n === null ? null : fmtInt(o.n), 'is-num');
    appendKv(dl, '判定阈值', o.threshold === null ? null : o.threshold + '（只读）', 'is-num');
    appendKv(dl, 'ECE 分箱数', o.eceBins === null ? null : o.eceBins, 'is-num');
    appendKv(dl, '设备', str(pick(meta, 'device')));
    const batch = num(pick(meta, 'batch_size', 'batch'));
    appendKv(dl, '批大小', batch === null ? null : batch, 'is-num');
    appendKv(dl, '精度', str(pick(meta, 'precision', 'dtype')));
    const maxLen = num(pick(meta, 'max_len', 'max_length'));
    appendKv(dl, '最大输入长度', maxLen === null ? null : maxLen + ' tokens', 'is-num');
    appendKv(dl, '校准', str(pick(meta, 'calibration')));
    appendKv(dl, '选项顺序', str(pick(meta, 'inference_option_order')));
    const fallback = num(pick(meta, 'empty_review_fallback_count'));
    appendKv(dl, '空评论回退条数', fallback === null ? null : fmtInt(fallback), 'is-num');
    appendKv(dl, '模型 revision', str(pick(meta, 'revision')), 'is-mono');
    appendKv(dl, '预测产物', str(pick(meta, 'predictions_csv', 'predictions_path')), 'is-mono');
    appendKv(dl, '数据来源', str(pick(meta, 'source', 'source_csv', 'split_csv')), 'is-mono');
    appendKv(dl, '源文件 SHA-256', str(pick(meta, 'source_sha256', 'sha256')), 'is-mono');

    const extraDl = h('dl', { class: 'kv kv--compact' });
    Object.keys(meta).forEach((key) => {
      if (consumed.has(key)) return;
      const value = meta[key];
      if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
        appendKv(extraDl, fieldLabel(key), typeof value === 'boolean' ? (value ? '是' : '否') : value, looksMono(value) ? 'is-mono' : (typeof value === 'number' ? 'is-num' : ''));
        consumed.add(key);
      }
    });

    if (dl.childNodes.length) box.appendChild(dl);
    else box.appendChild(h('p', { class: 'muted', text: '后端未提供可展示的数据说明字段。' }));

    const longTexts = [
      ['计时口径', str(pick(meta, 'latency_scope'))],
      ['空评论回退', str(pick(meta, 'empty_review_fallback'))],
    ].filter((pair) => pair[1]);

    longTexts.forEach((pair) => {
      box.appendChild(h('p', { class: 'group-label', text: pair[0], style: 'margin-top:1rem' }));
      box.appendChild(h('p', { class: 'longtext', text: pair[1] }));
    });

    if (extraDl.childNodes.length) {
      const details = h('details', { class: 'datatable', style: 'margin-top:1rem' });
      details.appendChild(h('summary', { text: '更多元数据字段（' + (extraDl.childNodes.length / 2) + ' 项）' }));
      details.appendChild(extraDl);
      box.appendChild(details);
    }

    if (o.notes.length) {
      const ul = h('ul', { class: 'dataset__notes' });
      o.notes.forEach((note) => ul.appendChild(h('li', { text: note })));
      box.appendChild(ul);
    }
  }

  /* ================================================================
   * 5. 预测明细
   * ================================================================ */

  const ROW_ALIASES = {
    id: ['id', 'sample_id', 'row_id', 'index'],
    review: ['review', 'text', 'comment', 'content'],
    label: ['label', 'true_label', 'y_true', 'gold', 'gold_label', 'target'],
    prediction: ['prediction', 'pred_label', 'pred', 'y_pred', 'predicted_label'],
    probPos: ['prob_positive', 'p_positive', 'prob_pos', 'positive_prob', 'probability'],
    probNeg: ['prob_negative', 'p_negative', 'prob_neg', 'negative_prob'],
    confidence: ['confidence', 'conf', 'score'],
    correct: ['correct', 'is_correct', 'matched'],
    latency: ['latency_ms', 'latency', 'inference_ms', 'ms'],
    slice: ['slice', 'language_slice'],
    negation: ['negation', 'has_negation'],
    contrast: ['contrast', 'has_contrast'],
    errorType: ['error_type', 'error_kind'],
    reasonTag: ['reason_tag', 'reason'],
    reviewStatus: ['review_status', 'status'],
    errorMessage: ['error_message', 'error_msg', 'message', 'note'],
  };

  function normalizeRow(raw, index) {
    const r = isObj(raw) ? raw : {};
    const id = str(pick.apply(null, [r].concat(ROW_ALIASES.id)));
    const review = str(pick.apply(null, [r].concat(ROW_ALIASES.review))) || '';
    const label = normalizeLabel(pick.apply(null, [r].concat(ROW_ALIASES.label)));
    const pred = normalizeLabel(pick.apply(null, [r].concat(ROW_ALIASES.prediction)));

    let conf = num(pick.apply(null, [r].concat(ROW_ALIASES.confidence)));
    let probPos = num(pick.apply(null, [r].concat(ROW_ALIASES.probPos)));
    const probNegRaw = num(pick.apply(null, [r].concat(ROW_ALIASES.probNeg)));
    if (probPos === null && probNegRaw !== null) probPos = 1 - probNegRaw;
    if (probPos === null && conf !== null && pred.code !== null) probPos = pred.code === 1 ? conf : 1 - conf;
    if (conf === null && probPos !== null) conf = Math.max(probPos, 1 - probPos);

    let correct = toBool(pick.apply(null, [r].concat(ROW_ALIASES.correct)));
    if (correct === null && label.code !== null && pred.code !== null) correct = label.code === pred.code;

    let latency = num(pick.apply(null, [r].concat(ROW_ALIASES.latency)));
    if (latency === null && isObj(r.latency)) latency = num(pick(r.latency, 'mean_ms', 'median_ms'));

    const consumed = new Set();
    Object.keys(ROW_ALIASES).forEach((key) => {
      ROW_ALIASES[key].forEach((alias) => consumed.add(alias));
    });

    return {
      index: index,
      id: id === null ? '#' + (index + 1) : id,
      review: review,
      label: label,
      pred: pred,
      conf: conf,
      probPos: probPos,
      probNeg: probNegRaw !== null ? probNegRaw : (probPos === null ? null : 1 - probPos),
      correct: correct,
      latency: latency,
      slice: str(pick.apply(null, [r].concat(ROW_ALIASES.slice))),
      negation: toBool(pick.apply(null, [r].concat(ROW_ALIASES.negation))),
      contrast: toBool(pick.apply(null, [r].concat(ROW_ALIASES.contrast))),
      errorType: str(pick.apply(null, [r].concat(ROW_ALIASES.errorType))),
      reasonTag: str(pick.apply(null, [r].concat(ROW_ALIASES.reasonTag))),
      reviewStatus: str(pick.apply(null, [r].concat(ROW_ALIASES.reviewStatus))),
      errorMessage: str(pick.apply(null, [r].concat(ROW_ALIASES.errorMessage))),
      raw: r,
      consumed: consumed,
    };
  }

  function extractPredictionPage(data, offset) {
    if (Array.isArray(data)) {
      return { rows: data, total: null, hasMore: false, nextOffset: offset + data.length };
    }
    if (!isObj(data)) return { rows: [], total: null, hasMore: false, nextOffset: offset };

    const container = isObj(data.data) && !Array.isArray(data.data) ? data.data : data;
    const rows = firstArray(container, ['items', 'rows', 'predictions', 'data', 'records', 'results']) || [];
    let total = num(pick(container, 'total', 'total_count', 'n_total'));
    if (total === null) {
      const count = num(pick(container, 'count'));
      if (count !== null && rows.length < count) total = count;
    }
    const explicitMore = toBool(pick(container, 'has_more', 'hasMore', 'more'));
    const collected = offset + rows.length;
    const hasMore = rows.length > 0 && ((total !== null && collected < total) || explicitMore === true);
    return { rows: rows, total: total, hasMore: hasMore, nextOffset: collected };
  }

  async function fetchAllPredictions() {
    const collected = [];
    let total = null;
    let offset = 0;
    for (let page = 0; page < MAX_PAGES; page++) {
      const url = API.predictions + '?limit=' + PAGE_HINT + '&offset=' + offset;
      const data = await request(url);
      const chunk = extractPredictionPage(data, offset);
      for (let i = 0; i < chunk.rows.length; i++) collected.push(chunk.rows[i]);
      if (chunk.total !== null) total = chunk.total;
      if (!chunk.hasMore) break;
      offset = chunk.nextOffset;
    }
    return { rows: collected, total: total };
  }

  async function loadPredictions() {
    setEndpointStatus('predictions', 'loading');
    state.predictions.error = null;
    renderPredictions();
    try {
      const res = await fetchAllPredictions();
      state.predictions.rows = res.rows.map(normalizeRow);
      state.predictions.total = res.total;
      state.predictions.loaded = true;
      setEndpointStatus('predictions', 'ok');
    } catch (err) {
      state.predictions.rows = [];
      state.predictions.total = null;
      state.predictions.error = err;
      state.predictions.loaded = true;
      setEndpointStatus('predictions', 'error', err.message);
    }
    populateSliceFilter();
    state.predictions.page = 1;
    renderPredictions();
  }

  function populateSliceFilter() {
    const field = $('#field-slice');
    const select = $('#f-slice');
    const values = new Set();
    state.predictions.rows.forEach((row) => { if (row.slice) values.add(row.slice); });
    if (!values.size) {
      field.hidden = true;
      select.innerHTML = '';
      select.appendChild(h('option', { value: 'all', text: '全部' }));
      state.predictions.filters.slice = 'all';
      return;
    }
    const current = state.predictions.filters.slice;
    select.innerHTML = '';
    select.appendChild(h('option', { value: 'all', text: '全部' }));
    Array.from(values).sort().forEach((value) => {
      select.appendChild(h('option', { value: value, text: SLICE_NAMES[value] || value }));
    });
    select.value = values.has(current) ? current : 'all';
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
    let rows = state.predictions.rows;

    if (q) {
      rows = rows.filter((r) => r.id.toLowerCase().indexOf(q) >= 0 || r.review.toLowerCase().indexOf(q) >= 0);
    }
    if (f.label !== 'all') rows = rows.filter((r) => String(r.label.code) === f.label);
    if (f.pred !== 'all') rows = rows.filter((r) => String(r.pred.code) === f.pred);
    if (f.correct === 'correct') rows = rows.filter((r) => r.correct === true);
    else if (f.correct === 'wrong') rows = rows.filter((r) => r.correct === false);
    else if (f.correct === 'unknown') rows = rows.filter((r) => r.correct === null);
    if (f.slice !== 'all') rows = rows.filter((r) => r.slice === f.slice);

    const sorted = rows.slice();
    sorted.sort((a, b) => {
      let c = 0;
      switch (f.sort) {
        case 'conf_desc': c = compareNum(a.conf, b.conf, true); break;
        case 'conf_asc': c = compareNum(a.conf, b.conf, false); break;
        case 'latency_desc': c = compareNum(a.latency, b.latency, true); break;
        case 'latency_asc': c = compareNum(a.latency, b.latency, false); break;
        case 'error_first': {
          const aw = a.correct === false ? 0 : (a.correct === true ? 2 : 1);
          const bw = b.correct === false ? 0 : (b.correct === true ? 2 : 1);
          c = aw - bw;
          if (c === 0) c = compareNum(a.conf, b.conf, true);
          break;
        }
        default: c = a.index - b.index;
      }
      if (c !== 0) return c;
      return a.index - b.index;
    });
    return sorted;
  }

  function buildSnippet(text, query) {
    const t = text || '';
    if (!query) {
      return { head: t.slice(0, 120), mark: '', tail: t.length > 120 ? '…' : '' };
    }
    const idx = t.toLowerCase().indexOf(query);
    if (idx < 0) return { head: t.slice(0, 120), mark: '', tail: t.length > 120 ? '…' : '' };
    const start = Math.max(0, idx - 36);
    const end = Math.min(t.length, idx + query.length + 64);
    return {
      head: (start > 0 ? '…' : '') + t.slice(start, idx),
      mark: t.slice(idx, idx + query.length),
      tail: t.slice(idx + query.length, end) + (end < t.length ? '…' : ''),
    };
  }

  function labelChip(label) {
    if (label.code === 0) return h('span', { class: 'chip chip--neg', text: '负向' });
    if (label.code === 1) return h('span', { class: 'chip chip--pos', text: '正向' });
    if (label.text && label.text !== '—') return h('span', { class: 'chip chip--muted', text: label.text });
    return h('span', { class: 'muted', text: '—' });
  }

  function resultChip(row) {
    if (row.correct === true) return h('span', { class: 'chip chip--ok', text: '正确' });
    if (row.correct === false) return h('span', { class: 'chip chip--err', text: '错误' });
    return h('span', { class: 'muted', text: '—' });
  }

  function renderPredictions() {
    const stateBox = $('#pred-state');
    const wrap = $('#pred-tablewrap');
    const pager = $('#pred-pager');
    const p = state.predictions;

    if (busyGuard(stateBox)) {
      wrap.hidden = true;
      pager.hidden = true;
      return;
    }

    if (p.error) {
      wrap.hidden = true;
      pager.hidden = true;
      renderState(stateBox, {
        kind: 'error',
        title: '预测明细加载失败',
        message: p.error.message,
        detail: p.error.status ? 'HTTP ' + p.error.status : '',
        retry: loadPredictions,
      });
      return;
    }

    if (!p.loaded) {
      wrap.hidden = true;
      pager.hidden = true;
      renderState(stateBox, { kind: 'loading' });
      return;
    }

    if (!p.rows.length) {
      wrap.hidden = true;
      pager.hidden = true;
      renderState(stateBox, {
        kind: 'empty',
        title: '没有预测明细',
        message: '后端返回了空列表。请确认评测产物已生成并由 /api/predictions 暴露。',
        retry: loadPredictions,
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

    const tbody = $('#pred-tbody');
    clear(tbody);

    if (!pageRows.length) {
      wrap.hidden = true;
      pager.hidden = true;
      renderState(stateBox, {
        kind: 'empty',
        title: '没有符合筛选条件的记录',
        message: '当前筛选组合下没有匹配的行。',
        retry: resetFilters,
      });
      return;
    }

    const query = p.filters.q.trim().toLowerCase();
    pageRows.forEach((row) => {
      const snippet = buildSnippet(row.review, query);
      const tr = h('tr', {
        class: 'row' + (row.correct === false ? ' row--wrong' : ''),
        dataset: { index: String(row.index) },
      });

      const idBtn = h('button', {
        type: 'button',
        class: 'row-open',
        text: row.id,
        'aria-label': '查看 ' + row.id + ' 的完整评论与错误信息',
      });
      tr.appendChild(h('td', { class: 'c-id' }, idBtn));

      const snippetEl = h('span', { class: 'snippet' });
      if (snippet.head) snippetEl.appendChild(document.createTextNode(snippet.head));
      if (snippet.mark) snippetEl.appendChild(h('mark', { text: snippet.mark }));
      if (snippet.tail) snippetEl.appendChild(document.createTextNode(snippet.tail));
      if (!row.review) snippetEl.appendChild(h('span', { class: 'muted', text: '（空评论）' }));
      tr.appendChild(h('td', { class: 'c-review' }, snippetEl));

      tr.appendChild(h('td', { class: 'c-label' }, labelChip(row.label)));
      tr.appendChild(h('td', { class: 'c-pred' }, labelChip(row.pred)));

      const confCell = h('td', { class: 'c-conf' });
      if (row.conf === null) {
        confCell.appendChild(h('span', { class: 'muted', text: '—' }));
      } else {
        const bar = h('span', { class: 'conf' });
        const fill = h('span', { class: 'conf__fill' });
        fill.style.setProperty('--v', String(Math.max(0, Math.min(1, row.conf))));
        bar.appendChild(h('span', { class: 'conf__track' }, fill));
        bar.appendChild(h('span', { class: 'conf__num', text: fmt4(row.conf) }));
        confCell.appendChild(bar);
      }
      tr.appendChild(confCell);

      tr.appendChild(h('td', { class: 'c-lat' },
        row.latency === null ? h('span', { class: 'muted', text: '—' }) : h('span', { class: 'lat', text: fmtMs(row.latency) })));
      tr.appendChild(h('td', { class: 'c-res' }, resultChip(row)));

      tbody.appendChild(tr);
    });

    wrap.hidden = false;
    pager.hidden = false;

    const totalText = p.total !== null && p.total !== p.rows.length
      ? '（后端声明总数 ' + fmtInt(p.total) + '）'
      : '';
    const countEl = $('#pred-count');
    countEl.textContent = '筛选后 ' + fmtInt(view.length) + ' 条 / 共 ' + fmtInt(p.rows.length) + ' 条' + totalText +
      '，显示第 ' + fmtInt(start + 1) + '–' + fmtInt(start + pageRows.length) + ' 条';

    $('#pred-page').textContent = p.page + ' / ' + totalPages;
    $('#pred-prev').disabled = p.page <= 1;
    $('#pred-next').disabled = p.page >= totalPages;
  }

  function resetFilters() {
    const f = state.predictions.filters;
    f.q = ''; f.label = 'all'; f.pred = 'all'; f.correct = 'all'; f.slice = 'all'; f.sort = 'conf_desc';
    $('#f-q').value = '';
    $('#f-label').value = 'all';
    $('#f-pred').value = 'all';
    $('#f-correct').value = 'all';
    $('#f-slice').value = 'all';
    $('#f-sort').value = 'conf_desc';
    state.predictions.page = 1;
    renderPredictions();
  }

  /* ---------- 详情抽屉 ---------- */

  function openDialog(dlg) {
    if (!dlg) return;
    if (typeof dlg.showModal === 'function') {
      if (!dlg.open) dlg.showModal();
    } else {
      dlg.setAttribute('open', '');
    }
  }

  function closeDialog(dlg) {
    if (!dlg) return;
    if (typeof dlg.close === 'function' && dlg.open) dlg.close();
    else dlg.removeAttribute('open');
  }

  function openDetail(rowIndex) {
    const view = state.predictions.view;
    let pos = -1;
    for (let i = 0; i < view.length; i++) {
      if (view[i].index === rowIndex) { pos = i; break; }
    }
    if (pos < 0) return;
    state.detail.pos = pos;
    renderDetail(view[pos], pos, view.length);
    openDialog($('#detail-dialog'));
  }

  function stepDetail(delta) {
    const view = state.predictions.view;
    const next = state.detail.pos + delta;
    if (next < 0 || next >= view.length) return;
    state.detail.pos = next;
    renderDetail(view[next], next, view.length);
  }

  function renderDetail(row, pos, total) {
    $('#detail-title').textContent = row.id;
    $('#detail-pos').textContent = (pos + 1) + ' / ' + total;
    $('#detail-prev').disabled = pos <= 0;
    $('#detail-next').disabled = pos >= total - 1;

    const body = $('#detail-body');
    clear(body);

    const chips = h('div', { class: 'detail-chips' });
    chips.appendChild(h('span', { class: 'chip chip--muted', text: '真实 ' + row.label.text }));
    chips.appendChild(h('span', { class: 'chip chip--muted', text: '预测 ' + row.pred.text }));
    chips.appendChild(resultChip(row));
    if (row.slice) chips.appendChild(h('span', { class: 'chip chip--muted', text: SLICE_NAMES[row.slice] || row.slice }));
    body.appendChild(chips);

    const reviewBox = h('div');
    reviewBox.appendChild(h('p', { class: 'group-label', text: '完整评论' }));
    reviewBox.appendChild(h('p', { class: 'detail-review', text: row.review || '（空评论）' }));
    body.appendChild(reviewBox);

    if (row.probPos !== null) {
      const probBox = h('div');
      probBox.appendChild(h('p', { class: 'group-label', text: '正类概率（只读）' }));
      const bar = h('div', { class: 'probbar' });
      const track = h('div', { class: 'probbar__track' });
      const fill = h('span', { class: 'probbar__fill' });
      fill.style.width = (Math.max(0, Math.min(1, row.probPos)) * 100).toFixed(2) + '%';
      track.appendChild(fill);
      const threshold = state.overview ? state.overview.threshold : null;
      if (threshold !== null && threshold > 0 && threshold < 1) {
        const tick = h('span', { class: 'probbar__tick' });
        tick.style.left = (threshold * 100).toFixed(2) + '%';
        tick.title = '判定阈值 ' + threshold;
        track.appendChild(tick);
      }
      bar.appendChild(track);
      bar.appendChild(h('div', { class: 'probbar__legend' },
        h('span', { text: 'p(正向) = ' + fmt4(row.probPos) }),
        h('span', { text: 'p(负向) = ' + fmt4(row.probNeg) })));
      probBox.appendChild(bar);
      body.appendChild(probBox);
    }

    const dl = h('dl', { class: 'kv kv--compact' });
    appendKv(dl, '真实标签', row.label.text);
    appendKv(dl, '预测标签', row.pred.text);
    appendKv(dl, '置信度', row.conf === null ? null : fmt4(row.conf), 'is-num');
    appendKv(dl, '正类概率', row.probPos === null ? null : fmt4(row.probPos), 'is-num');
    appendKv(dl, '延迟', row.latency === null ? null : fmtMs(row.latency) + ' ms', 'is-num');
    appendKv(dl, '语言切片', row.slice ? (SLICE_NAMES[row.slice] || row.slice) : null);
    appendKv(dl, '否定标记', row.negation === null ? null : (row.negation ? '命中' : '未命中'));
    appendKv(dl, '转折标记', row.contrast === null ? null : (row.contrast ? '命中' : '未命中'));
    appendKv(dl, '错误类型', row.errorType);
    appendKv(dl, '原因标记', row.reasonTag);
    appendKv(dl, '复核状态', row.reviewStatus);
    appendKv(dl, '错误信息', row.errorMessage);

    const extraKeys = Object.keys(row.raw).filter((key) => {
      if (row.consumed.has(key)) return false;
      const value = row.raw[key];
      return typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean';
    });
    extraKeys.forEach((key) => {
      const value = row.raw[key];
      appendKv(dl, fieldLabel(key), typeof value === 'boolean' ? (value ? '是' : '否') : value,
        typeof value === 'number' ? 'is-num' : (looksMono(value) ? 'is-mono' : ''));
    });

    const infoBox = h('div');
    infoBox.appendChild(h('p', { class: 'group-label', text: '字段明细' }));
    infoBox.appendChild(dl);
    body.appendChild(infoBox);

    if (row.correct === false) {
      body.appendChild(h('p', { class: 'hint', text: '该条为预测错误样本。错误原因标记由后端规则给出，仅供人工复核。' }));
    }
  }

  /* ================================================================
   * 6. 分析：混淆矩阵 / 可靠性 / 风险—覆盖 / 切片 / 域外
   * ================================================================ */

  function orientConfusion(matrix, labels) {
    if (!Array.isArray(matrix) || matrix.length < 2) return null;
    const base = [0, 1].map((i) => [0, 1].map((j) => num(matrix[i] && matrix[i][j]) || 0));
    let order = [0, 1];
    let ordered = false;
    if (Array.isArray(labels) && labels.length >= 2) {
      const codes = labels.map(normalizeLabel);
      const negIdx = codes.findIndex((c) => c.code === 0);
      const posIdx = codes.findIndex((c) => c.code === 1);
      if (negIdx >= 0 && posIdx >= 0) { order = [negIdx, posIdx]; ordered = true; }
    }
    const out = [[0, 0], [0, 0]];
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) out[r][c] = base[order[r]][order[c]];
    }
    return { matrix: out, ordered: ordered };
  }

  function normalizeConfusion(raw) {
    if (!raw) return null;
    if (Array.isArray(raw)) {
      if (Array.isArray(raw[0])) return orientConfusion(raw, null);
      const m = [[0, 0], [0, 0]];
      let hit = false;
      raw.forEach((entry) => {
        if (!isObj(entry)) return;
        const t = num(pick(entry, 'true_label', 'label', 'true', 'y_true', 'actual'));
        const p = num(pick(entry, 'pred_label', 'prediction', 'pred', 'y_pred', 'predicted'));
        const c = num(pick(entry, 'count', 'n', 'value'));
        if (t === null || p === null || t < 0 || t > 1 || p < 0 || p > 1) return;
        m[t][p] += c === null ? 0 : c;
        hit = true;
      });
      return hit ? orientConfusion(m, null) : null;
    }
    if (!isObj(raw)) return null;
    const matrix = pick(raw, 'matrix', 'confusion_matrix', 'values', 'counts');
    const labels = firstArray(raw, ['labels', 'class_labels', 'classes']);
    if (Array.isArray(matrix) && Array.isArray(matrix[0])) return orientConfusion(matrix, labels);
    const tn = num(pick(raw, 'tn', 'true_negative', 'true_negatives'));
    const fp = num(pick(raw, 'fp', 'false_positive', 'false_positives'));
    const fn = num(pick(raw, 'fn', 'false_negative', 'false_negatives'));
    const tp = num(pick(raw, 'tp', 'true_positive', 'true_positives'));
    if (tn !== null || fp !== null || fn !== null || tp !== null) {
      return orientConfusion([[tn || 0, fp || 0], [fn || 0, tp || 0]], labels);
    }
    return null;
  }

  function normalizeReliability(raw) {
    if (!raw) return null;
    const src = isObj(raw) ? raw : {};
    const nBins = num(pick(src, 'n_bins', 'num_bins', 'bins_count'));
    const edges = firstArray(src, ['bin_edges', 'edges', 'boundaries']);
    let bins = [];

    const objBins = Array.isArray(raw) ? raw : firstArray(src, ['bins', 'data', 'points', 'items']);
    if (objBins && objBins.length && isObj(objBins[0])) {
      bins = objBins.map((b, i) => {
        const count = num(pick(b, 'count', 'n', 'n_samples', 'samples'));
        let acc = num(pick(b, 'accuracy', 'acc', 'observed_accuracy', 'correct_rate', 'empirical_accuracy'));
        if (acc === null) {
          const sum = num(pick(b, 'correct_sum', 'n_correct', 'sum_correct'));
          if (sum !== null && count) acc = sum / count;
        }
        const conf = num(pick(b, 'confidence', 'mean_confidence', 'avg_confidence', 'conf', 'mean_conf'));
        let lower = num(pick(b, 'lower', 'bin_lower', 'start', 'lo', 'left'));
        let upper = num(pick(b, 'upper', 'bin_upper', 'end', 'hi', 'right'));
        const center = num(pick(b, 'center', 'bin_center', 'midpoint'));
        if (lower === null && edges && edges.length > i) lower = num(edges[i]);
        if (upper === null && edges && edges.length > i + 1) upper = num(edges[i + 1]);
        if (lower !== null && upper === null && nBins) upper = lower + 1 / nBins;
        return { count: count, acc: acc, conf: conf, lower: lower, upper: upper, center: center };
      });
    } else {
      const counts = firstArray(src, ['counts', 'bin_counts', 'n']);
      const accs = firstArray(src, ['accuracies', 'accuracy', 'acc', 'bin_accuracy']);
      const confs = firstArray(src, ['confidences', 'confidence', 'mean_confidences', 'bin_confidence']);
      const len = Math.max(counts ? counts.length : 0, accs ? accs.length : 0);
      if (!len) return null;
      for (let i = 0; i < len; i++) {
        bins.push({
          count: counts ? num(counts[i]) : null,
          acc: accs ? num(accs[i]) : null,
          conf: confs ? num(confs[i]) : null,
          lower: edges && edges.length > i ? num(edges[i]) : null,
          upper: edges && edges.length > i + 1 ? num(edges[i + 1]) : null,
          center: null,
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
    return { bins: bins, nBins: nBins, inferred: inferred };
  }

  function normalizeRiskCoverage(raw) {
    if (!raw) return null;
    const src = isObj(raw) ? raw : {};
    let points = Array.isArray(raw) ? raw : firstArray(src, ['points', 'curve', 'data', 'items', 'rows']);

    if (!points && Array.isArray(src.coverage)) {
      const cov = src.coverage;
      const risk = firstArray(src, ['risk', 'risks', 'error_rate']);
      const thr = firstArray(src, ['threshold', 'thresholds', 'conf_threshold']);
      points = cov.map((c, i) => ({
        coverage: c,
        risk: risk ? risk[i] : null,
        threshold: thr ? thr[i] : null,
      }));
    }
    if (!points || !points.length) return null;

    const out = points.map((p) => {
      if (!isObj(p)) return null;
      const coverage = num(pick(p, 'coverage', 'cov', 'x'));
      let risk = num(pick(p, 'risk', 'error_rate', 'error', 'y'));
      const threshold = num(pick(p, 'threshold', 'conf_threshold', 't'));
      if (risk === null) {
        const errors = num(pick(p, 'errors', 'n_errors'));
        const n = num(pick(p, 'n', 'count', 'n_samples'));
        if (errors !== null && n) risk = errors / n;
      }
      if (coverage === null || risk === null) return null;
      return { coverage: coverage, risk: risk, threshold: threshold };
    }).filter(Boolean);

    if (!out.length) return null;
    out.sort((a, b) => a.coverage - b.coverage);

    const op = firstObj(src, ['operating_point', 'current', 'current_point']);
    let operating = null;
    if (op) {
      const coverage = num(pick(op, 'coverage', 'cov', 'x'));
      const risk = num(pick(op, 'risk', 'error_rate', 'y'));
      const threshold = num(pick(op, 'threshold', 'conf_threshold', 't'));
      if (coverage !== null && risk !== null) operating = { coverage: coverage, risk: risk, threshold: threshold };
    }
    if (!operating) {
      for (let i = 0; i < out.length; i++) {
        if (out[i].threshold !== null && Math.abs(out[i].threshold - 0.5) < 1e-6) { operating = out[i]; break; }
      }
    }
    return { points: out, operating: operating };
  }

  function normalizeSlices(raw) {
    if (!raw) return [];
    let entries = [];
    if (Array.isArray(raw)) {
      entries = raw.map((item, i) => ({ key: str(pick(item, 'slice', 'name', 'key')) || ('slice_' + i), value: item }));
    } else if (isObj(raw)) {
      entries = Object.keys(raw).map((key) => ({ key: key, value: raw[key] }));
    }
    return entries.map((entry) => {
      const v = isObj(entry.value) ? entry.value : {};
      const name = str(pick(v, 'slice', 'name', 'key')) || entry.key;
      return {
        key: entry.key,
        name: SLICE_NAMES[name] || name,
        rawName: name,
        n: num(pick(v, 'n', 'n_samples', 'count', 'num_samples')),
        accuracy: num(pick(v, 'accuracy', 'acc')),
        macroF1: num(pick(v, 'macro_f1', 'macroF1')),
        negRecall: num(pick(v, 'negative_recall', 'recall_negative')),
        posRecall: num(pick(v, 'positive_recall', 'recall_positive')),
        ece: num(pick(v, 'ece')),
        errors: num(pick(v, 'n_errors', 'errors', 'error_count')),
        sufficient: toBool(pick(v, 'sufficient_sample', 'sufficient', 'reliable')),
        notes: toStrings(pick(v, 'notes', 'note', 'warning')),
      };
    });
  }

  function normalizeOodEntry(key, value) {
    if (!isObj(value)) {
      const text = str(value);
      return text ? { key: key, name: OOD_NAMES[key] || key, metrics: {}, notes: [text], reference: null, rows: [], source: null } : null;
    }
    return {
      key: key,
      name: str(pick(value, 'name', 'title', 'label', 'dataset')) || OOD_NAMES[key] || key,
      metrics: {
        n: num(pick(value, 'n_samples', 'num_samples', 'n', 'count', 'rows')),
        accuracy: num(pick(value, 'accuracy', 'acc')),
        macroF1: num(pick(value, 'macro_f1', 'macroF1')),
        negRecall: num(pick(value, 'negative_recall', 'recall_negative')),
        posRecall: num(pick(value, 'positive_recall', 'recall_positive')),
        ece: num(pick(value, 'ece')),
        errors: num(pick(value, 'n_errors', 'errors', 'error_count')),
      },
      notes: toStrings(pick(value, 'notes', 'note', 'comment', 'comments', 'disclaimer', 'conclusion', 'summary')),
      reference: firstObj(value, ['internal_test_reference', 'internal_reference', 'reference']),
      rows: firstArray(value, ['rows', 'items', 'predictions', 'samples', 'cases']) || [],
      source: str(pick(value, 'source', 'origin', 'path', 'csv', 'dataset_path')),
    };
  }

  function normalizeOod(root) {
    const containers = ['ood', 'out_of_domain', 'ood_diagnostics', 'external', 'external_diagnostics', 'diagnostics', 'domain_shift', 'transfer'];
    let entries = [];
    for (let i = 0; i < containers.length; i++) {
      const value = root[containers[i]];
      if (!value) continue;
      if (Array.isArray(value)) {
        entries = value.map((item, idx) => ({ key: str(pick(item, 'key', 'name', 'id')) || ('entry_' + idx), value: item }));
      } else if (isObj(value)) {
        const looksLikeEntry = ['n_samples', 'accuracy', 'macro_f1', 'n', 'num_samples'].some((k) => k in value);
        if (looksLikeEntry) entries = [{ key: containers[i], value: value }];
        else entries = Object.keys(value).map((k) => ({ key: k, value: value[k] }));
      }
      if (entries.length) break;
    }
    if (!entries.length) {
      ['maide', 'sample', 'official_sample', 'kaggle', 'online_shopping'].forEach((k) => {
        if (root[k]) entries.push({ key: k, value: root[k] });
      });
    }
    return entries.map((e) => normalizeOodEntry(e.key, e.value)).filter(Boolean);
  }

  function parseAnalysis(raw) {
    const root = unwrap(raw);
    if (!isObj(root)) return null;
    return {
      raw: root,
      confusion: normalizeConfusion(pick(root, 'confusion_matrix', 'confusion', 'cm', 'confusionMatrix')),
      reliability: normalizeReliability(pick(root, 'reliability', 'reliability_diagram', 'calibration_curve', 'reliability_bins')),
      riskCoverage: normalizeRiskCoverage(pick(root, 'risk_coverage', 'risk_coverage_curve', 'riskCoverage', 'rc_curve')),
      slices: normalizeSlices(pick(root, 'slices', 'slice_metrics', 'language_slices')),
      slicesNote: str(pick(root, 'rule_disclaimer', 'slice_disclaimer', 'slices_note', 'slices_disclaimer')),
      ood: normalizeOod(root),
    };
  }

  function setChartMeta(container, capEl, visible) {
    if (capEl) capEl.hidden = !visible;
    const figure = container && container.closest ? container.closest('figure') : null;
    if (!figure) return;
    const details = figure.querySelector('.datatable');
    if (details) details.hidden = !visible;
  }

  /* ---------- 图表：混淆矩阵 ---------- */

  function renderConfusion(container, capEl, tableEl, cm) {
    clear(container);
    clear(tableEl);
    if (!cm) {
      capEl.textContent = '';
      setChartMeta(container, capEl, false);
      renderState(container, { kind: 'empty', compact: true, title: '未提供混淆矩阵', message: '/api/analysis 未包含可识别的 confusion_matrix 字段。' });
      return;
    }
    setChartMeta(container, capEl, true);

    const m = cm.matrix;
    const rowTotals = [m[0][0] + m[0][1], m[1][0] + m[1][1]];
    const colTotals = [m[0][0] + m[1][0], m[0][1] + m[1][1]];
    const max = Math.max(1, m[0][0], m[0][1], m[1][0], m[1][1]);
    const classNames = ['负向 (0)', '正向 (1)'];

    const W = 430;
    const left = 116;
    const top = 58;
    const cell = 120;
    const gap = 6;
    const H = top + cell * 2 + gap + 44;

    const svg = s('svg', {
      viewBox: '0 0 ' + W + ' ' + H,
      role: 'img',
      'aria-labelledby': 'cm-title cm-desc',
    });
    svg.appendChild(s('title', { id: 'cm-title' }, '混淆矩阵：行是真实标签，列是预测标签'));
    svg.appendChild(s('desc', { id: 'cm-desc' },
      '真实负向预测为负向 ' + m[0][0] + ' 条，误判为正向 ' + m[0][1] + ' 条；真实正向预测为正向 ' + m[1][1] + ' 条，误判为负向 ' + m[1][0] + ' 条。'));

    svg.appendChild(s('text', { class: 'svg-label', x: left + cell + gap / 2, y: 18, 'text-anchor': 'middle' }, '预测类别'));
    svg.appendChild(s('text', { class: 'svg-label', x: 20, y: top + cell + gap / 2, 'text-anchor': 'middle', transform: 'rotate(-90 20 ' + (top + cell + gap / 2) + ')' }, '真实类别'));

    for (let c = 0; c < 2; c++) {
      svg.appendChild(s('text', {
        class: 'svg-axis', x: left + c * (cell + gap) + cell / 2, y: top - 12, 'text-anchor': 'middle',
      }, classNames[c]));
    }
    for (let r = 0; r < 2; r++) {
      svg.appendChild(s('text', {
        class: 'svg-axis', x: left - 12, y: top + r * (cell + gap) + cell / 2 + 4, 'text-anchor': 'end',
      }, classNames[r]));
    }

    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        const value = m[r][c];
        const isDiag = r === c;
        const alpha = 0.08 + 0.72 * (value / max);
        const x = left + c * (cell + gap);
        const y = top + r * (cell + gap);
        const group = s('g');
        group.appendChild(s('title', null,
          '真实 ' + classNames[r] + ' → 预测 ' + classNames[c] + '：' + value + ' 条' +
          (rowTotals[r] ? '（占该行 ' + ((value / rowTotals[r]) * 100).toFixed(1) + '%）' : '')));

        group.appendChild(s('rect', {
          x: x, y: y, width: cell, height: cell, rx: 8,
          fill: isDiag ? '#1c4e80' : '#b3261e',
          'fill-opacity': alpha.toFixed(3),
          stroke: isDiag ? '#1c4e80' : '#b3261e',
          'stroke-opacity': 0.25,
        }));

        const textColor = alpha > 0.52 ? '#ffffff' : '#15181c';
        const subColor = alpha > 0.52 ? 'rgba(255,255,255,0.86)' : '#474d55';
        group.appendChild(s('text', {
          class: 'svg-big', x: x + cell / 2, y: y + cell / 2 + 4, 'text-anchor': 'middle', fill: textColor,
        }, String(value)));
        const shareText = rowTotals[r] ? ((value / rowTotals[r]) * 100).toFixed(1) + '%' : '—';
        group.appendChild(s('text', {
          class: 'svg-small', x: x + cell / 2, y: y + cell / 2 + 26, 'text-anchor': 'middle', fill: subColor,
        }, isDiag ? '正确 · ' + shareText : '误判 · ' + shareText));

        svg.appendChild(group);
      }
    }

    const legendY = top + cell * 2 + gap + 24;
    svg.appendChild(s('rect', { x: left, y: legendY - 9, width: 10, height: 10, rx: 2, fill: '#1c4e80' }));
    svg.appendChild(s('text', { class: 'svg-axis', x: left + 16, y: legendY }, '预测正确'));
    svg.appendChild(s('rect', { x: left + 92, y: legendY - 9, width: 10, height: 10, rx: 2, fill: '#b3261e' }));
    svg.appendChild(s('text', { class: 'svg-axis', x: left + 108, y: legendY }, '预测错误'));

    container.appendChild(svg);

    capEl.textContent = '行是真实标签，列是预测标签；每格下方为占该行（真实类别）的比例。' +
      (cm.ordered ? '类别顺序来自后端 labels 字段。' : '后端未提供类别顺序，此处按 负向 (0)、正向 (1) 排列。');

    const table = h('table', { class: 'minitable' });
    table.appendChild(h('thead', null, h('tr', null,
      h('th', { scope: 'col', text: '真实 \\ 预测' }),
      h('th', { scope: 'col', text: classNames[0] }),
      h('th', { scope: 'col', text: classNames[1] }),
      h('th', { scope: 'col', text: '合计' }))));
    const tb = h('tbody');
    for (let r = 0; r < 2; r++) {
      tb.appendChild(h('tr', null,
        h('th', { scope: 'row', text: classNames[r] }),
        h('td', { text: fmtInt(m[r][0]) }),
        h('td', { text: fmtInt(m[r][1]) }),
        h('td', { text: fmtInt(rowTotals[r]) })));
    }
    tb.appendChild(h('tr', null,
      h('th', { scope: 'row', text: '合计' }),
      h('td', { text: fmtInt(colTotals[0]) }),
      h('td', { text: fmtInt(colTotals[1]) }),
      h('td', { text: fmtInt(colTotals[0] + colTotals[1]) })));
    table.appendChild(tb);
    tableEl.appendChild(table);
  }

  /* ---------- 图表：可靠性图 ---------- */

  function niceMax(v) {
    if (!(v > 0)) return 0.1;
    const exp = Math.pow(10, Math.floor(Math.log10(v)));
    const f = v / exp;
    const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
    return nice * exp;
  }

  function renderReliability(container, capEl, tableEl, rel) {
    clear(container);
    clear(tableEl);
    if (!rel) {
      capEl.textContent = '';
      setChartMeta(container, capEl, false);
      renderState(container, { kind: 'empty', compact: true, title: '未提供可靠性数据', message: '/api/analysis 未包含可识别的 reliability 字段。' });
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
    if (!Number.isFinite(d0) || !Number.isFinite(d1) || d1 <= d0) { d0 = 0.5; d1 = 1; }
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

    const sx = (v) => x0 + ((v - d0) / (d1 - d0)) * (x1 - x0);
    const sy = (v) => yBot - v * (yBot - yTop);

    const svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-labelledby': 'rel-title rel-desc' });
    svg.appendChild(s('title', { id: 'rel-title' }, '可靠性图：各置信度分箱的实际准确率'));
    const usableBins = bins.filter((b) => b.acc !== null && b.count !== 0);
    svg.appendChild(s('desc', { id: 'rel-desc' },
      '共 ' + bins.length + ' 个分箱，其中 ' + usableBins.length + ' 个有样本；虚线为理想校准。'));

    [0, 0.25, 0.5, 0.75, 1].forEach((tick) => {
      svg.appendChild(s('line', { class: 'svg-grid', x1: x0, x2: x1, y1: sy(tick), y2: sy(tick) }));
      svg.appendChild(s('text', { class: 'svg-axis', x: x0 - 8, y: sy(tick) + 4, 'text-anchor': 'end' }, tick.toFixed(2)));
    });

    const step = (d1 - d0) > 0.6 ? 0.2 : 0.1;
    for (let v = d0; v <= d1 + 1e-9; v += step) {
      svg.appendChild(s('line', { class: 'svg-axis-line', x1: sx(v), x2: sx(v), y1: yBot, y2: yBot + 5 }));
      svg.appendChild(s('text', { class: 'svg-axis', x: sx(v), y: yBot + 19, 'text-anchor': 'middle' }, v.toFixed(2)));
    }

    const idealStart = Math.max(d0, 0.5);
    svg.appendChild(s('line', { class: 'svg-ideal', x1: sx(idealStart), y1: sy(idealStart), x2: sx(d1), y2: sy(d1) }));
    svg.appendChild(s('text', {
      class: 'svg-axis svg-halo', x: sx(idealStart) + 6, y: sy(idealStart) - 8, 'text-anchor': 'start',
    }, '理想校准'));

    const maxCount = Math.max(1, ...bins.map((b) => (b.count === null ? 0 : b.count)));
    bins.forEach((b) => {
      if (b.lower === null || b.upper === null) return;
      const bx = Math.max(x0, sx(b.lower));
      const bw = Math.max(1, Math.min(x1, sx(b.upper)) - bx - 1);
      if (b.count !== 0 && b.acc !== null) {
        const by = sy(Math.max(0, Math.min(1, b.acc)));
        const rect = s('rect', {
          class: 'svg-bar', x: bx, y: by, width: bw, height: Math.max(0, yBot - by), rx: 2,
        });
        rect.appendChild(s('title', null,
          '置信度 ' + b.lower.toFixed(3) + '–' + b.upper.toFixed(3) +
          '：准确率 ' + (b.acc === null ? '—' : b.acc.toFixed(3)) +
          '，样本 ' + (b.count === null ? '—' : b.count) + ' 条'));
        svg.appendChild(rect);
      }
      if (b.count !== null && b.count > 0) {
        const ch = (b.count / maxCount) * (stripBot - stripTop);
        svg.appendChild(s('rect', {
          class: 'svg-bar--muted', x: bx, y: stripBot - ch, width: bw, height: ch, rx: 1,
        }));
      }
    });

    svg.appendChild(s('line', { class: 'svg-axis-line', x1: x0, x2: x1, y1: yBot, y2: yBot }));
    svg.appendChild(s('line', { class: 'svg-axis-line', x1: x0, x2: x1, y1: stripBot, y2: stripBot }));
    svg.appendChild(s('text', { class: 'svg-axis', x: x0, y: stripTop - 12 }, '各箱样本数（最高 ' + fmtInt(maxCount) + ' 条）'));
    svg.appendChild(s('text', { class: 'svg-label', x: (x0 + x1) / 2, y: H - 12, 'text-anchor': 'middle' }, '预测类别置信度'));
    svg.appendChild(s('text', {
      class: 'svg-label', x: 16, y: (yTop + yBot) / 2, 'text-anchor': 'middle',
      transform: 'rotate(-90 16 ' + (yTop + yBot) / 2 + ')',
    }, '实际准确率'));

    container.appendChild(svg);

    capEl.textContent = '柱高为各分箱的实际准确率，虚线为理想校准；下方灰色条为箱内样本数。' +
      (rel.nBins ? '分箱数 ' + rel.nBins + '（等宽）。' : '') +
      (rel.inferred ? '后端未提供分箱边界，横轴位置按等宽区间推断。' : '');

    const table = h('table', { class: 'minitable' });
    table.appendChild(h('thead', null, h('tr', null,
      h('th', { scope: 'col', text: '区间' }),
      h('th', { scope: 'col', text: '样本数' }),
      h('th', { scope: 'col', text: '准确率' }),
      h('th', { scope: 'col', text: '平均置信度' }))));
    const tb = h('tbody');
    bins.forEach((b) => {
      const rangeText = b.lower !== null && b.upper !== null
        ? b.lower.toFixed(3) + '–' + b.upper.toFixed(3)
        : '—';
      tb.appendChild(h('tr', null,
        h('th', { scope: 'row', text: rangeText }),
        h('td', { text: b.count === null ? '—' : fmtInt(b.count) }),
        h('td', { text: b.acc === null ? '—' : fmt4(b.acc) }),
        h('td', { text: b.conf === null ? '—' : fmt4(b.conf) })));
    });
    table.appendChild(tb);
    tableEl.appendChild(table);
  }

  /* ---------- 图表：风险—覆盖 ---------- */

  function renderRiskCoverage(container, capEl, tableEl, rc) {
    clear(container);
    clear(tableEl);
    if (!rc) {
      capEl.textContent = '';
      setChartMeta(container, capEl, false);
      renderState(container, { kind: 'empty', compact: true, title: '未提供风险—覆盖数据', message: '/api/analysis 未包含可识别的 risk_coverage 字段。' });
      return;
    }
    setChartMeta(container, capEl, true);

    const pts = rc.points;
    const maxRisk = Math.max.apply(null, pts.map((p) => p.risk));
    const yMax = niceMax(maxRisk);

    const W = 460;
    const H = 336;
    const x0 = 56;
    const x1 = 446;
    const yTop = 18;
    const yBot = 282;

    const sx = (v) => x0 + v * (x1 - x0);
    const sy = (v) => yBot - (v / yMax) * (yBot - yTop);

    const svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-labelledby': 'rc-title rc-desc' });
    svg.appendChild(s('title', { id: 'rc-title' }, '风险—覆盖曲线'));
    svg.appendChild(s('desc', { id: 'rc-desc' },
      '共 ' + pts.length + ' 个点；覆盖率从 ' + pts[0].coverage.toFixed(2) + ' 到 ' +
      pts[pts.length - 1].coverage.toFixed(2) + '，风险最高 ' + maxRisk.toFixed(4) + '。'));

    const tickCount = 4;
    for (let i = 0; i <= tickCount; i++) {
      const v = (yMax / tickCount) * i;
      svg.appendChild(s('line', { class: 'svg-grid', x1: x0, x2: x1, y1: sy(v), y2: sy(v) }));
      svg.appendChild(s('text', { class: 'svg-axis', x: x0 - 8, y: sy(v) + 4, 'text-anchor': 'end' }, v.toFixed(yMax < 0.1 ? 3 : 2)));
    }
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      svg.appendChild(s('line', { class: 'svg-axis-line', x1: sx(v), x2: sx(v), y1: yBot, y2: yBot + 5 }));
      svg.appendChild(s('text', { class: 'svg-axis', x: sx(v), y: yBot + 19, 'text-anchor': 'middle' }, v.toFixed(2)));
    });

    const path = pts.map((p, i) => (i === 0 ? 'M' : 'L') + sx(p.coverage).toFixed(2) + ' ' + sy(p.risk).toFixed(2)).join(' ');
    svg.appendChild(s('path', { class: 'svg-line', d: path }));

    if (pts.length <= 60) {
      pts.forEach((p) => {
        const dot = s('circle', { class: 'svg-dot', cx: sx(p.coverage), cy: sy(p.risk), r: 2.4 });
        dot.appendChild(s('title', null,
          '覆盖率 ' + p.coverage.toFixed(3) + '，风险 ' + p.risk.toFixed(4) +
          (p.threshold === null ? '' : '，阈值 ' + p.threshold)));
        svg.appendChild(dot);
      });
    }

    const last = pts[pts.length - 1];
    if (last.coverage >= 0.99) {
      svg.appendChild(s('text', {
        class: 'svg-axis', x: sx(last.coverage) - 6, y: sy(last.risk) - 10, 'text-anchor': 'end',
      }, '全覆盖'));
    }

    if (rc.operating) {
      const op = rc.operating;
      svg.appendChild(s('circle', { class: 'svg-dot--op', cx: sx(op.coverage), cy: sy(op.risk), r: 5 }));
      svg.appendChild(s('text', {
        class: 'svg-axis', x: sx(op.coverage) - 10, y: sy(op.risk) - 10, 'text-anchor': 'end',
      }, op.threshold === null ? '当前工作点' : '阈值 ' + op.threshold + '（只读标记）'));
    }

    svg.appendChild(s('line', { class: 'svg-axis-line', x1: x0, x2: x1, y1: yBot, y2: yBot }));
    svg.appendChild(s('text', { class: 'svg-label', x: (x0 + x1) / 2, y: H - 12, 'text-anchor': 'middle' }, '覆盖率（保留样本比例）'));
    svg.appendChild(s('text', {
      class: 'svg-label', x: 16, y: (yTop + yBot) / 2, 'text-anchor': 'middle',
      transform: 'rotate(-90 16 ' + (yTop + yBot) / 2 + ')',
    }, '风险（错误率）'));

    container.appendChild(svg);

    capEl.textContent = '按置信度从高到低保留样本：横轴为保留比例，纵轴为保留样本中的错误率，曲线越低越好。' +
      (rc.operating ? '红圈为后端标注的当前工作点，仅作位置标记，界面不提供阈值调节。' : '界面不提供阈值调节。');

    const table = h('table', { class: 'minitable' });
    table.appendChild(h('thead', null, h('tr', null,
      h('th', { scope: 'col', text: '覆盖率' }),
      h('th', { scope: 'col', text: '风险' }),
      h('th', { scope: 'col', text: '阈值' }))));
    const tb = h('tbody');
    pts.forEach((p) => {
      tb.appendChild(h('tr', null,
        h('th', { scope: 'row', text: p.coverage.toFixed(3) }),
        h('td', { text: p.risk.toFixed(4) }),
        h('td', { text: p.threshold === null ? '—' : String(p.threshold) })));
    });
    table.appendChild(tb);
    tableEl.appendChild(table);
  }

  /* ---------- 切片表 ---------- */

  function renderSlices(a) {
    const body = $('#slices-body');
    const note = $('#slices-note');
    clear(body);
    note.textContent = a.slicesNote ||
      '切片由后端规则给出，仅用于同一模型改动前后的相对比较；样本不足的切片已在表中标注。';

    if (!a.slices.length) {
      renderState(body, { kind: 'empty', compact: true, title: '未提供切片分析', message: '/api/analysis 未包含 slices 字段。' });
      return;
    }

    const wrap = h('div', { class: 'slices__table' });
    const table = h('table');
    table.appendChild(h('thead', null, h('tr', null,
      h('th', { scope: 'col', text: '切片' }),
      h('th', { scope: 'col', text: '样本数' }),
      h('th', { scope: 'col', text: 'Accuracy' }),
      h('th', { scope: 'col', text: 'Macro-F1' }),
      h('th', { scope: 'col', text: '负类召回' }),
      h('th', { scope: 'col', text: '正类召回' }),
      h('th', { scope: 'col', text: 'ECE' }),
      h('th', { scope: 'col', text: '错误数' }),
      h('th', { scope: 'col', text: '说明' }))));

    const tb = h('tbody');
    a.slices.forEach((sl) => {
      const classes = [];
      if (sl.rawName === 'overall') classes.push('is-reference');
      if (sl.sufficient === false) classes.push('is-insufficient');
      const tr = h('tr', { class: classes.join(' ') });
      tr.appendChild(h('th', { scope: 'row' },
        h('span', { text: sl.name }),
        sl.sufficient === false ? h('span', { class: 'chip chip--warn', text: '样本不足', style: 'margin-left:.5em' }) : null));
      tr.appendChild(h('td', { text: fmtInt(sl.n) }));
      tr.appendChild(h('td', { text: fmt4(sl.accuracy) }));
      tr.appendChild(h('td', { text: fmt4(sl.macroF1) }));
      tr.appendChild(h('td', { text: fmt4(sl.negRecall) }));
      tr.appendChild(h('td', { text: fmt4(sl.posRecall) }));
      tr.appendChild(h('td', { text: fmt4(sl.ece) }));
      tr.appendChild(h('td', { text: fmtInt(sl.errors) }));
      tr.appendChild(h('td', { class: 'notes-cell', text: sl.notes.join('；') }));
      tb.appendChild(tr);
    });
    table.appendChild(tb);
    wrap.appendChild(table);
    body.appendChild(wrap);
  }

  function renderAnalysis() {
    const busyBox = $('#analysis-busy');
    if (state.busy) {
      state.pendingRender = true;
      busyBox.hidden = false;
      return;
    }
    busyBox.hidden = true;

    const targets = [
      $('#chart-confusion'), $('#chart-reliability'), $('#chart-risk'),
    ];
    const caps = [$('#cap-confusion'), $('#cap-reliability'), $('#cap-risk')];
    const tables = [$('#table-confusion'), $('#table-reliability'), $('#table-risk')];

    if (state.analysisError) {
      caps.forEach((c, i) => {
        c.textContent = '';
        setChartMeta(targets[i], c, false);
      });
      tables.forEach((t) => clear(t));
      targets.forEach((box) => renderState(box, {
        kind: 'error',
        compact: true,
        title: '分析数据加载失败',
        message: state.analysisError.message,
        retry: loadAnalysis,
      }));
      renderState($('#slices-body'), {
        kind: 'error', compact: true, title: '切片分析不可用', message: state.analysisError.message, retry: loadAnalysis,
      });
      return;
    }

    if (!state.analysis) {
      targets.forEach((box, i) => {
        setChartMeta(box, caps[i], false);
        renderState(box, { kind: 'loading' });
      });
      renderState($('#slices-body'), { kind: 'loading' });
      return;
    }

    const a = state.analysis;
    renderConfusion(targets[0], caps[0], tables[0], a.confusion);
    renderReliability(targets[1], caps[1], tables[1], a.reliability);
    renderRiskCoverage(targets[2], caps[2], tables[2], a.riskCoverage);
    renderSlices(a);
  }

  /* ---------- 域外诊断 ---------- */

  function renderOod() {
    const stateBox = $('#ood-state');
    const body = $('#ood-body');

    if (busyGuard(stateBox)) { body.hidden = true; return; }

    if (state.analysisError) {
      body.hidden = true;
      renderState(stateBox, {
        kind: 'error',
        title: '域外诊断数据加载失败',
        message: state.analysisError.message,
        retry: loadAnalysis,
      });
      return;
    }

    if (!state.analysis) {
      body.hidden = true;
      renderState(stateBox, { kind: 'loading' });
      return;
    }

    const entries = state.analysis.ood;
    if (!entries.length) {
      body.hidden = true;
      renderState(stateBox, {
        kind: 'empty',
        title: '没有域外诊断数据',
        message: '/api/analysis 未包含 ood（或同类）字段。',
        retry: loadAnalysis,
      });
      return;
    }

    clear(stateBox);
    clear(body);
    body.hidden = false;

    entries.forEach((entry) => {
      const card = h('article', { class: 'card ood-card' });
      const head = h('div', { class: 'ood-card__head' });
      head.appendChild(h('h3', { class: 'ood-card__name', text: entry.name }));
      head.appendChild(h('span', { class: 'chip chip--warn', text: '仅作诊断' }));
      card.appendChild(head);

      if (entry.source) card.appendChild(h('p', { class: 'card__hint mono', text: entry.source }));

      const metricDefs = [
        ['样本数', entry.metrics.n === null ? null : fmtInt(entry.metrics.n)],
        ['Accuracy', entry.metrics.accuracy === null ? null : fmt4(entry.metrics.accuracy)],
        ['Macro-F1', entry.metrics.macroF1 === null ? null : fmt4(entry.metrics.macroF1)],
        ['负类召回', entry.metrics.negRecall === null ? null : fmt4(entry.metrics.negRecall)],
        ['正类召回', entry.metrics.posRecall === null ? null : fmt4(entry.metrics.posRecall)],
        ['ECE', entry.metrics.ece === null ? null : fmt4(entry.metrics.ece)],
        ['错误数', entry.metrics.errors === null ? null : fmtInt(entry.metrics.errors)],
      ].filter((pair) => pair[1] !== null);

      if (metricDefs.length) {
        const grid = h('div', { class: 'ood-card__metrics' });
        metricDefs.forEach((pair) => {
          grid.appendChild(h('div', null,
            h('p', { class: 'ood-metric__label', text: pair[0] }),
            h('p', { class: 'ood-metric__value', text: pair[1] })));
        });
        card.appendChild(grid);
      } else {
        card.appendChild(h('p', { class: 'card__hint', text: '该条目未提供可展示的指标字段。' }));
      }

      if (entry.notes.length) {
        const ul = h('ul', { class: 'ood-card__notes' });
        entry.notes.forEach((n) => ul.appendChild(h('li', { text: n })));
        card.appendChild(ul);
      }

      if (entry.reference) {
        const ref = entry.reference;
        const parts = [];
        const rn = num(pick(ref, 'n_samples', 'num_samples', 'n'));
        const racc = num(pick(ref, 'accuracy', 'acc'));
        const rf1 = num(pick(ref, 'macro_f1', 'macroF1'));
        if (rn !== null) parts.push(fmtInt(rn) + ' 条');
        if (racc !== null) parts.push('Accuracy ' + fmt4(racc));
        if (rf1 !== null) parts.push('Macro-F1 ' + fmt4(rf1));
        card.appendChild(h('p', { class: 'ood-reference' },
          h('strong', { text: '参考（内部留出集，不参与诊断结论）：' }),
          parts.length ? parts.join(' · ') : '后端提供了参考对象，但未包含可识别字段。'));
      }

      if (entry.rows.length) {
        const wrap = h('div', { class: 'ood-rows' });
        const table = h('table', { class: 'minitable' });
        table.appendChild(h('thead', null, h('tr', null,
          h('th', { scope: 'col', text: 'ID' }),
          h('th', { scope: 'col', text: '真实' }),
          h('th', { scope: 'col', text: '预测' }),
          h('th', { scope: 'col', text: '置信度' }))));
        const tb = h('tbody');
        entry.rows.slice(0, 12).forEach((row) => {
          if (!isObj(row)) return;
          tb.appendChild(h('tr', null,
            h('th', { scope: 'row', text: str(pick(row, 'id', 'sample_id')) || '—' }),
            h('td', { text: normalizeLabel(pick(row, 'label', 'true_label')).text }),
            h('td', { text: normalizeLabel(pick(row, 'prediction', 'pred_label')).text }),
            h('td', { text: fmt4(num(pick(row, 'confidence', 'conf'))) })));
        });
        table.appendChild(tb);
        wrap.appendChild(table);
        card.appendChild(wrap);
        if (entry.rows.length > 12) {
          card.appendChild(h('p', { class: 'card__hint', text: '仅展示前 12 条，共 ' + fmtInt(entry.rows.length) + ' 条。' }));
        }
      }

      body.appendChild(card);
    });
  }

  /* ================================================================
   * 7. 数据与实验血缘
   * ================================================================ */

  function parseProvenance(raw) {
    const root = unwrap(raw);
    if (!isObj(root)) return null;
    return {
      raw: root,
      model: firstObj(root, ['model', 'model_info', 'model_meta']),
      data: firstObj(root, ['data', 'dataset', 'data_info', 'data_lineage']),
      config: firstObj(root, ['config', 'configuration', 'run_config', 'settings']),
      environment: firstObj(root, ['environment', 'env', 'runtime']),
      decisions: pick(root, 'decisions', 'decision_log', 'experiments', 'experiment_decisions', 'decision_records'),
    };
  }

  function kvFromObject(obj, depth) {
    const dl = h('dl', { class: 'kv kv--compact' });
    if (!isObj(obj)) return dl;
    const level = depth || 0;
    Object.keys(obj).forEach((key) => {
      const value = obj[key];
      if (value === null || value === undefined) return;
      const dt = h('dt', { text: fieldLabel(key) });
      let dd;
      if (typeof value === 'boolean') {
        dd = h('dd', null, h('span', { class: 'chip ' + (value ? 'chip--ok' : 'chip--warn'), text: value ? '是' : '否' }));
      } else if (typeof value === 'number') {
        dd = h('dd', { class: 'is-num', text: String(value) });
      } else if (typeof value === 'string') {
        dd = h('dd', { class: looksMono(value) ? 'is-mono' : '', text: value });
      } else if (Array.isArray(value)) {
        if (!value.length) return;
        if (value.every((x) => typeof x === 'string' || typeof x === 'number')) {
          dd = h('dd', { text: value.join('、') });
        } else if (level < 2) {
          const details = h('details');
          details.appendChild(h('summary', { text: value.length + ' 项' }));
          const inner = h('div', { class: 'tree' });
          value.slice(0, 20).forEach((item) => {
            if (isObj(item)) inner.appendChild(kvFromObject(item, level + 1));
            else inner.appendChild(h('div', { class: 'leaf' }, h('span', { class: 'leaf__val', text: String(item) })));
          });
          details.appendChild(inner);
          dd = h('dd', null, details);
        } else {
          dd = h('dd', { class: 'is-mono', text: JSON.stringify(value) });
        }
      } else if (isObj(value)) {
        if (level < 2) {
          const details = h('details');
          details.appendChild(h('summary', { text: Object.keys(value).length + ' 个字段' }));
          details.appendChild(kvFromObject(value, level + 1));
          dd = h('dd', null, details);
        } else {
          dd = h('dd', { class: 'is-mono', text: JSON.stringify(value) });
        }
      } else {
        return;
      }
      dl.appendChild(dt);
      dl.appendChild(dd);
    });
    return dl;
  }

  function renderProvenance() {
    const stateBox = $('#prov-state');
    const body = $('#prov-body');
    const rawBox = $('#prov-raw');

    if (busyGuard(stateBox)) { body.hidden = true; rawBox.hidden = true; return; }

    if (state.provenanceError) {
      body.hidden = true;
      rawBox.hidden = true;
      renderState(stateBox, {
        kind: 'error',
        title: '血缘数据加载失败',
        message: state.provenanceError.message,
        retry: loadProvenance,
      });
      return;
    }

    if (!state.provenance) {
      body.hidden = true;
      rawBox.hidden = true;
      renderState(stateBox, { kind: 'loading' });
      return;
    }

    const p = state.provenance;
    clear(stateBox);
    clear(body);
    body.hidden = false;

    const cards = [];

    const modelCard = h('section', { class: 'card prov-card' });
    modelCard.appendChild(h('h3', { class: 'card__title', text: '模型' }));
    if (p.model) {
      const dl = h('dl', { class: 'kv kv--compact' });
      appendKv(dl, '模型', str(pick(p.model, 'model_id', 'id', 'name', 'model')));
      appendKv(dl, 'revision', str(pick(p.model, 'revision', 'commit', 'sha')), 'is-mono');
      const frozen = toBool(pick(p.model, 'encoder_frozen', 'frozen', 'is_frozen'));
      if (frozen !== null) {
        dl.appendChild(h('dt', { text: '编码器冻结' }));
        dl.appendChild(h('dd', null, h('span', { class: 'chip ' + (frozen ? 'chip--ok' : 'chip--warn'), text: frozen ? '是' : '否' })));
      }
      const frozenParams = num(pick(p.model, 'frozen_params', 'frozen_parameters'));
      const trainable = num(pick(p.model, 'trainable_params', 'trainable_parameters'));
      appendKv(dl, '冻结参数量', frozenParams === null ? null : fmtInt(frozenParams), 'is-num');
      appendKv(dl, '可训练参数量', trainable === null ? null : fmtInt(trainable), 'is-num');
      appendKv(dl, '决策头', str(pick(p.model, 'head', 'head_path')));
      appendKv(dl, '编码器指纹', str(pick(p.model, 'encoder_fingerprint', 'fingerprint')), 'is-mono');
      appendKv(dl, '精度', str(pick(p.model, 'precision', 'dtype')));
      appendKv(dl, '设备', str(pick(p.model, 'device')));
      const skip = new Set(['model_id', 'id', 'name', 'model', 'revision', 'commit', 'sha', 'encoder_frozen', 'frozen', 'is_frozen',
        'frozen_params', 'frozen_parameters', 'trainable_params', 'trainable_parameters', 'head', 'head_path',
        'encoder_fingerprint', 'fingerprint', 'precision', 'dtype', 'device']);
      Object.keys(p.model).forEach((key) => {
        if (skip.has(key)) return;
        const value = p.model[key];
        if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
          appendKv(dl, fieldLabel(key), typeof value === 'boolean' ? (value ? '是' : '否') : value,
            typeof value === 'number' ? 'is-num' : (looksMono(value) ? 'is-mono' : ''));
        }
      });
      modelCard.appendChild(dl);
    } else {
      modelCard.appendChild(h('p', { class: 'card__hint', text: '后端未提供 model 字段。' }));
    }
    cards.push(modelCard);

    const dataCard = h('section', { class: 'card prov-card' });
    dataCard.appendChild(h('h3', { class: 'card__title', text: '数据' }));
    if (p.data) {
      const dl = h('dl', { class: 'kv kv--compact' });
      appendKv(dl, '数据来源', str(pick(p.data, 'source', 'path', 'csv', 'file')), 'is-mono');
      appendKv(dl, '源文件 SHA-256', str(pick(p.data, 'source_sha256', 'sha256', 'hash')), 'is-mono');
      appendKv(dl, '总行数', num(pick(p.data, 'total_rows', 'rows', 'n_rows')) === null ? null : fmtInt(num(pick(p.data, 'total_rows', 'rows', 'n_rows'))), 'is-num');
      appendKv(dl, '随机种子', num(pick(p.data, 'seed')), 'is-num');
      dataCard.appendChild(dl);

      const splits = pick(p.data, 'splits', 'split_sizes');
      if (isObj(splits)) {
        const table = h('table', { class: 'minitable', style: 'margin-top:.8rem' });
        table.appendChild(h('thead', null, h('tr', null,
          h('th', { scope: 'col', text: '划分' }),
          h('th', { scope: 'col', text: '行数' }),
          h('th', { scope: 'col', text: '正例' }),
          h('th', { scope: 'col', text: '负例' }))));
        const tb = h('tbody');
        Object.keys(splits).forEach((key) => {
          const v = splits[key];
          const row = isObj(v) ? v : { rows: v };
          tb.appendChild(h('tr', null,
            h('th', { scope: 'row', text: splitLabel(key) || key }),
            h('td', { text: fmtInt(num(pick(row, 'rows', 'n', 'count'))) }),
            h('td', { text: fmtInt(num(pick(row, 'positive', 'pos', 'n_positive'))) }),
            h('td', { text: fmtInt(num(pick(row, 'negative', 'neg', 'n_negative'))) })));
        });
        table.appendChild(tb);
        dataCard.appendChild(table);
      }

      const checks = pick(p.data, 'checks', 'audit_checks');
      if (isObj(checks)) {
        const dl2 = h('dl', { class: 'kv kv--compact', style: 'margin-top:.8rem' });
        Object.keys(checks).forEach((key) => {
          const value = toBool(checks[key]);
          dl2.appendChild(h('dt', { text: key }));
          dl2.appendChild(h('dd', null, h('span', {
            class: 'chip ' + (value === true ? 'chip--ok' : value === false ? 'chip--err' : 'chip--muted'),
            text: value === true ? '通过' : value === false ? '未通过' : String(checks[key]),
          })));
        });
        dataCard.appendChild(dl2);
      }
    } else {
      dataCard.appendChild(h('p', { class: 'card__hint', text: '后端未提供 data 字段。' }));
    }
    cards.push(dataCard);

    const configCard = h('section', { class: 'card prov-card' });
    configCard.appendChild(h('h3', { class: 'card__title', text: '运行配置' }));
    if (p.config) configCard.appendChild(kvFromObject(p.config, 0));
    else configCard.appendChild(h('p', { class: 'card__hint', text: '后端未提供 config 字段。' }));
    cards.push(configCard);

    if (p.environment) {
      const envCard = h('section', { class: 'card prov-card' });
      envCard.appendChild(h('h3', { class: 'card__title', text: '运行环境' }));
      envCard.appendChild(kvFromObject(p.environment, 0));
      cards.push(envCard);
    }

    const decisionCard = h('section', { class: 'card prov-card prov-card--wide' });
    decisionCard.appendChild(h('h3', { class: 'card__title', text: '实验决策记录' }));
    const decisions = p.decisions;
    if (Array.isArray(decisions) && decisions.length) {
      const list = h('div', { class: 'decisions' });
      decisions.forEach((item) => {
        if (typeof item === 'string') {
          list.appendChild(h('div', { class: 'decision' }, h('p', { class: 'decision__title', text: item })));
          return;
        }
        if (!isObj(item)) return;
        const box = h('div', { class: 'decision' });
        const title = str(pick(item, 'title', 'name', 'attempt', 'experiment', 'change'));
        if (title) box.appendChild(h('p', { class: 'decision__title', text: title }));
        const meta = h('div', { class: 'decision__meta' });
        const pairs = [
          ['做法', str(pick(item, 'method', 'approach', 'change', 'description', 'what'))],
          ['结果', str(pick(item, 'result', 'outcome', 'evidence', 'metrics'))],
          ['结论', str(pick(item, 'conclusion', 'decision', 'verdict', 'status'))],
          ['证据', str(pick(item, 'evidence_path', 'path', 'report', 'branch'))],
        ];
        pairs.forEach((pair) => {
          if (!pair[1]) return;
          meta.appendChild(h('p', null, h('b', { text: pair[0] }), pair[1]));
        });
        if (meta.childNodes.length) box.appendChild(meta);
        if (!title && !meta.childNodes.length) box.appendChild(kvFromObject(item, 1));
        list.appendChild(box);
      });
      decisionCard.appendChild(list);
    } else if (isObj(decisions) && Object.keys(decisions).length) {
      decisionCard.appendChild(kvFromObject(decisions, 0));
    } else {
      decisionCard.appendChild(h('p', { class: 'card__hint', text: '后端未提供实验决策记录（decisions 字段）。' }));
    }
    cards.push(decisionCard);

    cards.forEach((card) => body.appendChild(card));

    rawBox.hidden = false;
    const rawBody = $('#prov-raw-body');
    clear(rawBody);
    const tree = h('div', { class: 'tree rawjson__tree' });
    tree.appendChild(kvFromObject(p.raw, 0));
    rawBody.appendChild(tree);
  }

  /* ================================================================
   * 8. PK 运行面板
   * ================================================================ */

  function parseCSV(text) {
    const src = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
    const rows = [];
    let row = [];
    let field = '';
    let inQuotes = false;
    let i = 0;
    while (i < src.length) {
      const c = src[i];
      if (inQuotes) {
        if (c === '"') {
          if (src[i + 1] === '"') { field += '"'; i += 2; continue; }
          inQuotes = false; i += 1; continue;
        }
        field += c; i += 1; continue;
      }
      if (c === '"') { inQuotes = true; i += 1; continue; }
      if (c === ',') { row.push(field); field = ''; i += 1; continue; }
      if (c === '\r') {
        if (src[i + 1] === '\n') i += 1;
        row.push(field); rows.push(row); row = []; field = ''; i += 1; continue;
      }
      if (c === '\n') { row.push(field); rows.push(row); row = []; field = ''; i += 1; continue; }
      field += c; i += 1;
    }
    if (field !== '' || row.length) { row.push(field); rows.push(row); }
    return rows;
  }

  function inspectCsv(text) {
    const rows = parseCSV(text).filter((r) => r.some((c) => c.trim() !== ''));
    if (!rows.length) {
      return { header: [], n: 0, issues: [{ level: 'fatal', text: '文件为空，未找到任何内容。' }], fatal: true };
    }
    const header = rows[0].map((c) => c.trim());
    const lower = header.map((c) => c.toLowerCase());
    const idIdx = lower.indexOf('id');
    const reviewIdx = lower.indexOf('review');
    const dataRows = rows.slice(1);
    const issues = [];

    if (idIdx < 0 || reviewIdx < 0) {
      issues.push({ level: 'fatal', text: '表头必须包含 id 与 review 两列；当前表头：' + (header.join(' , ') || '（空）') });
    }
    if (!dataRows.length) issues.push({ level: 'fatal', text: '没有数据行。' });

    if (idIdx >= 0 && reviewIdx >= 0) {
      const seen = new Set();
      let dup = 0;
      let emptyReviews = 0;
      dataRows.forEach((r) => {
        const id = (r[idIdx] || '').trim();
        if (seen.has(id)) dup += 1; else seen.add(id);
        if (!(r[reviewIdx] || '').trim()) emptyReviews += 1;
      });
      if (dup) issues.push({ level: 'warn', text: '检测到 ' + dup + ' 个重复 id，服务端会按格式错误处理。' });
      if (emptyReviews) issues.push({ level: 'warn', text: '有 ' + emptyReviews + ' 条评论为空，将按空评论回退处理。' });
    }
    if (text.indexOf('\ufffd') >= 0) issues.push({ level: 'warn', text: '文件似乎不是 UTF-8 编码，可能导致解析失败。' });
    if (!issues.length) issues.push({ level: 'ok', text: dataRows.length + ' 条记录，列名与格式符合要求。' });

    return { header: header, n: dataRows.length, issues: issues, fatal: issues.some((i) => i.level === 'fatal') };
  }

  async function sha256Hex(buffer) {
    if (!(window.crypto && window.crypto.subtle)) return null;
    try {
      const digest = await window.crypto.subtle.digest('SHA-256', buffer);
      return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('');
    } catch (e) {
      return null;
    }
  }

  function renderFileCard() {
    const card = $('#file-card');
    const f = state.run.file;
    clear(card);
    if (!f) { card.hidden = true; return; }
    card.hidden = false;

    card.appendChild(h('p', { class: 'filecard__name', text: f.name }));
    const dl = h('dl', { class: 'kv kv--compact', style: 'margin-top:.5rem' });
    appendKv(dl, '大小', fmtBytes(f.size), 'is-num');
    appendKv(dl, '记录数', f.info ? fmtInt(f.info.n) : '—', 'is-num');
    appendKv(dl, '表头', f.info && f.info.header.length ? f.info.header.join(' , ') : '—', 'is-mono');
    appendKv(dl, 'SHA-256（浏览器计算）', f.sha256 || '当前环境不支持计算', 'is-mono');
    card.appendChild(dl);

    if (f.info && f.info.issues.length) {
      const ul = h('ul', { class: 'filecard__issues' });
      const LEVEL_TEXT = { fatal: '错误', warn: '注意', ok: '通过' };
      const LEVEL_CHIP = { fatal: 'chip--err', warn: 'chip--warn', ok: 'chip--ok' };
      f.info.issues.forEach((issue) => {
        const li = h('li', { class: 'is-' + issue.level });
        li.appendChild(h('span', {
          class: 'chip ' + (LEVEL_CHIP[issue.level] || 'chip--muted'),
          text: LEVEL_TEXT[issue.level] || '提示',
        }));
        li.appendChild(h('span', { text: issue.text }));
        ul.appendChild(li);
      });
      card.appendChild(ul);
    }
  }

  function updateRunControls() {
    const r = state.run;
    const f = r.file;
    const startBtn = $('#run-start');
    const formal = r.mode === 'formal';

    startBtn.textContent = r.phase === 'submitting'
      ? '提交中…'
      : (r.active ? '运行中…' : (formal ? '申请正式运行' : '开始演练运行'));
    const canStart = !r.active && !!f && !!f.text && !(f.info && f.info.fatal);
    startBtn.disabled = !canStart;

    $('#file-input').disabled = r.active;
    $('#pick-file').disabled = r.active;
    $$('input[name="mode"]').forEach((radio) => { radio.disabled = r.active; });
    $('#dropzone').classList.toggle('is-disabled', r.active);
    $('#run-lock-note').hidden = !r.active;
    $('#reload-all').disabled = r.active;
    $('#analysis-busy').hidden = !r.active;
    document.body.setAttribute('data-busy', r.active ? 'true' : 'false');

    const hint = $('#run-hint');
    if (r.active) hint.textContent = '任务进行中，完成后可再次发起新的运行。';
    else if (!f) hint.textContent = '先选择输入文件，再启动运行。';
    else if (f.info && f.info.fatal) hint.textContent = '输入文件未通过格式检查，无法提交。';
    else hint.textContent = formal ? '正式运行会在提交前再次确认。' : '演练运行不会影响正式产物。';
  }

  function setBusy(flag) {
    state.busy = !!flag;
    updateRunControls();
    if (!state.busy && state.pendingRender) {
      state.pendingRender = false;
      renderAll();
    }
  }

  function renderRunStatus() {
    const box = $('#run-status');
    clear(box);
    const r = state.run;

    const pillClass = r.phase === 'success' ? 'pill--ok'
      : (r.phase === 'failed' || r.phase === 'cancelled') ? 'pill--err'
        : (r.phase === 'running' || r.phase === 'queued' || r.phase === 'submitting') ? 'pill--run'
          : 'pill--idle';

    box.appendChild(h('span', { class: 'pill ' + pillClass, text: STATUS_TEXT[r.phase] || STATUS_TEXT.unknown }));

    if (r.phase === 'idle' && !r.runId) {
      box.appendChild(h('p', { class: 'runstatus__msg', text: '暂无运行。选择输入并启动后，这里显示任务状态、实测计时与产物下载。' }));
    }

    if (r.runId) {
      box.appendChild(h('p', { class: 'runstatus__msg mono', text: 'run_id：' + r.runId }));
    }
    if (r.message) box.appendChild(h('p', { class: 'runstatus__msg', text: r.message }));

    if (r.active) {
      box.appendChild(h('div', { class: 'progress', role: 'presentation' }, h('span', { class: 'progress__bar' })));
      box.appendChild(h('p', { class: 'runstatus__elapsed', id: 'run-elapsed', text: elapsedText() }));
    }

    if (r.errorLog) {
      box.appendChild(h('pre', { class: 'errorlog', text: r.errorLog }));
    }
  }

  function elapsedText() {
    if (!state.run.startedAt) return '';
    return '浏览器已等待 ' + fmtDuration(Date.now() - state.run.startedAt) + '（仅状态展示，不是模型耗时）';
  }

  function startElapsed() {
    stopElapsed();
    state.run.elapsedTimer = window.setInterval(() => {
      const el = $('#run-elapsed');
      if (el) el.textContent = elapsedText();
    }, 1000);
  }

  function stopElapsed() {
    if (state.run.elapsedTimer) {
      window.clearInterval(state.run.elapsedTimer);
      state.run.elapsedTimer = null;
    }
  }

  function downloadUrl(runId, kind) {
    return API.runs + '/' + encodeURIComponent(runId) + '/download?kind=' + encodeURIComponent(kind);
  }

  function normalizeStatus(detail) {
    const rawValue = pick(detail, 'status', 'state', 'phase', 'run_status');
    const raw = str(rawValue);
    const key = raw ? raw.trim().toLowerCase() : '';
    const mapped = Object.prototype.hasOwnProperty.call(STATUS_MAP, key) ? STATUS_MAP[key] : null;
    return {
      raw: raw,
      state: mapped || 'unknown',
      terminal: mapped === 'success' || mapped === 'failed' || mapped === 'cancelled',
    };
  }

  function extractTiming(detail) {
    const src = firstObj(detail, ['timing', 'timings', 'metrics', 'meta', 'metadata', 'result']) || detail;
    const get = function () {
      const keys = Array.prototype.slice.call(arguments);
      const fromSrc = num(pick.apply(null, [src].concat(keys)));
      if (fromSrc !== null) return fromSrc;
      return num(pick.apply(null, [detail].concat(keys)));
    };
    const reusedRaw = pick(src, 'model_reused', 'reused', 'model_cached');
    const reused = toBool(reusedRaw === undefined ? pick(detail, 'model_reused', 'reused', 'model_cached') : reusedRaw);
    return {
      wallSec: get('total_wall_sec', 'wall_sec', 'elapsed_sec', 'run_sec', 'total_sec', 'duration_sec'),
      inferenceSec: get('inference_sec', 'inference_seconds'),
      avgMs: get('avg_inference_ms', 'mean_inference_ms', 'avg_ms', 'mean_ms'),
      medianMs: get('median_inference_ms', 'median_ms', 'p50_ms'),
      p95Ms: get('p95_inference_ms', 'p95_ms', 'p95'),
      modelLoadSec: get('model_load_sec', 'load_sec', 'load_seconds'),
      serviceStartSec: get('service_start_sec', 'service_startup_sec', 'startup_sec', 'service_start_seconds'),
      modelReused: reused,
      batchSize: get('batch_size', 'batch'),
      device: str(pick(src, 'device')) || str(pick(detail, 'device')),
      precision: str(pick(src, 'precision', 'dtype')) || str(pick(detail, 'precision', 'dtype')),
    };
  }

  function extractSummary(detail) {
    const src = firstObj(detail, ['summary', 'result', 'results', 'output']) || detail;
    const artifacts = firstObj(detail, ['artifacts', 'files', 'paths', 'outputs']) || {};
    return {
      n: num(pick(src, 'num_samples', 'n_samples', 'rows', 'count', 'n')),
      pos: num(pick(src, 'positive', 'n_positive', 'pred_positive', 'positive_count')),
      neg: num(pick(src, 'negative', 'n_negative', 'pred_negative', 'negative_count')),
      fallback: num(pick(src, 'empty_review_fallback_count', 'empty_fallback_count')),
      topic: num(pick(src, 'topic')),
      csvPath: str(pick(artifacts, 'csv', 'output', 'predictions', 'output_csv')) || str(pick(src, 'output_csv', 'csv', 'predictions_csv', 'output')),
      metaPath: str(pick(artifacts, 'meta', 'meta_json')) || str(pick(src, 'meta_json', 'meta_path')),
      inputPath: str(pick(artifacts, 'input', 'input_csv')) || str(pick(src, 'input_csv', 'input_path')),
      runDir: str(pick(artifacts, 'run_dir', 'dir', 'directory')) || str(pick(src, 'run_dir', 'dir', 'directory')),
    };
  }

  function statsFromCsv(rows) {
    if (rows.length < 2) return null;
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const iId = header.indexOf('id');
    const iPred = header.indexOf('pred_label');
    const iConf = header.indexOf('confidence');
    const iLat = header.indexOf('latency_ms');
    const data = rows.slice(1);

    const preds = data.map((r) => normalizeLabel(iPred >= 0 ? r[iPred] : null));
    const confs = data.map((r) => num(iConf >= 0 ? r[iConf] : null)).filter((v) => v !== null);
    const lats = data.map((r) => num(iLat >= 0 ? r[iLat] : null)).filter((v) => v !== null);

    const sorted = lats.slice().sort((a, b) => a - b);
    const pickIdx = (q) => Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
    const sum = (arr) => arr.reduce((acc, v) => acc + v, 0);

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
      preview: data.slice(0, 10).map((r) => ({
        id: iId >= 0 ? r[iId] : '',
        pred: normalizeLabel(iPred >= 0 ? r[iPred] : null),
        conf: num(iConf >= 0 ? r[iConf] : null),
        lat: num(iLat >= 0 ? r[iLat] : null),
      })),
    };
  }

  function renderRunResult() {
    const box = $('#run-result');
    clear(box);
    const r = state.run;
    if (!r.result || r.phase !== 'success') return;

    const detail = r.result;
    const timing = extractTiming(detail);
    const summary = extractSummary(detail);

    const timingBlock = h('div', { class: 'resultblock' });
    timingBlock.appendChild(h('p', { class: 'resultblock__title', text: '实测计时（worker 报告）' }));
    const tdl = h('dl', { class: 'kv kv--compact' });
    appendKv(tdl, '运行墙钟耗时', timing.wallSec === null ? null : fmtSec(timing.wallSec), 'is-num');
    appendKv(tdl, '纯推理耗时', timing.inferenceSec === null ? null : fmtSec(timing.inferenceSec), 'is-num');
    appendKv(tdl, '平均单条', timing.avgMs === null ? null : fmtMs(timing.avgMs) + ' ms', 'is-num');
    appendKv(tdl, '中位单条', timing.medianMs === null ? null : fmtMs(timing.medianMs) + ' ms', 'is-num');
    appendKv(tdl, 'P95 单条', timing.p95Ms === null ? null : fmtMs(timing.p95Ms) + ' ms', 'is-num');
    appendKv(tdl, '模型加载耗时', timing.modelLoadSec === null ? null : fmtSec(timing.modelLoadSec), 'is-num');
    appendKv(tdl, '服务启动耗时', timing.serviceStartSec === null ? null : fmtSec(timing.serviceStartSec), 'is-num');
    if (timing.modelReused === null) {
      appendKv(tdl, '模型复用', '后端未提供 model_reused');
    } else {
      tdl.appendChild(h('dt', { text: '模型复用' }));
      tdl.appendChild(h('dd', null, h('span', {
        class: 'chip ' + (timing.modelReused ? 'chip--ok' : 'chip--muted'),
        text: timing.modelReused ? '是（常驻服务已加载模型）' : '否（本次运行重新加载）',
      })));
    }
    appendKv(tdl, '批大小', timing.batchSize, 'is-num');
    appendKv(tdl, '设备', timing.device);
    appendKv(tdl, '精度', timing.precision);
    timingBlock.appendChild(tdl);
    if (timing.modelReused === true && (timing.modelLoadSec === null || timing.modelLoadSec === 0)) {
      timingBlock.appendChild(h('p', { class: 'hint', text: '本次运行复用常驻服务已加载的模型，因此没有新的模型加载耗时；服务启动耗时单独记录。' }));
    }
    box.appendChild(timingBlock);

    const summaryBlock = h('div', { class: 'resultblock' });
    summaryBlock.appendChild(h('p', { class: 'resultblock__title', text: '结果摘要' }));
    const sdl = h('dl', { class: 'kv kv--compact' });
    appendKv(sdl, '记录数', summary.n === null ? null : fmtInt(summary.n), 'is-num');
    appendKv(sdl, '预测为正向', summary.pos === null ? null : fmtInt(summary.pos), 'is-num');
    appendKv(sdl, '预测为负向', summary.neg === null ? null : fmtInt(summary.neg), 'is-num');
    appendKv(sdl, '空评论回退', summary.fallback === null ? null : fmtInt(summary.fallback), 'is-num');
    appendKv(sdl, '运行目录', summary.runDir, 'is-mono');
    appendKv(sdl, '产物 CSV', summary.csvPath, 'is-mono');
    appendKv(sdl, '产物 meta', summary.metaPath, 'is-mono');
    appendKv(sdl, '输入副本', summary.inputPath, 'is-mono');
    summaryBlock.appendChild(sdl);
    box.appendChild(summaryBlock);

    if (r.csvStats) {
      const st = r.csvStats;
      const csvBlock = h('div', { class: 'resultblock' });
      csvBlock.appendChild(h('p', { class: 'resultblock__title', text: '由产物 CSV 计算（latency_ms 实测列）' }));
      const cdl = h('dl', { class: 'kv kv--compact' });
      appendKv(cdl, '行数', fmtInt(st.n), 'is-num');
      appendKv(cdl, '正向 / 负向', st.pos + ' / ' + st.neg, 'is-num');
      appendKv(cdl, '置信度范围', st.confMin === null ? null : fmt4(st.confMin) + ' – ' + fmt4(st.confMax), 'is-num');
      appendKv(cdl, '置信度均值', st.confMean === null ? null : fmt4(st.confMean), 'is-num');
      appendKv(cdl, '单条均值', st.latMean === null ? null : fmtMs(st.latMean) + ' ms', 'is-num');
      appendKv(cdl, '单条中位', st.latMedian === null ? null : fmtMs(st.latMedian) + ' ms', 'is-num');
      appendKv(cdl, '单条 P95（最近秩）', st.latP95 === null ? null : fmtMs(st.latP95) + ' ms', 'is-num');
      csvBlock.appendChild(cdl);
      box.appendChild(csvBlock);
    } else if (r.csvError) {
      box.appendChild(h('p', { class: 'hint', text: '未能读取产物 CSV 进行统计：' + r.csvError }));
    }

    const dlBlock = h('div', { class: 'resultblock' });
    dlBlock.appendChild(h('p', { class: 'resultblock__title', text: '下载产物' }));
    const links = h('div', { class: 'downloads' });
    [['csv', '预测结果 CSV'], ['meta', 'meta.json'], ['input', '输入副本']].forEach((pair) => {
      links.appendChild(h('a', {
        href: downloadUrl(r.runId, pair[0]),
        download: '',
        text: pair[1],
      }));
    });
    dlBlock.appendChild(links);
    box.appendChild(dlBlock);

    if (r.csvStats && r.csvStats.preview.length) {
      const details = h('details', { class: 'datatable' });
      details.appendChild(h('summary', { text: '查看前 ' + r.csvStats.preview.length + ' 行' }));
      const wrap = h('div', { class: 'preview' });
      const table = h('table');
      table.appendChild(h('thead', null, h('tr', null,
        h('th', { scope: 'col', text: 'id' }),
        h('th', { scope: 'col', text: 'pred_label' }),
        h('th', { scope: 'col', text: 'confidence' }),
        h('th', { scope: 'col', text: 'latency_ms' }))));
      const tb = h('tbody');
      r.csvStats.preview.forEach((row) => {
        tb.appendChild(h('tr', null,
          h('th', { scope: 'row', text: row.id || '—' }),
          h('td', { text: row.pred.text }),
          h('td', { text: row.conf === null ? '—' : fmt4(row.conf) }),
          h('td', { text: row.lat === null ? '—' : fmtMs(row.lat) })));
      });
      table.appendChild(tb);
      wrap.appendChild(table);
      details.appendChild(wrap);
      box.appendChild(details);
    }

    if (r.metaJson) {
      const details = h('details', { class: 'datatable' });
      details.appendChild(h('summary', { text: '查看 meta.json 原始字段' }));
      details.appendChild(kvFromObject(r.metaJson, 0));
      box.appendChild(details);
    }
  }

  function persistRunId(runId) {
    try { window.sessionStorage.setItem(RUN_KEY, runId); } catch (e) { /* 忽略存储异常 */ }
  }

  function clearPersistedRun() {
    try { window.sessionStorage.removeItem(RUN_KEY); } catch (e) { /* 忽略存储异常 */ }
  }

  function restoreRunId() {
    try { return window.sessionStorage.getItem(RUN_KEY); } catch (e) { return null; }
  }

  function confirmFormal(file) {
    return new Promise((resolve) => {
      const dlg = $('#confirm-dialog');
      const body = $('#confirm-body');
      const check = $('#confirm-check');
      const okBtn = $('#confirm-ok');
      const cancelBtn = $('#confirm-cancel');

      clear(body);
      body.appendChild(h('p', { text: '提交后由本机常驻推理服务离线预测。同一时间只允许一个任务，运行期间不可重复启动。' }));
      const dl = h('dl', { class: 'kv kv--compact' });
      appendKv(dl, '文件名', file.name);
      appendKv(dl, '记录数', file.info ? fmtInt(file.info.n) : '—', 'is-num');
      appendKv(dl, '文件大小', fmtBytes(file.size), 'is-num');
      appendKv(dl, 'SHA-256（浏览器计算）', file.sha256 || '当前环境不支持计算', 'is-mono');
      appendKv(dl, '运行方式', '正式运行');
      body.appendChild(dl);

      check.checked = false;
      okBtn.disabled = true;

      let settled = false;
      const finish = (value) => {
        if (settled) return;
        settled = true;
        check.removeEventListener('change', onCheck);
        okBtn.removeEventListener('click', onOk);
        cancelBtn.removeEventListener('click', onCancel);
        dlg.removeEventListener('close', onClose);
        closeDialog(dlg);
        resolve(value);
      };
      const onCheck = () => { okBtn.disabled = !check.checked; };
      const onOk = () => finish(true);
      const onCancel = () => finish(false);
      const onClose = () => finish(false);

      check.addEventListener('change', onCheck);
      okBtn.addEventListener('click', onOk);
      cancelBtn.addEventListener('click', onCancel);
      dlg.addEventListener('close', onClose);

      openDialog(dlg);
      check.focus();
    });
  }

  async function startRun() {
    const r = state.run;
    if (r.active) return;
    const file = r.file;
    if (!file || !file.text || (file.info && file.info.fatal)) return;

    if (r.mode === 'formal') {
      const confirmed = await confirmFormal(file);
      if (!confirmed) return;
    }

    r.active = true;
    r.phase = 'submitting';
    r.runId = null;
    r.result = null;
    r.csvStats = null;
    r.csvError = '';
    r.metaJson = null;
    r.errorLog = '';
    r.message = '正在提交输入…';
    setBusy(true);
    renderRunStatus();

    try {
      const data = await request(API.runs, {
        method: 'POST',
        body: { filename: file.name, content: file.text, mode: r.mode },
        timeout: POST_TIMEOUT_MS,
      });
      const runId = str(pick(isObj(data) ? data : {}, 'run_id', 'id', 'runId', 'run'));
      if (!runId) throw new Error('后端未返回 run_id，无法跟踪任务状态。');
      r.runId = runId;
      r.phase = 'queued';
      r.startedAt = Date.now();
      r.pollStartedAt = Date.now();
      r.pollErrors = 0;
      r.message = '已提交，等待推理服务处理。';
      persistRunId(runId);
      startElapsed();
      updateRunControls();
      renderRunStatus();
      schedulePoll(POLL_FIRST_MS);
    } catch (err) {
      r.active = false;
      r.phase = 'failed';
      r.message = err.status === 409 || err.status === 423
        ? '推理服务已有任务在运行，请等待其完成后再试。'
        : '提交失败：' + err.message;
      r.errorLog = err.payload ? JSON.stringify(err.payload, null, 2) : '';
      setBusy(false);
      renderRunStatus();
    }
  }

  function schedulePoll(delay) {
    window.clearTimeout(state.run.pollTimer);
    state.run.pollTimer = window.setTimeout(pollOnce, delay);
  }

  async function pollOnce() {
    const r = state.run;
    if (!r.active || !r.runId) return;

    if (Date.now() - r.pollStartedAt > POLL_LIMIT_MS) {
      r.message = '已轮询较长时间仍未结束。可点击「继续查询」手动刷新状态。';
      renderRunStatus();
      const box = $('#run-status');
      box.appendChild(h('button', {
        class: 'btn btn--ghost btn--sm',
        type: 'button',
        text: '继续查询',
        onClick: () => { r.pollStartedAt = Date.now(); r.pollErrors = 0; schedulePoll(200); },
      }));
      return;
    }

    let data;
    try {
      data = await request(API.runs + '/' + encodeURIComponent(r.runId), { timeout: 15000 });
      r.pollErrors = 0;
    } catch (err) {
      r.pollErrors += 1;
      if (err.status === 404) {
        finishRun('failed', '运行记录不存在（服务可能已重启）。', '');
        clearPersistedRun();
        return;
      }
      r.message = '查询状态失败：' + err.message + '（继续重试 ' + (POLL_MAX_ERRORS - r.pollErrors) + ' 次）';
      renderRunStatus();
      if (r.pollErrors >= POLL_MAX_ERRORS) {
        finishRun('failed', '连续多次无法查询运行状态，已停止轮询。', '');
        clearPersistedRun();
        return;
      }
      schedulePoll(Math.min(POLL_MAX_MS, POLL_FIRST_MS + r.pollErrors * 600));
      return;
    }

    const detail = isObj(data) ? data : {};
    r.detail = detail;
    const st = normalizeStatus(detail);
    r.phase = st.state === 'unknown' ? 'running' : st.state;
    r.message = st.raw ? '后端状态：' + st.raw : '任务处理中。';
    if (st.state === 'unknown') r.message = '后端返回了未识别的状态「' + (st.raw || '空') + '」，继续轮询。';
    renderRunStatus();

    if (st.terminal) {
      if (st.state === 'success') {
        r.result = detail;
        finishRun('success', '运行完成。', '');
        loadRunArtifacts(r.runId);
      } else {
        const log = str(pick(detail, 'error', 'error_message', 'message', 'error_log', 'logs', 'stderr'));
        finishRun(st.state, st.state === 'cancelled' ? '运行已取消。' : '运行失败。', log || JSON.stringify(detail, null, 2));
      }
      clearPersistedRun();
      return;
    }

    schedulePoll(POLL_MAX_MS);
  }

  function finishRun(phase, message, errorLog) {
    const r = state.run;
    window.clearTimeout(r.pollTimer);
    stopElapsed();
    r.active = false;
    r.phase = phase;
    r.message = message;
    r.errorLog = errorLog || '';
    setBusy(false);
    renderRunStatus();
    renderRunResult();
  }

  async function loadRunArtifacts(runId) {
    const r = state.run;
    try {
      const res = await fetch(downloadUrl(runId, 'csv'), { cache: 'no-store' });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const text = await res.text();
      const rows = parseCSV(text).filter((row) => row.some((c) => c.trim() !== ''));
      r.csvStats = statsFromCsv(rows);
      r.csvError = r.csvStats ? '' : '产物 CSV 没有数据行。';
    } catch (err) {
      r.csvStats = null;
      r.csvError = err.message;
    }
    try {
      const res = await fetch(downloadUrl(runId, 'meta'), { cache: 'no-store' });
      if (res.ok) {
        const text = await res.text();
        r.metaJson = JSON.parse(text);
      }
    } catch (err) {
      r.metaJson = null;
    }
    if (r.phase === 'success' && r.runId === runId) renderRunResult();
  }

  async function handleFile(file) {
    const r = state.run;
    if (r.active || !file) return;

    if (file.size > MAX_FILE_BYTES) {
      r.file = {
        name: file.name, size: file.size, text: '', sha256: null,
        info: { header: [], n: 0, fatal: true, issues: [{ level: 'fatal', text: '文件过大（' + fmtBytes(file.size) + '），超过 ' + fmtBytes(MAX_FILE_BYTES) + ' 上限。' }] },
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
        name: file.name, size: file.size, text: '', sha256: null,
        info: { header: [], n: 0, fatal: true, issues: [{ level: 'fatal', text: '无法读取文件：' + err.message }] },
      };
      renderFileCard();
      updateRunControls();
      return;
    }

    let text = '';
    try {
      text = new TextDecoder('utf-8').decode(buffer);
    } catch (err) {
      text = String.fromCharCode.apply(null, new Uint8Array(buffer.slice(0, 1024)));
    }

    const sha256 = await sha256Hex(buffer);
    r.file = { name: file.name, size: file.size, text: text, sha256: sha256, info: inspectCsv(text) };
    renderFileCard();
    updateRunControls();
  }

  /* ================================================================
   * 9. 加载与渲染编排
   * ================================================================ */

  async function loadOverview() {
    setEndpointStatus('overview', 'loading');
    state.overviewError = null;
    try {
      state.overview = parseOverview(await request(API.overview));
      if (!state.overview) throw new Error('概览接口返回的内容无法解析为指标对象。');
      setEndpointStatus('overview', 'ok');
    } catch (err) {
      state.overview = null;
      state.overviewError = err;
      setEndpointStatus('overview', 'error', err.message);
    }
    renderOverview();
  }

  async function loadAnalysis() {
    setEndpointStatus('analysis', 'loading');
    state.analysisError = null;
    try {
      state.analysis = parseAnalysis(await request(API.analysis));
      if (!state.analysis) throw new Error('分析接口返回的内容无法解析。');
      setEndpointStatus('analysis', 'ok');
    } catch (err) {
      state.analysis = null;
      state.analysisError = err;
      setEndpointStatus('analysis', 'error', err.message);
    }
    renderAnalysis();
    renderOod();
  }

  async function loadProvenance() {
    setEndpointStatus('provenance', 'loading');
    state.provenanceError = null;
    try {
      state.provenance = parseProvenance(await request(API.provenance));
      if (!state.provenance) throw new Error('血缘接口返回的内容无法解析。');
      setEndpointStatus('provenance', 'ok');
    } catch (err) {
      state.provenance = null;
      state.provenanceError = err;
      setEndpointStatus('provenance', 'error', err.message);
    }
    renderProvenance();
  }

  function renderAll() {
    renderOverview();
    renderPredictions();
    renderAnalysis();
    renderOod();
    renderProvenance();
  }

  async function loadAll() {
    state.pendingRender = false;
    const tasks = [loadOverview(), loadPredictions(), loadAnalysis(), loadProvenance()];
    await Promise.allSettled(tasks);
    state.loadedAt = new Date();
    const el = $('#loaded-at');
    if (el) el.textContent = '最近加载 ' + fmtClock(state.loadedAt);
    if (state.busy) state.pendingRender = true;
  }

  /* ================================================================
   * 10. 事件绑定与初始化
   * ================================================================ */

  function bindEvents() {
    const reload = $('#reload-all');
    reload.addEventListener('click', () => { if (!state.busy) loadAll(); });

    const form = $('#pred-filters');
    form.addEventListener('submit', (e) => e.preventDefault());

    const apply = () => { state.predictions.page = 1; renderPredictions(); };

    $('#f-q').addEventListener('input', debounce((e) => {
      state.predictions.filters.q = e.target.value || '';
      apply();
    }, 180));

    [['#f-label', 'label'], ['#f-pred', 'pred'], ['#f-correct', 'correct'], ['#f-slice', 'slice'], ['#f-sort', 'sort']]
      .forEach((pair) => {
        $(pair[0]).addEventListener('change', (e) => {
          state.predictions.filters[pair[1]] = e.target.value;
          apply();
        });
      });

    $('#f-size').addEventListener('change', (e) => {
      state.predictions.size = num(e.target.value) || 20;
      apply();
    });

    $('#f-reset').addEventListener('click', resetFilters);

    $('#f-errors').addEventListener('click', () => {
      const f = state.predictions.filters;
      f.q = ''; f.label = 'all'; f.pred = 'all'; f.slice = 'all';
      f.correct = 'wrong';
      f.sort = 'error_first';
      $('#f-q').value = '';
      $('#f-label').value = 'all';
      $('#f-pred').value = 'all';
      $('#f-slice').value = 'all';
      $('#f-correct').value = 'wrong';
      $('#f-sort').value = 'error_first';
      apply();
    });

    $('#pred-prev').addEventListener('click', () => {
      state.predictions.page -= 1;
      renderPredictions();
    });
    $('#pred-next').addEventListener('click', () => {
      state.predictions.page += 1;
      renderPredictions();
    });

    const tbody = $('#pred-tbody');
    tbody.addEventListener('click', (e) => {
      const tr = e.target.closest('tr');
      if (!tr) return;
      if (e.target.closest('button')) {
        openDetail(num(tr.dataset.index));
        return;
      }
      const selection = window.getSelection ? String(window.getSelection()) : '';
      if (selection) return;
      openDetail(num(tr.dataset.index));
    });

    const detailDialog = $('#detail-dialog');
    $('#detail-close').addEventListener('click', () => closeDialog(detailDialog));
    $('#detail-prev').addEventListener('click', () => stepDetail(-1));
    $('#detail-next').addEventListener('click', () => stepDetail(1));
    detailDialog.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') { e.preventDefault(); stepDetail(-1); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); stepDetail(1); }
    });

    /* PK 运行面板 */
    const dropzone = $('#dropzone');
    const fileInput = $('#file-input');
    $('#pick-file').addEventListener('click', () => { if (!state.run.active) fileInput.click(); });

    fileInput.addEventListener('change', () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) handleFile(file);
      fileInput.value = '';
    });

    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      if (!state.run.active) dropzone.classList.add('is-dragover');
    });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('is-dragover'));
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('is-dragover');
      if (state.run.active) return;
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleFile(file);
    });

    window.addEventListener('dragover', (e) => {
      if (e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types || [], 'Files') >= 0) e.preventDefault();
    });
    window.addEventListener('drop', (e) => {
      if (e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types || [], 'Files') >= 0) e.preventDefault();
    });

    $$('input[name="mode"]').forEach((radio) => {
      radio.addEventListener('change', () => {
        if (radio.checked) {
          state.run.mode = radio.value === 'formal' ? 'formal' : 'sample';
          updateRunControls();
        }
      });
    });

    $('#run-start').addEventListener('click', startRun);
  }

  function initSectionNav() {
    const links = $$('.sectionnav__link');
    if (!links.length || !('IntersectionObserver' in window)) return;
    const map = new Map();
    links.forEach((link) => {
      const id = (link.getAttribute('href') || '').slice(1);
      const section = document.getElementById(id);
      if (section) map.set(section, link);
    });
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((l) => l.removeAttribute('aria-current'));
        const link = map.get(entry.target);
        if (link) link.setAttribute('aria-current', 'true');
      });
    }, { rootMargin: '-15% 0px -70% 0px', threshold: 0 });
    map.forEach((_, section) => observer.observe(section));
  }

  function init() {
    bindEvents();
    initSectionNav();

    const resumed = restoreRunId();
    if (resumed) {
      const r = state.run;
      r.active = true;
      r.runId = resumed;
      r.phase = 'running';
      r.startedAt = Date.now();
      r.pollStartedAt = Date.now();
      r.message = '检测到未完成的任务，正在恢复状态查询。';
      setBusy(true);
      startElapsed();
      renderRunStatus();
      schedulePoll(POLL_FIRST_MS);
    } else {
      updateRunControls();
      renderRunStatus();
    }

    loadAll();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
