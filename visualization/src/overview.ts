/**
 * 核心指标与数据说明（/api/overview）。
 */

import { pick, firstObj, num, str, toStrings, isObj, splitLabel, fieldLabel, fmtInt, fmt4, fmtPct, fmtMs, looksMono, h, clear, appendKv, $ } from './utils';
import type { Overview, LatencySummary } from './types';
import { state, setEndpointStatus, renderState, busyGuard } from './state';
import { request, asError } from './api';
import { API } from './constants';

/** 已知顶层键：命中后停止向下解包。 */
const KNOWN_TOP = [
  'metrics', 'meta', 'metadata', 'items', 'rows', 'predictions', 'confusion_matrix', 'confusion',
  'reliability', 'risk_coverage', 'slices', 'model', 'config', 'decisions', 'notes', 'ood',
];

/** 逐层剥开 data/payload/result 等包装对象。 */
export function unwrap(v: unknown): unknown {
  let cur: unknown = v;
  for (let i = 0; i < 4 && isObj(cur); i++) {
    const obj = cur;
    if (KNOWN_TOP.some((k) => k in obj)) return cur;
    const next = ['data', 'payload', 'result', 'body', 'response']
      .map((k) => obj[k])
      .find((x) => isObj(x));
    if (!next) return cur;
    cur = next;
  }
  return cur;
}

function parseLatency(metrics: Record<string, unknown>, meta: Record<string, unknown>): LatencySummary {
  const raw = pick(metrics, 'latency', 'latency_summary', 'timing');
  const src = isObj(raw) ? raw : {};
  const out: LatencySummary = {
    mean: num(pick(src, 'mean_ms', 'avg_ms', 'average_ms', 'mean', 'avg')),
    median: num(pick(src, 'median_ms', 'p50_ms', 'median')),
    p95: num(pick(src, 'p95_ms', 'p95', 'percentile_95')),
    min: num(pick(src, 'min_ms', 'min')),
    max: num(pick(src, 'max_ms', 'max')),
    count: num(pick(src, 'count', 'n')),
  };
  if (out.mean === null && typeof raw === 'number') out.mean = raw;
  if (out.mean === null) out.mean = num(pick(metrics, 'avg_inference_ms', 'mean_latency_ms', 'latency_ms_mean'));
  if (out.mean === null) out.mean = num(pick(meta, 'avg_inference_ms', 'mean_latency_ms'));
  if (out.median === null) out.median = num(pick(meta, 'median_inference_ms', 'median_ms'));
  if (out.p95 === null) out.p95 = num(pick(meta, 'p95_inference_ms', 'p95_ms'));
  return out;
}

export function parseOverview(raw: unknown): Overview | null {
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

interface MetricSpec {
  label: string;
  primary?: boolean;
  wide?: boolean;
  getValue: (o: Overview) => number | null | undefined;
  fmt: (v: number) => string;
  sub: (o: Overview) => string;
}

const METRIC_CARDS: MetricSpec[] = [
  {
    label: 'Macro-F1', primary: true, fmt: fmt4,
    getValue: (o) => o.macroF1,
    sub: (o) => (o.macroF1 === null ? '后端未提供' : fmtPct(o.macroF1) + ' · 首要优化目标'),
  },
  {
    label: 'Accuracy', primary: true, fmt: fmt4,
    getValue: (o) => o.accuracy,
    sub: (o) => (o.accuracy === null ? '后端未提供' : fmtPct(o.accuracy)),
  },
  {
    label: 'ECE', primary: true, fmt: fmt4,
    getValue: (o) => o.ece,
    sub: (o) => (o.eceBins === null ? '越低越好' : o.eceBins + ' 个等宽箱 · 越低越好'),
  },
  {
    label: '负类召回', wide: true, fmt: fmt4,
    getValue: (o) => o.negRecall,
    sub: (o) => (o.negSupport === null ? (o.negRecall === null ? '后端未提供' : fmtPct(o.negRecall)) : '负类样本 ' + fmtInt(o.negSupport)),
  },
  {
    label: '正类召回', wide: true, fmt: fmt4,
    getValue: (o) => o.posRecall,
    sub: (o) => (o.posSupport === null ? (o.posRecall === null ? '后端未提供' : fmtPct(o.posRecall)) : '正类样本 ' + fmtInt(o.posSupport)),
  },
  {
    label: '单条耗时', wide: true,
    getValue: (o) => o.latency.mean,
    fmt: (v) => fmtMs(v) + ' ms',
    sub: (o) => {
      if (o.latency.mean === null) return '后端未提供';
      const parts: string[] = [];
      if (o.latency.median !== null) parts.push('中位 ' + fmtMs(o.latency.median) + ' ms');
      if (o.latency.p95 !== null) parts.push('P95 ' + fmtMs(o.latency.p95) + ' ms');
      return parts.length ? parts.join(' · ') : 'batch=1 实测';
    },
  },
  {
    label: '样本数', wide: true, fmt: fmtInt,
    getValue: (o) => o.n,
    sub: (o) => {
      if (o.n === null) return '后端未提供';
      if (o.negSupport !== null && o.posSupport !== null) return '负 ' + fmtInt(o.negSupport) + ' / 正 ' + fmtInt(o.posSupport);
      return splitLabel(o.split) || '主结果样本';
    },
  },
];

export function renderOverview(): void {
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
    const value = spec.getValue(o);
    const el = h('article', {
      class: 'metric' + (spec.primary ? ' metric--primary' : '') + (spec.wide ? ' metric--wide' : '') + (value !== null && value !== undefined ? '' : ' metric--missing'),
    });
    el.appendChild(h('p', { class: 'metric__label', text: spec.label }));
    el.appendChild(h('p', { class: 'metric__value', text: value !== null && value !== undefined ? spec.fmt(value) : '—' }));
    el.appendChild(h('p', { class: 'metric__sub', text: spec.sub(o) }));
    grid.appendChild(el);
  });

  renderDatasetNote(o);
  card.hidden = false;

  const ledeParts: string[] = [];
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

function renderDatasetNote(o: Overview): void {
  const box = $('#dataset-note');
  clear(box);
  const meta = isObj(o.meta) ? o.meta : {};
  const consumed = new Set<string>([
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
  for (const key of Object.keys(meta)) {
    if (consumed.has(key)) continue;
    const value = meta[key];
    if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
      appendKv(extraDl, fieldLabel(key), typeof value === 'boolean' ? (value ? '是' : '否') : value, looksMono(value) ? 'is-mono' : (typeof value === 'number' ? 'is-num' : ''));
      consumed.add(key);
    }
  }

  if (dl.childNodes.length) box.appendChild(dl);
  else box.appendChild(h('p', { class: 'muted', text: '后端未提供可展示的数据说明字段。' }));

  const longTexts: Array<[string, string]> = [
    ['计时口径', str(pick(meta, 'latency_scope'))],
    ['空评论回退', str(pick(meta, 'empty_review_fallback'))],
  ].filter((pair): pair is [string, string] => !!pair[1]);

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

export async function loadOverview(): Promise<void> {
  setEndpointStatus('overview', 'loading');
  state.overviewError = null;
  try {
    state.overview = parseOverview(await request(API.overview));
    if (!state.overview) throw new Error('概览接口返回的内容无法解析为指标对象。');
    setEndpointStatus('overview', 'ok');
  } catch (err) {
    state.overview = null;
    const e = asError(err);
    state.overviewError = e;
    setEndpointStatus('overview', 'error', e.message);
  }
  renderOverview();
}
