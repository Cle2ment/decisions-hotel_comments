/**
 * 诊断图表（/api/analysis 与 /api/predictions）：混淆矩阵、可靠性图、风险—覆盖曲线、
 * FN/FP 置信度分布、语言机制分组、评论长度分箱、语言切片与域外诊断。
 * 全部由后端数据直接绘制，只读，无阈值或调参控件；
 * 图表元素可点击，把对应筛选应用到预测明细表（见 predictions.ts 的 applyChartLink）。
 */

import { $, h, s, clear, isObj, pick, firstObj, firstArray, num, str, toBool, toStrings, normalizeLabel, fmtInt, fmt4, fmtPct } from './utils';
import { unwrap } from './overview';
import type {
  ConfusionData, ReliabilityData, ReliabilityBin, RiskPoint, RiskBaseline, RiskCoverageData,
  SliceEntry, OodEntry, ExternalDiagnostic, Analysis, Prediction, ChartLink, ErrorKind, ErrorHistBin,
  MechanismGroupStat, LengthBinStat,
} from './types';
import { SLICE_NAMES, OOD_NAMES, API } from './constants';
import { state, setEndpointStatus, busyGuard, renderState } from './state';
import { request, asError } from './api';
import { applyChartLink, getActiveLinkKey, loadPredictions } from './predictions';
import { refreshExportButtons } from './export';

/* ---------- 解析：混淆矩阵 ---------- */

function orientConfusion(matrix: unknown, labels: unknown): ConfusionData | null {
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

function normalizeConfusion(raw: unknown): ConfusionData | null {
  if (!raw) return null;
  if (Array.isArray(raw)) {
    if (Array.isArray(raw[0])) return orientConfusion(raw, null);
    const m = [[0, 0], [0, 0]];
    let hit = false;
    raw.forEach((entry: unknown) => {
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

/* ---------- 解析：可靠性图 ---------- */

function normalizeReliability(raw: unknown): ReliabilityData | null {
  if (!raw) return null;
  const src = isObj(raw) ? raw : {};
  const nBins = num(pick(src, 'n_bins', 'num_bins', 'bins_count'));
  const edges = firstArray(src, ['bin_edges', 'edges', 'boundaries']);
  let bins: ReliabilityBin[] = [];

  const objBins: unknown[] | null = Array.isArray(raw) ? raw : firstArray(src, ['bins', 'data', 'points', 'items']);
  if (objBins && objBins.length && isObj(objBins[0])) {
    bins = objBins.map((b: unknown, i: number) => {
      const count = num(pick(b, 'count', 'n', 'n_samples', 'samples'));
      let acc = num(pick(b, 'accuracy', 'acc', 'observed_accuracy', 'correct_rate', 'empirical_accuracy'));
      if (acc === null) {
        const sum = num(pick(b, 'correct_sum', 'n_correct', 'sum_correct'));
        if (sum !== null && count) acc = sum / count;
      }
      const conf = num(pick(b, 'confidence', 'mean_confidence', 'avg_confidence', 'conf', 'mean_conf'));
      let lower = num(pick(b, 'lower', 'bin_lower', 'bin_low', 'start', 'lo', 'left'));
      let upper = num(pick(b, 'upper', 'bin_upper', 'bin_high', 'end', 'hi', 'right'));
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

/* ---------- 解析：风险—覆盖 ---------- */

function parseRiskPoint(p: unknown): RiskPoint | null {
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
  return {
    coverage: coverage,
    risk: risk,
    threshold: threshold,
    kept: num(pick(p, 'n_kept', 'kept', 'n_retained', 'retained')),
    rejected: num(pick(p, 'n_rejected', 'rejected', 'n_abstained')),
  };
}

function parseBaseline(raw: unknown): RiskBaseline | null {
  if (!isObj(raw)) return null;
  const points = (firstArray(raw, ['points', 'data', 'items']) || [])
    .map(parseRiskPoint)
    .filter((p): p is RiskPoint => p !== null);
  let risk = num(pick(raw, 'risk', 'error_rate', 'value', 'y'));
  if (risk === null && points.length) risk = points[0].risk;
  if (risk === null && !points.length) return null;
  return {
    risk: risk,
    description: str(pick(raw, 'description', 'note', 'text', 'label')),
    points: points,
  };
}

function normalizeRiskCoverage(raw: unknown): RiskCoverageData | null {
  if (!raw) return null;
  const src = isObj(raw) ? raw : {};
  let points: unknown[] | null = Array.isArray(raw) ? raw : firstArray(src, ['points', 'curve', 'data', 'items', 'rows']);

  if (!points && Array.isArray(src.coverage)) {
    const cov = src.coverage;
    const risk = firstArray(src, ['risk', 'risks', 'error_rate']);
    const thr = firstArray(src, ['threshold', 'thresholds', 'conf_threshold']);
    points = cov.map((c: unknown, i: number) => ({
      coverage: c,
      risk: risk ? risk[i] : null,
      threshold: thr ? thr[i] : null,
    }));
  }
  if (!points || !points.length) return null;

  const out = points.map(parseRiskPoint).filter((p): p is RiskPoint => p !== null);
  if (!out.length) return null;
  out.sort((a, b) => a.coverage - b.coverage);

  /* 工作点只接受后端显式给出的 operating_point；缺失时保持为空，不从曲线上推测。 */
  const op = firstObj(src, ['operating_point', 'current', 'current_point']);
  const operating = op ? parseRiskPoint(op) : null;

  return {
    points: out,
    operating: operating,
    operatingProvided: op !== null,
    baseline: parseBaseline(pick(src, 'random_baseline', 'baseline', 'random')),
    overallErrorRate: num(pick(src, 'overall_error_rate', 'overall_risk', 'error_rate')),
    criterion: str(pick(src, 'criterion', 'method', 'description')),
  };
}

/* ---------- 解析：切片与域外 ---------- */

function normalizeSlices(raw: unknown): SliceEntry[] {
  if (!raw) return [];
  let entries: Array<{ key: string; value: unknown }> = [];
  if (Array.isArray(raw)) {
    entries = raw.map((item: unknown, i: number) => ({ key: str(pick(item, 'slice', 'name', 'key')) || ('slice_' + i), value: item }));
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

function normalizeOodEntry(key: string, value: unknown): OodEntry | null {
  if (!isObj(value)) {
    const text = str(value);
    return text ? { key: key, name: OOD_NAMES[key] || key, metrics: { n: null, accuracy: null, macroF1: null, negRecall: null, posRecall: null, ece: null, errors: null }, notes: [text], reference: null, rows: [], source: null } : null;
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
    notes: toStrings(pick(value, 'notes', 'note', 'comment', 'comments', 'disclaimer', 'conclusion', 'summary', 'definition')),
    reference: firstObj(value, ['internal_test_reference', 'internal_reference', 'reference']),
    rows: firstArray(value, ['rows', 'items', 'predictions', 'samples', 'cases']) || [],
    source: str(pick(value, 'source', 'origin', 'path', 'csv', 'dataset_path')),
  };
}

function normalizeOod(root: Record<string, unknown>): OodEntry[] {
  const containers = ['ood', 'out_of_domain', 'ood_diagnostics', 'external', 'external_diagnostics', 'diagnostics', 'domain_shift', 'transfer'];
  let entries: Array<{ key: string; value: unknown }> = [];
  for (let i = 0; i < containers.length; i++) {
    const value = root[containers[i]];
    if (!value) continue;
    if (Array.isArray(value)) {
      entries = value.map((item: unknown, idx: number) => ({ key: str(pick(item, 'key', 'name', 'id')) || ('entry_' + idx), value: item }));
    } else if (isObj(value)) {
      const looksLikeEntry = ['n_samples', 'accuracy', 'macro_f1', 'n', 'num_samples'].some((k) => k in value);
      if (looksLikeEntry) entries = [{ key: containers[i], value: value }];
      else entries = Object.keys(value).map((k) => ({ key: k, value: value[k] }));
    }
    if (entries.length) break;
  }
  if (!entries.length) {
    for (const k of ['maide', 'sample', 'official_sample', 'kaggle', 'online_shopping']) {
      if (root[k]) entries.push({ key: k, value: root[k] });
    }
  }
  return entries.map((e) => normalizeOodEntry(e.key, e.value)).filter((e): e is OodEntry => e !== null);
}

/* ---------- 解析：external_diagnostic 独立块 ---------- */

function normalizeExternalDiagnostic(raw: unknown): ExternalDiagnostic | null {
  if (!isObj(raw)) return null;
  return {
    exists: toBool(pick(raw, 'exists')),
    summary: isObj(raw.summary) ? raw.summary : null,
    source: str(pick(raw, 'source', 'path', 'origin')),
    note: str(pick(raw, 'note', 'notes', 'description')),
  };
}

/* 仅翻译 summary 中已有的分组键；指标值一律从原对象读取，不补算。 */
const EXTERNAL_GROUP_NAMES: Record<string, string> = {
  by_side_group: '按评论分面',
  by_score_band: '按评分带',
  negative_by_upside_presence: '负评中是否含褒义段',
};
const EXTERNAL_ITEM_NAMES: Record<string, string> = {
  overall: '域外迁移集 · 总体',
  clear_label_subset: '明确标签子集',
  both: '同时含褒/贬两段',
  downside_only: '只有贬义段',
  upside_only: '只有褒义段',
  True: '含褒义段',
  False: '不含褒义段',
};

function externalEntryName(groupKey: string, itemKey: string, value: unknown): string {
  const custom = isObj(value) ? str(pick(value, 'name', 'title', 'label', 'dataset')) : null;
  if (custom) return custom;
  const item = EXTERNAL_ITEM_NAMES[itemKey] || itemKey;
  if (groupKey === 'overall' || groupKey === 'clear_label_subset') return item;
  return (EXTERNAL_GROUP_NAMES[groupKey] || groupKey) + ' · ' + item;
}

/**
 * 把 transfer_summary.json 原文逐组映射为卡片。
 * overall / clear_label_subset 是指标对象；by_* 是「分组键 → 指标对象」；
 * internal_test_reference 只作为 overall 卡内的参考，不另立主结果卡片。
 */
function normalizeExternalSummary(summary: Record<string, unknown>): OodEntry[] {
  const entries: OodEntry[] = [];
  const reference = firstObj(summary, ['internal_test_reference', 'internal_reference', 'reference']);
  const nestedGroups = ['by_side_group', 'by_score_band', 'negative_by_upside_presence'];

  Object.keys(summary).forEach((groupKey) => {
    if (groupKey === 'internal_test_reference' || groupKey === 'internal_reference' || groupKey === 'reference') return;
    const value = summary[groupKey];
    if (nestedGroups.indexOf(groupKey) >= 0 && isObj(value)) {
      Object.keys(value).forEach((itemKey) => {
        const entry = normalizeOodEntry(groupKey + '.' + itemKey, value[itemKey]);
        if (!entry) return;
        entry.name = externalEntryName(groupKey, itemKey, value[itemKey]);
        entries.push(entry);
      });
      return;
    }
    const entry = normalizeOodEntry(groupKey, value);
    if (!entry) return;
    entry.name = externalEntryName(groupKey, groupKey, value);
    if (groupKey === 'overall') entry.reference = reference;
    entries.push(entry);
  });
  return entries;
}

export function parseAnalysis(raw: unknown): Analysis | null {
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
    externalDiagnostic: normalizeExternalDiagnostic(pick(root, 'external_diagnostic', 'externalDiagnostic')),
  };
}

/* ---------- 图表公共 ---------- */

function setChartMeta(container: HTMLElement | null, capEl: HTMLElement | null, visible: boolean): void {
  if (capEl) capEl.hidden = !visible;
  const figure = container && container.closest ? container.closest('figure') : null;
  if (!figure) return;
  const details = figure.querySelector('.datatable');
  if (details) (details as HTMLElement).hidden = !visible;
}

function niceMax(v: number): number {
  if (!(v > 0)) return 0.1;
  const exp = Math.pow(10, Math.floor(Math.log10(v)));
  const f = v / exp;
  const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return nice * exp;
}

/** 图例（HTML，颜色与 SVG 柱体保持一致）。 */
function legend(items: Array<{ cls: string; text: string }>): HTMLElement {
  const box = h('div', { class: 'chart-legend' });
  items.forEach((it) => {
    box.appendChild(h('span', { class: 'chart-legend__item' },
      h('span', { class: 'chart-legend__swatch ' + it.cls }),
      h('span', { text: it.text })));
  });
  return box;
}

/** 把 SVG 分组变成可点击 / 可键盘激活的联动入口。 */
function makeHit(group: SVGElement, link: ChartLink, ariaLabel: string): void {
  const active = getActiveLinkKey() === link.key;
  group.setAttribute('class', 'chart-hit' + (active ? ' is-active' : ''));
  group.setAttribute('role', 'button');
  group.setAttribute('tabindex', '0');
  group.setAttribute('aria-pressed', active ? 'true' : 'false');
  group.setAttribute('aria-label', ariaLabel);
  group.setAttribute('data-link-key', link.key);
  const activate = () => applyChartLink(link);
  group.addEventListener('click', activate);
  group.addEventListener('keydown', (ev: Event) => {
    const ke = ev as KeyboardEvent;
    if (ke.key === 'Enter' || ke.key === ' ') {
      ke.preventDefault();
      activate();
    }
  });
}

/* ---------- 悬停提示（风险—覆盖曲线） ---------- */

function ensureTip(container: HTMLElement): HTMLElement {
  let tip = container.querySelector<HTMLElement>('.chart-tip');
  if (!tip) {
    tip = h('div', { class: 'chart-tip', 'aria-hidden': 'true', hidden: true });
    container.appendChild(tip);
  }
  return tip;
}

function showTip(tip: HTMLElement, container: HTMLElement, clientX: number, clientY: number, title: string, lines: string[]): void {
  clear(tip);
  tip.appendChild(h('p', { class: 'chart-tip__title', text: title }));
  lines.forEach((line) => tip.appendChild(h('p', { text: line })));
  tip.hidden = false;
  const rect = container.getBoundingClientRect();
  const tw = tip.offsetWidth;
  const th = tip.offsetHeight;
  let left = clientX - rect.left + 14;
  if (left + tw > rect.width) left = clientX - rect.left - tw - 14;
  if (left < 0) left = 0;
  let top = clientY - rect.top - th - 12;
  if (top < 0) top = clientY - rect.top + 18;
  tip.style.left = Math.round(left) + 'px';
  tip.style.top = Math.round(top) + 'px';
}

function hideTip(tip: HTMLElement): void {
  tip.hidden = true;
}

/* ---------- 图表：混淆矩阵 ---------- */

function renderConfusion(container: HTMLElement, capEl: HTMLElement, tableEl: HTMLElement, cm: ConfusionData | null): void {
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
  const shortNames = ['负向', '正向'];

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
      const shareText = rowTotals[r] ? ((value / rowTotals[r]) * 100).toFixed(1) + '%' : '—';
      group.appendChild(s('title', null,
        '真实 ' + classNames[r] + ' → 预测 ' + classNames[c] + '：' + value + ' 条' +
        (rowTotals[r] ? '（占该行 ' + ((value / rowTotals[r]) * 100).toFixed(1) + '%）' : '') + '。点击在预测明细中筛选。'));

      group.appendChild(s('rect', {
        class: 'svg-cell', x: x, y: y, width: cell, height: cell, rx: 8,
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
      group.appendChild(s('text', {
        class: 'svg-small', x: x + cell / 2, y: y + cell / 2 + 26, 'text-anchor': 'middle', fill: subColor,
      }, isDiag ? '正确 · ' + shareText : '误判 · ' + shareText));

      const kindText = isDiag ? '正确' : (r === 1 ? 'FN' : 'FP');
      makeHit(group, {
        key: 'cm:' + r + ':' + c,
        source: '混淆矩阵',
        label: '真实' + shortNames[r] + ' → 预测' + shortNames[c] + '（' + kindText + '）',
        filters: {
          label: String(r),
          pred: String(c),
          correct: isDiag ? 'correct' : 'wrong',
          sort: isDiag ? 'conf_desc' : 'error_first',
        },
      }, '真实' + shortNames[r] + '、预测' + shortNames[c] + '：' + value + ' 条，点击在预测明细中筛选');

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
    (cm.ordered ? '类别顺序来自后端 labels 字段。' : '后端未提供类别顺序，此处按 负向 (0)、正向 (1) 排列。') +
    '点击任一单元格可在预测明细中筛选对应样本，再次点击取消。';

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

function renderReliability(container: HTMLElement, capEl: HTMLElement, tableEl: HTMLElement, rel: ReliabilityData | null): void {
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

  const sx = (v: number) => x0 + ((v - d0) / (d1 - d0)) * (x1 - x0);
  const sy = (v: number) => yBot - v * (yBot - yTop);

  const svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-labelledby': 'rel-title rel-desc' });
  svg.appendChild(s('title', { id: 'rel-title' }, '可靠性图：各置信度分箱的实际准确率'));
  const usableBins = bins.filter((b) => b.acc !== null && b.count !== 0);
  svg.appendChild(s('desc', { id: 'rel-desc' },
    '共 ' + bins.length + ' 个分箱，其中 ' + usableBins.length + ' 个有样本；虚线为理想校准；' +
    '红色柱为过度自信（准确率低于平均置信度），蓝色柱为不足自信。'));

  for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
    svg.appendChild(s('line', { class: 'svg-grid', x1: x0, x2: x1, y1: sy(tick), y2: sy(tick) }));
    svg.appendChild(s('text', { class: 'svg-axis', x: x0 - 8, y: sy(tick) + 4, 'text-anchor': 'end' }, tick.toFixed(2)));
  }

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
  let over = 0;
  let under = 0;
  bins.forEach((b) => {
    if (b.lower === null || b.upper === null) return;
    const bx = Math.max(x0, sx(b.lower));
    const bw = Math.max(1, Math.min(x1, sx(b.upper)) - bx - 1);
    if (b.count !== 0 && b.acc !== null) {
      const by = sy(Math.max(0, Math.min(1, b.acc)));
      /* 按 acc − conf 的符号着色：负值=过度自信，正值=不足自信。 */
      const gap = b.conf === null ? null : b.acc - b.conf;
      const tone = gap === null ? '' : gap < -1e-9 ? ' svg-bar--over' : gap > 1e-9 ? ' svg-bar--under' : ' svg-bar--even';
      if (gap !== null && gap < -1e-9) over += 1;
      if (gap !== null && gap > 1e-9) under += 1;
      const rect = s('rect', {
        class: 'svg-bar' + tone, x: bx, y: by, width: bw, height: Math.max(0, yBot - by), rx: 2,
      });
      const toneText = gap === null ? '' : (gap < -1e-9 ? '，过度自信 ' : gap > 1e-9 ? '，不足自信 ' : '，与置信度持平 ') +
        (gap === null ? '' : Math.abs(gap).toFixed(3));
      rect.appendChild(s('title', null,
        '置信度 ' + b.lower.toFixed(3) + '–' + b.upper.toFixed(3) +
        '：准确率 ' + (b.acc === null ? '—' : b.acc.toFixed(3)) +
        '，平均置信度 ' + (b.conf === null ? '—' : b.conf.toFixed(3)) +
        '，样本 ' + (b.count === null ? '—' : b.count) + ' 条' + toneText));
      svg.appendChild(rect);
      if (gap !== null && Math.abs(gap) > 1e-9) {
        /* 竖线连接柱顶与理想校准线，直观显示校准差距。 */
        svg.appendChild(s('line', {
          class: 'svg-gap', x1: sx(b.conf as number), x2: sx(b.conf as number), y1: sy(Math.max(0, Math.min(1, b.conf as number))), y2: by,
        }));
      }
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
  container.appendChild(legend([
    { cls: 'swatch--over', text: '过度自信（准确率 < 平均置信度）' + (over ? ' ' + over + ' 箱' : '') },
    { cls: 'swatch--under', text: '不足自信（准确率 > 平均置信度）' + (under ? ' ' + under + ' 箱' : '') },
  ]));

  capEl.textContent = '柱高为各分箱的实际准确率，虚线为理想校准；柱色表示准确率与平均置信度的高低关系，' +
    '细竖线连接柱顶与理想校准线（校准差距）。下方灰色条为箱内样本数。' +
    (rel.nBins ? '分箱数 ' + rel.nBins + '（等宽）。' : '') +
    (rel.inferred ? '后端未提供分箱边界，横轴位置按等宽区间推断。' : '');

  const table = h('table', { class: 'minitable' });
  table.appendChild(h('thead', null, h('tr', null,
    h('th', { scope: 'col', text: '区间' }),
    h('th', { scope: 'col', text: '样本数' }),
    h('th', { scope: 'col', text: '准确率' }),
    h('th', { scope: 'col', text: '平均置信度' }),
    h('th', { scope: 'col', text: '准确率 − 置信度' }))));
  const tb = h('tbody');
  bins.forEach((b) => {
    const rangeText = b.lower !== null && b.upper !== null
      ? b.lower.toFixed(3) + '–' + b.upper.toFixed(3)
      : '—';
    const gap = b.acc !== null && b.conf !== null ? b.acc - b.conf : null;
    tb.appendChild(h('tr', null,
      h('th', { scope: 'row', text: rangeText }),
      h('td', { text: b.count === null ? '—' : fmtInt(b.count) }),
      h('td', { text: b.acc === null ? '—' : fmt4(b.acc) }),
      h('td', { text: b.conf === null ? '—' : fmt4(b.conf) }),
      h('td', { text: gap === null ? '—' : (gap > 0 ? '+' : '') + gap.toFixed(4) })));
  });
  table.appendChild(tb);
  tableEl.appendChild(table);
}

/* ---------- 图表：风险—覆盖 ---------- */

function nearestPointIndex(pts: RiskPoint[], coverage: number): number {
  let lo = 0;
  let hi = pts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid].coverage < coverage) lo = mid + 1; else hi = mid;
  }
  if (lo > 0 && Math.abs(pts[lo - 1].coverage - coverage) < Math.abs(pts[lo].coverage - coverage)) return lo - 1;
  return lo;
}

function analysisTotal(): number | null {
  const a = state.analysis;
  if (a) {
    const n = num(pick(a.raw, 'n_samples', 'n', 'total', 'count'));
    if (n !== null) return n;
  }
  return state.overview ? state.overview.n : null;
}

function renderRiskCoverage(container: HTMLElement, capEl: HTMLElement, tableEl: HTMLElement, rc: RiskCoverageData | null): void {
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

  const sx = (v: number) => x0 + v * (x1 - x0);
  const sy = (v: number) => yBot - (v / yMax) * (yBot - yTop);

  const svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-labelledby': 'rc-title rc-desc' });
  svg.appendChild(s('title', { id: 'rc-title' }, '风险—覆盖曲线'));
  svg.appendChild(s('desc', { id: 'rc-desc' },
    '共 ' + pts.length + ' 个点；覆盖率从 ' + pts[0].coverage.toFixed(2) + ' 到 ' +
    pts[pts.length - 1].coverage.toFixed(2) + '，风险最高 ' + maxRisk.toFixed(4) +
    (baselineRisk === null ? '；后端未提供随机拒答基线。' : '；虚线为随机拒答基线 ' + baselineRisk.toFixed(4) + '。')));

  const tickCount = 4;
  for (let i = 0; i <= tickCount; i++) {
    const v = (yMax / tickCount) * i;
    svg.appendChild(s('line', { class: 'svg-grid', x1: x0, x2: x1, y1: sy(v), y2: sy(v) }));
    svg.appendChild(s('text', { class: 'svg-axis', x: x0 - 8, y: sy(v) + 4, 'text-anchor': 'end' }, v.toFixed(yMax < 0.1 ? 3 : 2)));
  }
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svg.appendChild(s('line', { class: 'svg-axis-line', x1: sx(v), x2: sx(v), y1: yBot, y2: yBot + 5 }));
    svg.appendChild(s('text', { class: 'svg-axis', x: sx(v), y: yBot + 19, 'text-anchor': 'middle' }, v.toFixed(2)));
  }

  /* 曲线下阴影：填充到横轴（风险 0）。 */
  const first = pts[0];
  const last = pts[pts.length - 1];
  const linePath = pts.map((p, i) => (i === 0 ? 'M' : 'L') + sx(p.coverage).toFixed(2) + ' ' + sy(p.risk).toFixed(2)).join(' ');
  const areaPath = linePath + ' L' + sx(last.coverage).toFixed(2) + ' ' + yBot + ' L' + sx(first.coverage).toFixed(2) + ' ' + yBot + ' Z';
  svg.appendChild(s('path', { class: 'svg-area', d: areaPath }));

  if (baselineRisk !== null) {
    svg.appendChild(s('line', { class: 'svg-baseline', x1: x0, x2: x1, y1: sy(baselineRisk), y2: sy(baselineRisk) }));
    svg.appendChild(s('text', {
      class: 'svg-axis svg-halo', x: x0 + 6, y: sy(baselineRisk) - 6, 'text-anchor': 'start',
    }, '随机拒答基线 ' + fmtPct(baselineRisk, 2)));
  }

  svg.appendChild(s('path', { class: 'svg-line', d: linePath }));

  if (pts.length <= 60) {
    pts.forEach((p) => {
      const dot = s('circle', { class: 'svg-dot', cx: sx(p.coverage), cy: sy(p.risk), r: 2.4 });
      dot.appendChild(s('title', null,
        '覆盖率 ' + p.coverage.toFixed(3) + '，风险 ' + p.risk.toFixed(4) +
        (p.kept === null ? '' : '，保留 ' + p.kept + ' 条') +
        (p.threshold === null ? '' : '，阈值 ' + p.threshold)));
      svg.appendChild(dot);
    });
  }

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

  /* 悬停读数：一次二分查找，不为每个点绑定监听，避免影响运行期间性能。 */
  const guide = s('line', { class: 'svg-guide', x1: x0, x2: x0, y1: yTop, y2: yBot, visibility: 'hidden' });
  const focus = s('circle', { class: 'svg-dot--focus', cx: x0, cy: yBot, r: 4.5, visibility: 'hidden' });
  const overlay = s('rect', { class: 'svg-hit-area', x: x0, y: yTop, width: x1 - x0, height: yBot - yTop, fill: 'transparent' });
  svg.appendChild(guide);
  svg.appendChild(focus);
  svg.appendChild(overlay);
  container.appendChild(svg);

  const tip = ensureTip(container);
  const setHover = (ev: Event) => {
    const me = ev as MouseEvent;
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const vx = ((me.clientX - rect.left) / rect.width) * W;
    const cov = Math.max(0, Math.min(1, (vx - x0) / (x1 - x0)));
    const p = pts[nearestPointIndex(pts, cov)];
    const px = sx(p.coverage);
    guide.setAttribute('x1', String(px));
    guide.setAttribute('x2', String(px));
    guide.setAttribute('visibility', 'visible');
    focus.setAttribute('cx', String(px));
    focus.setAttribute('cy', String(sy(p.risk)));
    focus.setAttribute('visibility', 'visible');
    const keptText = p.kept !== null
      ? fmtInt(p.kept) + ' 条'
      : (nTotal !== null ? '≈ ' + fmtInt(Math.round(p.coverage * nTotal)) + ' 条（按覆盖率折算）' : '后端未提供');
    const lines = [
      '风险（错误率） ' + fmtPct(p.risk, 2),
      '保留数 ' + keptText,
    ];
    if (p.rejected !== null) lines.push('拒答数 ' + fmtInt(p.rejected) + ' 条');
    if (p.threshold !== null) lines.push('置信度阈值 ' + p.threshold);
    if (baselineRisk !== null) lines.push('随机基线 ' + fmtPct(baselineRisk, 2));
    showTip(tip, container, me.clientX, me.clientY, '覆盖率 ' + fmtPct(p.coverage, 2), lines);
  };
  const clearHover = () => {
    guide.setAttribute('visibility', 'hidden');
    focus.setAttribute('visibility', 'hidden');
    hideTip(tip);
  };
  overlay.addEventListener('mousemove', setHover);
  overlay.addEventListener('mouseleave', clearHover);

  const opText = rc.operating
    ? '红圈为后端标注的当前工作点（覆盖 ' + fmtPct(rc.operating.coverage, 2) + '、风险 ' + fmtPct(rc.operating.risk, 2) + '），仅作位置标记，界面不提供阈值调节。'
    : (rc.operatingProvided
      ? '后端提供了 operating_point 字段但无法解析，图中不标注工作点。'
      : '后端未提供工作点（operating_point），图中不标注工作点。');
  capEl.textContent = '按置信度从高到低保留样本：横轴为保留比例，纵轴为保留样本中的错误率，曲线越低越好；浅色阴影为曲线下面积。' +
    (baselineRisk !== null
      ? '虚线为随机拒答基线（' + fmtPct(baselineRisk, 2) + '）' +
        (rc.baseline && rc.baseline.description ? '：' + rc.baseline.description + '。' : '，即整体错误率常数线。')
      : '后端未提供随机拒答基线，图中不绘制基线。') +
    opText + '悬停可查看该点的覆盖率、风险与保留数。';

  const table = h('table', { class: 'minitable' });
  table.appendChild(h('thead', null, h('tr', null,
    h('th', { scope: 'col', text: '覆盖率' }),
    h('th', { scope: 'col', text: '风险' }),
    h('th', { scope: 'col', text: '保留数' }),
    h('th', { scope: 'col', text: '拒答数' }),
    h('th', { scope: 'col', text: '阈值' }))));
  const tb = h('tbody');
  pts.forEach((p) => {
    tb.appendChild(h('tr', null,
      h('th', { scope: 'row', text: p.coverage.toFixed(3) }),
      h('td', { text: p.risk.toFixed(4) }),
      h('td', { text: p.kept === null ? '—' : fmtInt(p.kept) }),
      h('td', { text: p.rejected === null ? '—' : fmtInt(p.rejected) }),
      h('td', { text: p.threshold === null ? '—' : String(p.threshold) })));
  });
  table.appendChild(tb);
  tableEl.appendChild(table);
}

/* ---------- 预测明细派生的错误分布 ---------- */

const MECH_ORDER = ['negation', 'contrast', 'both', 'plain'];
const MECH_LABELS: Record<string, string> = {
  negation: '含否定',
  contrast: '含转折',
  both: '否定 + 转折',
  plain: '无标记',
};
const LENGTH_EDGES = [0, 50, 100, 200, 400];
const LENGTH_LABELS = ['< 50', '50–99', '100–199', '200–399', '≥ 400'];

/** FN = 真实正向误判为负向；FP = 真实负向误判为正向；无标注或预测正确返回 null。 */
function errorKindOf(row: Prediction): ErrorKind | null {
  if (row.label.code === null || row.pred.code === null) return null;
  if (row.label.code === row.pred.code) return null;
  return row.label.code === 1 ? 'fn' : 'fp';
}

/** 语言机制分组：优先用后端 slice，其次用 negation / contrast 标记。 */
function mechanismOf(row: Prediction): string | null {
  const raw = row.slice ? row.slice.trim().toLowerCase() : null;
  if (raw && MECH_ORDER.indexOf(raw) >= 0) return raw;
  if (row.negation === null && row.contrast === null) return null;
  if (row.negation && row.contrast) return 'both';
  if (row.negation) return 'negation';
  if (row.contrast) return 'contrast';
  return 'plain';
}

function lengthBinIndex(len: number): number {
  for (let i = LENGTH_EDGES.length - 1; i >= 0; i--) {
    if (len >= LENGTH_EDGES[i]) return i;
  }
  return 0;
}

function buildErrorHistogram(rows: Prediction[]): { bins: ErrorHistBin[]; lo: number; hi: number; fn: number; fp: number } {
  const errors = rows.filter((r) => errorKindOf(r) !== null && r.conf !== null);
  const confs = errors.map((r) => r.conf as number);
  const minConf = confs.length ? Math.min.apply(null, confs) : 1;
  /* 预测类别置信度 = max(p, 1−p) ≥ 0.5；低于 0.5 时退回 [0, 1] 以免样本落在区间外。 */
  const lo = minConf >= 0.5 ? 0.5 : 0;
  const hi = 1;
  const nBins = 10;
  const bins: ErrorHistBin[] = [];
  for (let i = 0; i < nBins; i++) {
    bins.push({ lo: lo + ((hi - lo) * i) / nBins, hi: lo + ((hi - lo) * (i + 1)) / nBins, fn: 0, fp: 0 });
  }
  let fn = 0;
  let fp = 0;
  errors.forEach((r) => {
    const conf = r.conf as number;
    const idx = Math.min(nBins - 1, Math.max(0, Math.floor(((conf - lo) / (hi - lo)) * nBins)));
    if (errorKindOf(r) === 'fn') { bins[idx].fn += 1; fn += 1; } else { bins[idx].fp += 1; fp += 1; }
  });
  return { bins: bins, lo: lo, hi: hi, fn: fn, fp: fp };
}

function buildMechanismStats(rows: Prediction[]): { groups: MechanismGroupStat[]; covered: number } {
  const acc: Record<string, { n: number; errors: number }> = {};
  MECH_ORDER.forEach((k) => { acc[k] = { n: 0, errors: 0 }; });
  let covered = 0;
  rows.forEach((r) => {
    const key = mechanismOf(r);
    if (!key) return;
    covered += 1;
    acc[key].n += 1;
    if (errorKindOf(r) !== null) acc[key].errors += 1;
  });
  const groups = MECH_ORDER.map((key) => ({
    key: key,
    name: MECH_LABELS[key] || key,
    n: acc[key].n,
    errors: acc[key].errors,
    rate: acc[key].n ? acc[key].errors / acc[key].n : null,
  }));
  return { groups: groups, covered: covered };
}

function buildLengthStats(rows: Prediction[]): { bins: LengthBinStat[]; overall: number | null; covered: number } {
  const bins: LengthBinStat[] = LENGTH_EDGES.map((lo, i) => ({
    key: 'len:' + i,
    label: LENGTH_LABELS[i] || String(lo),
    lo: lo,
    hi: i + 1 < LENGTH_EDGES.length ? LENGTH_EDGES[i + 1] : null,
    n: 0,
    errors: 0,
    rate: null,
  }));
  let covered = 0;
  let errors = 0;
  rows.forEach((r) => {
    if (r.reviewLength === null) return;
    const bin = bins[lengthBinIndex(r.reviewLength)];
    covered += 1;
    bin.n += 1;
    if (errorKindOf(r) !== null) { bin.errors += 1; errors += 1; }
  });
  bins.forEach((b) => { b.rate = b.n ? b.errors / b.n : null; });
  return { bins: bins, overall: covered ? errors / covered : null, covered: covered };
}

function renderErrorHistogram(container: HTMLElement, capEl: HTMLElement, tableEl: HTMLElement, rows: Prediction[]): void {
  clear(container);
  clear(tableEl);
  const data = buildErrorHistogram(rows);
  if (!data.fn && !data.fp) {
    capEl.textContent = '';
    setChartMeta(container, capEl, false);
    renderState(container, {
      kind: 'empty', compact: true, title: '没有可统计的错误样本',
      message: '预测明细中没有带真实标签的预测错误样本，或没有可用的置信度。',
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
  /* 计数轴使用整数刻度，避免出现 12.5 / 37.5 之类的半条。 */
  const yMax = Math.max(4, Math.ceil(maxCount / 4) * 4);
  const sx = (v: number) => x0 + ((v - data.lo) / (data.hi - data.lo)) * (x1 - x0);
  const sy = (v: number) => yBot - (v / yMax) * (yBot - yTop);

  const svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-labelledby': 'eh-title eh-desc' });
  svg.appendChild(s('title', { id: 'eh-title' }, 'FN 与 FP 的置信度分布'));
  svg.appendChild(s('desc', { id: 'eh-desc' },
    '共 ' + (data.fn + data.fp) + ' 条错误：FN ' + data.fn + ' 条，FP ' + data.fp + ' 条；横轴为预测类别置信度。'));

  for (let i = 0; i <= 4; i++) {
    const v = (yMax / 4) * i;
    svg.appendChild(s('line', { class: 'svg-grid', x1: x0, x2: x1, y1: sy(v), y2: sy(v) }));
    svg.appendChild(s('text', { class: 'svg-axis', x: x0 - 8, y: sy(v) + 4, 'text-anchor': 'end' }, String(Math.round(v))));
  }

  data.bins.forEach((b, i) => {
    const bx = sx(b.lo);
    const bw = sx(b.hi) - bx;
    const inner = Math.max(2, bw - 6);
    const half = inner / 2 - 1;
    const pairs: Array<{ kind: ErrorKind; count: number; x: number }> = [
      { kind: 'fp', count: b.fp, x: bx + 3 },
      { kind: 'fn', count: b.fn, x: bx + 3 + half + 2 },
    ];
    pairs.forEach((pair) => {
      if (!pair.count) return;
      const y = sy(pair.count);
      const group = s('g');
      const rect = s('rect', {
        class: 'svg-bar ' + (pair.kind === 'fn' ? 'svg-bar--fn' : 'svg-bar--fp'),
        x: pair.x, y: y, width: half, height: Math.max(0, yBot - y), rx: 2,
      });
      const kindText = pair.kind === 'fn' ? 'FN（真实正向 → 预测负向）' : 'FP（真实负向 → 预测正向）';
      const rangeText = b.lo.toFixed(2) + '–' + b.hi.toFixed(2);
      group.appendChild(s('title', null, kindText + '，置信度 ' + rangeText + '：' + pair.count + ' 条。点击在预测明细中筛选。'));
      group.appendChild(rect);
      const isLast = i === data.bins.length - 1;
      const lo = b.lo;
      const hi = b.hi;
      makeHit(group, {
        key: 'hist:' + pair.kind + ':' + i,
        source: 'FN/FP 置信度分布',
        label: kindText + ' · 置信度 ' + rangeText,
        filters: {
          correct: 'wrong',
          label: pair.kind === 'fn' ? '1' : '0',
          pred: pair.kind === 'fn' ? '0' : '1',
          sort: 'conf_desc',
        },
        test: (row) => row.conf !== null && row.conf >= lo && (isLast ? row.conf <= hi : row.conf < hi),
      }, kindText + '，置信度 ' + rangeText + '，' + pair.count + ' 条，点击在预测明细中筛选');
      svg.appendChild(group);
    });
  });

  svg.appendChild(s('line', { class: 'svg-axis-line', x1: x0, x2: x1, y1: yBot, y2: yBot }));
  data.bins.forEach((b, i) => {
    if (i % 2 !== 0) return;
    svg.appendChild(s('text', { class: 'svg-axis', x: sx(b.lo), y: yBot + 18, 'text-anchor': 'middle' }, b.lo.toFixed(2)));
  });
  svg.appendChild(s('text', { class: 'svg-axis', x: x1, y: yBot + 18, 'text-anchor': 'end' }, data.hi.toFixed(2)));
  svg.appendChild(s('text', { class: 'svg-label', x: (x0 + x1) / 2, y: H - 12, 'text-anchor': 'middle' }, '预测类别置信度'));
  svg.appendChild(s('text', {
    class: 'svg-label', x: 16, y: (yTop + yBot) / 2, 'text-anchor': 'middle',
    transform: 'rotate(-90 16 ' + (yTop + yBot) / 2 + ')',
  }, '错误条数'));

  container.appendChild(svg);
  container.appendChild(legend([
    { cls: 'swatch--fp', text: 'FP（真实负向 → 预测正向）' },
    { cls: 'swatch--fn', text: 'FN（真实正向 → 预测负向）' },
  ]));

  capEl.textContent = '仅统计预测错误的样本，共 ' + fmtInt(data.fn + data.fp) + ' 条（FN ' + fmtInt(data.fn) +
    ' 条、FP ' + fmtInt(data.fp) + ' 条）；横轴为预测类别置信度，区间 [' + data.lo.toFixed(2) + ', ' + data.hi.toFixed(2) +
    '] 等宽 10 箱。点击柱体可在预测明细中筛选对应样本，再次点击取消。';

  const table = h('table', { class: 'minitable' });
  table.appendChild(h('thead', null, h('tr', null,
    h('th', { scope: 'col', text: '置信度区间' }),
    h('th', { scope: 'col', text: 'FN' }),
    h('th', { scope: 'col', text: 'FP' }),
    h('th', { scope: 'col', text: '合计' }))));
  const tb = h('tbody');
  data.bins.forEach((b) => {
    tb.appendChild(h('tr', null,
      h('th', { scope: 'row', text: b.lo.toFixed(2) + '–' + b.hi.toFixed(2) }),
      h('td', { text: fmtInt(b.fn) }),
      h('td', { text: fmtInt(b.fp) }),
      h('td', { text: fmtInt(b.fn + b.fp) })));
  });
  table.appendChild(tb);
  tableEl.appendChild(table);
}

function renderMechanismGroups(container: HTMLElement, capEl: HTMLElement, tableEl: HTMLElement, rows: Prediction[]): void {
  clear(container);
  clear(tableEl);
  const data = buildMechanismStats(rows);
  if (!data.covered) {
    capEl.textContent = '';
    setChartMeta(container, capEl, false);
    renderState(container, {
      kind: 'empty', compact: true, title: '未提供语言机制分组',
      message: '预测明细未包含 slice、negation 或 contrast 字段，无法按语言机制分组。',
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

  const svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-labelledby': 'mech-title mech-desc' });
  svg.appendChild(s('title', { id: 'mech-title' }, '语言机制分组的错误数与错误率'));
  svg.appendChild(s('desc', { id: 'mech-desc' },
    data.groups.map((g) => g.name + ' ' + g.errors + '/' + g.n).join('；') + '。'));

  data.groups.forEach((g, i) => {
    const y = top + i * rowH;
    const group = s('g');
    const rateText = g.rate === null ? '—' : fmtPct(g.rate, 1);
    group.appendChild(s('title', null,
      g.name + '：样本 ' + g.n + ' 条，错误 ' + g.errors + ' 条，错误率 ' + rateText + '。点击在预测明细中筛选。'));
    group.appendChild(s('text', { class: 'svg-label', x: labelX, y: y + 24, 'text-anchor': 'end' }, g.name));
    group.appendChild(s('rect', { class: 'svg-bar--track', x: barX0, y: y + 10, width: barX1 - barX0, height: 18, rx: 3 }));
    if (g.errors > 0) {
      group.appendChild(s('rect', {
        class: 'svg-bar svg-bar--err',
        x: barX0, y: y + 10, width: Math.max(2, ((barX1 - barX0) * g.errors) / maxErrors), height: 18, rx: 3,
      }));
    }
    group.appendChild(s('text', { class: 'svg-num', x: numX, y: y + 24, 'text-anchor': 'end' },
      g.n ? g.errors + ' / ' + g.n + ' · ' + rateText : '无样本'));
    const key = g.key;
    makeHit(group, {
      key: 'mech:' + key,
      source: '语言机制分组',
      label: g.name + '（' + g.errors + ' / ' + g.n + ' 条错误）',
      filters: { sort: 'error_first' },
      test: (row) => mechanismOf(row) === key,
    }, g.name + '：样本 ' + g.n + ' 条，错误 ' + g.errors + ' 条，点击在预测明细中筛选');
    svg.appendChild(group);
  });

  svg.appendChild(s('text', { class: 'svg-axis', x: barX0, y: H - 12 }, '横条长度 = 错误条数（最多 ' + fmtInt(maxErrors) + ' 条）；右侧为 错误数 / 样本数 · 错误率'));

  container.appendChild(svg);

  capEl.textContent = '按语言机制分组统计预测明细：横条为错误条数，右侧为错误数 / 样本数与错误率。' +
    '分组标记来自后端规则候选（slice / negation / contrast），仅用于定位复查对象。点击任一分组可在预测明细中筛选。';

  const table = h('table', { class: 'minitable' });
  table.appendChild(h('thead', null, h('tr', null,
    h('th', { scope: 'col', text: '分组' }),
    h('th', { scope: 'col', text: '样本数' }),
    h('th', { scope: 'col', text: '错误数' }),
    h('th', { scope: 'col', text: '错误率' }))));
  const tb = h('tbody');
  data.groups.forEach((g) => {
    tb.appendChild(h('tr', null,
      h('th', { scope: 'row', text: g.name }),
      h('td', { text: fmtInt(g.n) }),
      h('td', { text: fmtInt(g.errors) }),
      h('td', { text: g.rate === null ? '—' : fmt4(g.rate) })));
  });
  table.appendChild(tb);
  tableEl.appendChild(table);
}

function renderLengthBins(container: HTMLElement, capEl: HTMLElement, tableEl: HTMLElement, rows: Prediction[]): void {
  clear(container);
  clear(tableEl);
  const data = buildLengthStats(rows);
  if (!data.covered) {
    capEl.textContent = '';
    setChartMeta(container, capEl, false);
    renderState(container, {
      kind: 'empty', compact: true, title: '没有可用的评论长度',
      message: '预测明细未包含 review_length 字段，且评论文本为空。',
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
  const maxRate = Math.max.apply(null, data.bins.map((b) => (b.rate === null ? 0 : b.rate)).concat([data.overall === null ? 0 : data.overall]));
  const yMax = niceMax(maxRate);
  const sy = (v: number) => yBot - (v / yMax) * (yBot - yTop);
  const band = (x1 - x0) / data.bins.length;
  const barW = Math.min(46, band - 22);

  const svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-labelledby': 'len-title len-desc' });
  svg.appendChild(s('title', { id: 'len-title' }, '评论长度分箱的错误率'));
  svg.appendChild(s('desc', { id: 'len-desc' },
    data.bins.map((b) => b.label + ' 字符：' + (b.rate === null ? '无样本' : fmtPct(b.rate, 1))).join('；') + '。'));

  for (let i = 0; i <= 4; i++) {
    const v = (yMax / 4) * i;
    svg.appendChild(s('line', { class: 'svg-grid', x1: x0, x2: x1, y1: sy(v), y2: sy(v) }));
    svg.appendChild(s('text', { class: 'svg-axis', x: x0 - 8, y: sy(v) + 4, 'text-anchor': 'end' }, fmtPct(v, 0)));
  }

  if (data.overall !== null) {
    svg.appendChild(s('line', { class: 'svg-baseline', x1: x0, x2: x1, y1: sy(data.overall), y2: sy(data.overall) }));
    svg.appendChild(s('text', {
      class: 'svg-axis svg-halo', x: x1 - 4, y: sy(data.overall) - 6, 'text-anchor': 'end',
    }, '整体错误率 ' + fmtPct(data.overall, 2)));
  }

  data.bins.forEach((b, i) => {
    const cx = x0 + band * i + band / 2;
    const group = s('g');
    const rateText = b.rate === null ? '无样本' : fmtPct(b.rate, 1);
    group.appendChild(s('title', null,
      '评论长度 ' + b.label + ' 字符：样本 ' + b.n + ' 条，错误 ' + b.errors + ' 条，错误率 ' + rateText + '。点击在预测明细中筛选。'));
    if (b.rate !== null) {
      const y = sy(b.rate);
      group.appendChild(s('rect', {
        class: 'svg-bar svg-bar--err', x: cx - barW / 2, y: y, width: barW, height: Math.max(0, yBot - y), rx: 2,
      }));
      group.appendChild(s('text', { class: 'svg-num', x: cx, y: y - 6, 'text-anchor': 'middle' }, rateText));
    } else {
      group.appendChild(s('text', { class: 'svg-axis', x: cx, y: yBot - 6, 'text-anchor': 'middle' }, '无样本'));
    }
    group.appendChild(s('text', { class: 'svg-axis', x: cx, y: yBot + 18, 'text-anchor': 'middle' }, b.label));
    group.appendChild(s('text', { class: 'svg-axis', x: cx, y: yBot + 34, 'text-anchor': 'middle' }, 'n=' + fmtInt(b.n)));
    const lo = b.lo;
    const hi = b.hi;
    makeHit(group, {
      key: b.key,
      source: '评论长度分箱',
      label: b.label + ' 字符（' + b.errors + ' / ' + b.n + ' 条错误）',
      filters: { sort: 'error_first' },
      test: (row) => row.reviewLength !== null && row.reviewLength >= lo && (hi === null || row.reviewLength < hi),
    }, '评论长度 ' + b.label + ' 字符：样本 ' + b.n + ' 条，错误 ' + b.errors + ' 条，点击在预测明细中筛选');
    svg.appendChild(group);
  });

  svg.appendChild(s('line', { class: 'svg-axis-line', x1: x0, x2: x1, y1: yBot, y2: yBot }));
  svg.appendChild(s('text', { class: 'svg-label', x: (x0 + x1) / 2, y: H - 10, 'text-anchor': 'middle' }, '评论长度（字符）'));
  svg.appendChild(s('text', {
    class: 'svg-label', x: 16, y: (yTop + yBot) / 2, 'text-anchor': 'middle',
    transform: 'rotate(-90 16 ' + (yTop + yBot) / 2 + ')',
  }, '错误率'));

  container.appendChild(svg);

  capEl.textContent = '按评论长度（字符数，后端 review_length，缺失时按评论文本长度计算）分箱统计错误率；' +
    '虚线为同一批样本的整体错误率' + (data.overall === null ? '' : '（' + fmtPct(data.overall, 2) + '）') +
    '。点击任一分箱可在预测明细中筛选该长度区间的样本。';

  const table = h('table', { class: 'minitable' });
  table.appendChild(h('thead', null, h('tr', null,
    h('th', { scope: 'col', text: '长度区间（字符）' }),
    h('th', { scope: 'col', text: '样本数' }),
    h('th', { scope: 'col', text: '错误数' }),
    h('th', { scope: 'col', text: '错误率' }))));
  const tb = h('tbody');
  data.bins.forEach((b) => {
    tb.appendChild(h('tr', null,
      h('th', { scope: 'row', text: b.label }),
      h('td', { text: fmtInt(b.n) }),
      h('td', { text: fmtInt(b.errors) }),
      h('td', { text: b.rate === null ? '—' : fmt4(b.rate) })));
  });
  table.appendChild(tb);
  tableEl.appendChild(table);
}

/** 由预测明细渲染三张错误分布图；运行进行中时暂停渲染。 */
export function renderErrorCharts(): void {
  const busyBox = $('#analysis-busy');
  if (state.busy) {
    state.pendingRender = true;
    if (busyBox) busyBox.hidden = false;
    return;
  }

  const targets = [$('#chart-errhist'), $('#chart-mech'), $('#chart-length')];
  const caps = [$('#cap-errhist'), $('#cap-mech'), $('#cap-length')];
  const tables = [$('#table-errhist'), $('#table-mech'), $('#table-length')];
  const p = state.predictions;

  if (p.error) {
    caps.forEach((c, i) => { c.textContent = ''; setChartMeta(targets[i], c, false); });
    tables.forEach((t) => clear(t));
    targets.forEach((box) => renderState(box, {
      kind: 'error', compact: true, title: '预测明细加载失败', message: p.error ? p.error.message : '',
      retry: () => { void loadPredictions().then(renderErrorCharts); },
    }));
    refreshExportButtons();
    return;
  }

  if (!p.loaded) {
    targets.forEach((box, i) => { setChartMeta(box, caps[i], false); renderState(box, { kind: 'loading' }); });
    tables.forEach((t) => clear(t));
    refreshExportButtons();
    return;
  }

  if (!p.rows.length) {
    caps.forEach((c, i) => { c.textContent = ''; setChartMeta(targets[i], c, false); });
    tables.forEach((t) => clear(t));
    targets.forEach((box) => renderState(box, {
      kind: 'empty', compact: true, title: '没有预测明细', message: '后端返回了空列表，无法统计错误分布。',
    }));
    refreshExportButtons();
    return;
  }

  renderErrorHistogram(targets[0], caps[0], tables[0], p.rows);
  renderMechanismGroups(targets[1], caps[1], tables[1], p.rows);
  renderLengthBins(targets[2], caps[2], tables[2], p.rows);
  refreshExportButtons();
}

/* ---------- 切片表 ---------- */

function renderSlices(a: Analysis): void {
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
    const classes: string[] = [];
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

/* ---------- 区块渲染编排 ---------- */

export function renderAnalysis(): void {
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
      message: state.analysisError ? state.analysisError.message : '',
      retry: loadAnalysis,
    }));
    renderState($('#slices-body'), {
      kind: 'error', compact: true, title: '切片分析不可用', message: state.analysisError ? state.analysisError.message : '', retry: loadAnalysis,
    });
    renderErrorCharts();
    return;
  }

  if (!state.analysis) {
    targets.forEach((box, i) => {
      setChartMeta(box, caps[i], false);
      renderState(box, { kind: 'loading' });
    });
    renderState($('#slices-body'), { kind: 'loading' });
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

/* ---------- 域外诊断 ---------- */

export function renderOod(): void {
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

  const analysis = state.analysis;
  const ext = analysis.externalDiagnostic;
  let entries = analysis.ood;

  if (ext) {
    if (ext.exists === false) {
      body.hidden = true;
      clear(body);
      renderState(stateBox, {
        kind: 'empty',
        title: '没有域外诊断数据',
        message: (ext.note ? ext.note + ' ' : '') + '后端报告 external_diagnostic.exists=false，transfer_summary 不存在。',
        detail: ext.source ? '来源路径：' + ext.source : '',
        retry: loadAnalysis,
      });
      return;
    }
    if (!ext.summary) {
      body.hidden = true;
      clear(body);
      renderState(stateBox, {
        kind: 'empty',
        title: '域外诊断没有可展示的数据',
        message: ext.exists === true
          ? '后端报告 external_diagnostic.exists=true，但 summary 缺失或不是对象。'
          : 'external_diagnostic 未提供可识别的 summary 对象。',
        detail: ext.source ? '来源路径：' + ext.source : '',
        retry: loadAnalysis,
      });
      return;
    }
    entries = normalizeExternalSummary(ext.summary);
  }

  if (!entries.length) {
    body.hidden = true;
    renderState(stateBox, {
      kind: 'empty',
      title: '没有域外诊断数据',
      message: ext
        ? '/api/analysis 的 external_diagnostic.summary 没有可识别的指标条目。'
        : '/api/analysis 未包含 ood（或同类）字段。',
      retry: loadAnalysis,
    });
    return;
  }

  clear(stateBox);
  if (ext && (ext.note || ext.source)) {
    const meta = h('div', { style: 'margin-bottom: var(--sp-4)' });
    if (ext.note) meta.appendChild(h('p', { class: 'card__hint', text: ext.note }));
    if (ext.source) meta.appendChild(h('p', { class: 'card__hint mono', text: '来源：' + ext.source }));
    stateBox.appendChild(meta);
  }
  clear(body);
  body.hidden = false;

  entries.forEach((entry) => {
    const card = h('article', { class: 'card ood-card' });
    const head = h('div', { class: 'ood-card__head' });
    head.appendChild(h('h3', { class: 'ood-card__name', text: entry.name }));
    head.appendChild(h('span', { class: 'chip chip--warn', text: '仅作诊断' }));
    card.appendChild(head);

    if (entry.source) card.appendChild(h('p', { class: 'card__hint mono', text: entry.source }));

    const metricDefs: Array<[string, string]> = [
      ['样本数', entry.metrics.n === null ? null : fmtInt(entry.metrics.n)],
      ['Accuracy', entry.metrics.accuracy === null ? null : fmt4(entry.metrics.accuracy)],
      ['Macro-F1', entry.metrics.macroF1 === null ? null : fmt4(entry.metrics.macroF1)],
      ['负类召回', entry.metrics.negRecall === null ? null : fmt4(entry.metrics.negRecall)],
      ['正类召回', entry.metrics.posRecall === null ? null : fmt4(entry.metrics.posRecall)],
      ['ECE', entry.metrics.ece === null ? null : fmt4(entry.metrics.ece)],
      ['错误数', entry.metrics.errors === null ? null : fmtInt(entry.metrics.errors)],
    ].filter((pair): pair is [string, string] => pair[1] !== null);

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
      const parts: string[] = [];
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

/* ---------- 加载 ---------- */

export async function loadAnalysis(): Promise<void> {
  setEndpointStatus('analysis', 'loading');
  state.analysisError = null;
  try {
    state.analysis = parseAnalysis(await request(API.analysis));
    if (!state.analysis) throw new Error('分析接口返回的内容无法解析。');
    setEndpointStatus('analysis', 'ok');
  } catch (err) {
    const e = asError(err);
    state.analysis = null;
    state.analysisError = e;
    setEndpointStatus('analysis', 'error', e.message);
  }
  renderAnalysis();
  renderOod();
}
