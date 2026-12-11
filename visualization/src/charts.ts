/**
 * 诊断图表（/api/analysis）：混淆矩阵、可靠性图、风险—覆盖曲线、语言切片与域外诊断。
 * 全部由后端分析结果直接绘制，只读，无阈值或调参控件。
 */

import { $, h, s, clear, isObj, pick, firstObj, firstArray, num, str, toBool, toStrings, normalizeLabel, fmtInt, fmt4 } from './utils';
import { unwrap } from './overview';
import type { ConfusionData, ReliabilityData, ReliabilityBin, RiskPoint, RiskCoverageData, SliceEntry, OodEntry, Analysis } from './types';
import { SLICE_NAMES, OOD_NAMES, API } from './constants';
import { state, setEndpointStatus, busyGuard, renderState } from './state';
import { request, asError } from './api';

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

/* ---------- 解析：风险—覆盖 ---------- */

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

  const out = points.map((p: unknown): RiskPoint | null => {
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
  }).filter((p): p is RiskPoint => p !== null);

  if (!out.length) return null;
  out.sort((a, b) => a.coverage - b.coverage);

  const op = firstObj(src, ['operating_point', 'current', 'current_point']);
  let operating: RiskPoint | null = null;
  if (op) {
    const coverage = num(pick(op, 'coverage', 'cov', 'x'));
    const risk = num(pick(op, 'risk', 'error_rate', 'y'));
    const threshold = num(pick(op, 'threshold', 'conf_threshold', 't'));
    if (coverage !== null && risk !== null) operating = { coverage: coverage, risk: risk, threshold: threshold };
  }
  if (!operating) {
    for (let i = 0; i < out.length; i++) {
      const thr = out[i].threshold;
      if (thr !== null && Math.abs(thr - 0.5) < 1e-6) { operating = out[i]; break; }
    }
  }
  return { points: out, operating: operating };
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
    notes: toStrings(pick(value, 'notes', 'note', 'comment', 'comments', 'disclaimer', 'conclusion', 'summary')),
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

function niceMax(v: number): number {
  if (!(v > 0)) return 0.1;
  const exp = Math.pow(10, Math.floor(Math.log10(v)));
  const f = v / exp;
  const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return nice * exp;
}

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
    '共 ' + bins.length + ' 个分箱，其中 ' + usableBins.length + ' 个有样本；虚线为理想校准。'));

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
  const maxRisk = Math.max.apply(null, pts.map((p) => p.risk));
  const yMax = niceMax(maxRisk);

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
    pts[pts.length - 1].coverage.toFixed(2) + '，风险最高 ' + maxRisk.toFixed(4) + '。'));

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
