/**
 * 预测明细（/api/predictions）：拉取、归一化、筛选搜索排序、分页与详情抽屉。
 * 筛选、搜索与排序全部在浏览器内完成。
 */

import { $, h, clear, isObj, pick, firstArray, num, str, toBool, normalizeLabel, fieldLabel, fmtInt, fmt4, fmtMs, looksMono, appendKv, openDialog } from './utils';
import type { Prediction, LabelInfo, ChartLink, Filters } from './types';
import { state, setEndpointStatus, renderState, busyGuard } from './state';
import { request, asError } from './api';
import { API, PAGE_HINT, MAX_PAGES, SLICE_NAMES } from './constants';

/* ---------- 归一化 ---------- */

const ROW_ALIASES: Record<string, string[]> = {
  id: ['id', 'sample_id', 'row_id', 'index'],
  review: ['review', 'text', 'comment', 'content'],
  label: ['label', 'true_label', 'y_true', 'gold', 'gold_label', 'target'],
  prediction: ['prediction', 'pred_label', 'pred', 'y_pred', 'predicted_label'],
  probPos: ['prob_positive', 'p_positive', 'prob_pos', 'positive_prob', 'probability'],
  probNeg: ['prob_negative', 'p_negative', 'prob_neg', 'negative_prob'],
  confidence: ['confidence', 'conf', 'score'],
  correct: ['correct', 'is_correct', 'matched'],
  latency: ['latency_ms', 'latency', 'inference_ms', 'ms'],
  reviewLength: ['review_length', 'length', 'char_length', 'n_chars'],
  slice: ['slice', 'language_slice'],
  negation: ['negation', 'has_negation'],
  contrast: ['contrast', 'has_contrast'],
  errorType: ['error_type', 'error_kind'],
  reasonTag: ['reason_tag', 'reason'],
  reviewStatus: ['review_status', 'status'],
  errorMessage: ['error_message', 'error_msg', 'message', 'note'],
};

export function normalizeRow(raw: unknown, index: number): Prediction {
  const r = isObj(raw) ? raw : {};
  const id = str(pick(r, ...ROW_ALIASES.id));
  const review = str(pick(r, ...ROW_ALIASES.review)) || '';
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
  if (latency === null && isObj(r.latency)) latency = num(pick(r.latency, 'mean_ms', 'median_ms'));

  /* 长度优先用后端 review_length；缺失时按评论文本长度计算（口径写入图表说明）。 */
  let reviewLength = num(pick(r, ...ROW_ALIASES.reviewLength));
  if (reviewLength === null && review) reviewLength = review.length;

  const consumed = new Set<string>();
  for (const key of Object.keys(ROW_ALIASES)) {
    for (const alias of ROW_ALIASES[key]) consumed.add(alias);
  }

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
    reviewLength: reviewLength,
    slice: str(pick(r, ...ROW_ALIASES.slice)),
    negation: toBool(pick(r, ...ROW_ALIASES.negation)),
    contrast: toBool(pick(r, ...ROW_ALIASES.contrast)),
    errorType: str(pick(r, ...ROW_ALIASES.errorType)),
    reasonTag: str(pick(r, ...ROW_ALIASES.reasonTag)),
    reviewStatus: str(pick(r, ...ROW_ALIASES.reviewStatus)),
    errorMessage: str(pick(r, ...ROW_ALIASES.errorMessage)),
    raw: r,
    consumed: consumed,
  };
}

interface PredictionPage {
  rows: unknown[];
  total: number | null;
  hasMore: boolean;
  nextOffset: number;
}

function extractPredictionPage(data: unknown, offset: number): PredictionPage {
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

/* ---------- 拉取 ---------- */

async function fetchAllPredictions(): Promise<{ rows: unknown[]; total: number | null }> {
  const collected: unknown[] = [];
  let total: number | null = null;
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

export async function loadPredictions(): Promise<void> {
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
    const e = asError(err);
    state.predictions.rows = [];
    state.predictions.total = null;
    state.predictions.error = e;
    state.predictions.loaded = true;
    setEndpointStatus('predictions', 'error', e.message);
  }
  populateSliceFilter();
  state.predictions.page = 1;
  renderPredictions();
}

/* ---------- 筛选 / 搜索 / 排序 ---------- */

function populateSliceFilter(): void {
  const field = $('#field-slice');
  const select = $<HTMLSelectElement>('#f-slice');
  const values = new Set<string>();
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

function compareNum(a: number | null, b: number | null, desc: boolean): number {
  if (a === null && b === null) return 0;
  if (a === null) return 1;
  if (b === null) return -1;
  return desc ? b - a : a - b;
}

function applyFilters(): Prediction[] {
  const f = state.predictions.filters;
  const q = f.q.trim().toLowerCase();
  const linkTest = activeLink && activeLink.test ? activeLink.test : null;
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
  if (linkTest) rows = rows.filter((r) => linkTest(r));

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

interface Snippet {
  head: string;
  mark: string;
  tail: string;
}

function buildSnippet(text: string, query: string): Snippet {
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

/* ---------- 图表 → 预测表联动 ---------- */

let activeLink: ChartLink | null = null;
let linkListener: (() => void) | null = null;

/** main.ts 注册联动变化回调，用于刷新图表上的选中高亮。 */
export function setLinkListener(fn: (() => void) | null): void {
  linkListener = fn;
}

/** 当前联动筛选的唯一键（图表据此高亮）。 */
export function getActiveLinkKey(): string | null {
  return activeLink ? activeLink.key : null;
}

function notifyLink(): void {
  if (linkListener) linkListener();
}

function setControlValue(sel: string, value: string): void {
  const el = $<HTMLSelectElement | HTMLInputElement>(sel);
  if (!el) return;
  if (el instanceof HTMLSelectElement && !Array.prototype.some.call(el.options, (o: HTMLOptionElement) => o.value === value)) return;
  el.value = value;
}

function syncControls(): void {
  const f = state.predictions.filters;
  setControlValue('#f-q', f.q);
  setControlValue('#f-label', f.label);
  setControlValue('#f-pred', f.pred);
  setControlValue('#f-correct', f.correct);
  setControlValue('#f-slice', f.slice);
  setControlValue('#f-sort', f.sort);
}

function renderLinkBar(): void {
  const bar = $('#pred-linkbar');
  if (!bar) return;
  clear(bar);
  if (!activeLink) { bar.hidden = true; return; }
  bar.hidden = false;
  bar.appendChild(h('span', { class: 'linkbar__tag', text: '图表筛选' }));
  bar.appendChild(h('span', { class: 'linkbar__text', text: activeLink.source + ' · ' + activeLink.label }));
  bar.appendChild(h('button', {
    class: 'btn btn--ghost btn--sm',
    type: 'button',
    id: 'pred-link-clear',
    text: '清除图表筛选',
    onClick: () => { clearChartLink(); },
  }));
}

function scrollToTable(): void {
  const section = document.getElementById('predictions');
  if (section) {
    const reduce = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    section.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
  }
  const bar = $('#pred-linkbar');
  if (bar && !bar.hidden) {
    try { bar.focus({ preventScroll: true }); } catch { /* 旧浏览器不支持 preventScroll 时忽略 */ }
  }
}

/**
 * 应用图表联动筛选：先把工具栏恢复为默认，再套用联动条件，
 * 渲染预测表并滚动到表格区域。再次点击同一图表元素视为取消。
 */
export function applyChartLink(link: ChartLink): void {
  if (activeLink && activeLink.key === link.key) { clearChartLink(); return; }
  const f = state.predictions.filters;
  f.q = ''; f.label = 'all'; f.pred = 'all'; f.correct = 'all'; f.slice = 'all'; f.sort = 'conf_desc';
  if (link.filters) {
    const extra: Partial<Filters> = link.filters;
    if (extra.q !== undefined) f.q = extra.q;
    if (extra.label !== undefined) f.label = extra.label;
    if (extra.pred !== undefined) f.pred = extra.pred;
    if (extra.correct !== undefined) f.correct = extra.correct;
    if (extra.slice !== undefined) f.slice = extra.slice;
    if (extra.sort !== undefined) f.sort = extra.sort;
  }
  activeLink = link;
  syncControls();
  state.predictions.page = 1;
  renderPredictions();
  notifyLink();
  scrollToTable();
}

/** 清除图表联动筛选，并把工具栏恢复为默认状态。 */
export function clearChartLink(): void {
  resetFilters();
}

/* ---------- 渲染 ---------- */

function labelChip(label: LabelInfo): HTMLElement {
  if (label.code === 0) return h('span', { class: 'chip chip--neg', text: '负向' });
  if (label.code === 1) return h('span', { class: 'chip chip--pos', text: '正向' });
  if (label.text && label.text !== '—') return h('span', { class: 'chip chip--muted', text: label.text });
  return h('span', { class: 'muted', text: '—' });
}

function resultChip(row: Prediction): HTMLElement {
  if (row.correct === true) return h('span', { class: 'chip chip--ok', text: '正确' });
  if (row.correct === false) return h('span', { class: 'chip chip--err', text: '错误' });
  return h('span', { class: 'muted', text: '—' });
}

export function renderPredictions(): void {
  const stateBox = $('#pred-state');
  const wrap = $('#pred-tablewrap');
  const pager = $('#pred-pager');
  const p = state.predictions;

  if (busyGuard(stateBox)) {
    wrap.hidden = true;
    pager.hidden = true;
    const bar = $('#pred-linkbar');
    if (bar) bar.hidden = true;
    return;
  }

  renderLinkBar();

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
  $<HTMLButtonElement>('#pred-prev').disabled = p.page <= 1;
  $<HTMLButtonElement>('#pred-next').disabled = p.page >= totalPages;
}

export function resetFilters(): void {
  const f = state.predictions.filters;
  f.q = ''; f.label = 'all'; f.pred = 'all'; f.correct = 'all'; f.slice = 'all'; f.sort = 'conf_desc';
  $<HTMLInputElement>('#f-q').value = '';
  $<HTMLSelectElement>('#f-label').value = 'all';
  $<HTMLSelectElement>('#f-pred').value = 'all';
  $<HTMLSelectElement>('#f-correct').value = 'all';
  $<HTMLSelectElement>('#f-slice').value = 'all';
  $<HTMLSelectElement>('#f-sort').value = 'conf_desc';
  state.predictions.page = 1;
  const hadLink = activeLink !== null;
  activeLink = null;
  renderPredictions();
  if (hadLink) notifyLink();
}

/* ---------- 详情抽屉 ---------- */

export function openDetail(rowIndex: number | null): void {
  const view = state.predictions.view;
  let pos = -1;
  for (let i = 0; i < view.length; i++) {
    if (view[i].index === rowIndex) { pos = i; break; }
  }
  if (pos < 0) return;
  state.detail.pos = pos;
  renderDetail(view[pos], pos, view.length);
  openDialog($('#detail-dialog') as HTMLDialogElement);
}

export function stepDetail(delta: number): void {
  const view = state.predictions.view;
  const next = state.detail.pos + delta;
  if (next < 0 || next >= view.length) return;
  state.detail.pos = next;
  renderDetail(view[next], next, view.length);
}

function renderDetail(row: Prediction, pos: number, total: number): void {
  $('#detail-title').textContent = row.id;
  $('#detail-pos').textContent = (pos + 1) + ' / ' + total;
  $<HTMLButtonElement>('#detail-prev').disabled = pos <= 0;
  $<HTMLButtonElement>('#detail-next').disabled = pos >= total - 1;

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
  appendKv(dl, '评论长度', row.reviewLength === null ? null : fmtInt(row.reviewLength) + ' 字符', 'is-num');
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
