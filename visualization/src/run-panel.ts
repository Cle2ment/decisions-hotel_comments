/**
 * PK 运行面板：文件选择/拖放、CSV 检查、正式运行二次确认、任务提交与轮询、产物统计与下载。
 * 页面只使用 worker 实测的 latency/meta 作为模型耗时，浏览器经过时间只作状态展示。
 */

import { $, $$, h, s, clear, isObj, pick, firstObj, firstArray, num, str, toBool, normalizeLabel, fmtInt, fmt4, fmtMs, fmtSec, fmtBytes, fmtDuration, parseCSV, sha256Hex, appendKv, kvFromObject, openDialog, closeDialog } from './utils';
import type { RunFile, CsvInfo, CsvIssue, CsvStats, CsvPreviewRow, RunPhase, RunTiming, RunSummary, RunHistoryItem, WorkerResponse, MetaContent } from './types';
import { API, MAX_FILE_BYTES, POST_TIMEOUT_MS, POLL_FIRST_MS, POLL_MAX_MS, POLL_LIMIT_MS, POLL_MAX_ERRORS, RUN_KEY, STATUS_MAP, STATUS_TEXT } from './constants';
import { state, setBusy, renderState } from './state';
import { request, asError } from './api';
import { refreshExportButtons } from './export';

/* ---------- 输入 CSV 检查 ---------- */

function inspectCsv(text: string): CsvInfo {
  const rows = parseCSV(text).filter((r) => r.some((c) => c.trim() !== ''));
  if (!rows.length) {
    return { header: [], n: 0, issues: [{ level: 'fatal', text: '文件为空，未找到任何内容。' }], fatal: true };
  }
  const header = rows[0].map((c) => c.trim());
  const lower = header.map((c) => c.toLowerCase());
  const idIdx = lower.indexOf('id');
  const reviewIdx = lower.indexOf('review');
  const dataRows = rows.slice(1);
  const issues: CsvIssue[] = [];

  if (idIdx < 0 || reviewIdx < 0) {
    issues.push({ level: 'fatal', text: '表头必须包含 id 与 review 两列；当前表头：' + (header.join(' , ') || '（空）') });
  }
  if (!dataRows.length) issues.push({ level: 'fatal', text: '没有数据行。' });

  if (idIdx >= 0 && reviewIdx >= 0) {
    const seen = new Set<string>();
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

/* ---------- 文件卡片 ---------- */

function renderFileCard(): void {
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
    const LEVEL_TEXT: Record<CsvIssue['level'], string> = { fatal: '错误', warn: '注意', ok: '通过' };
    const LEVEL_CHIP: Record<CsvIssue['level'], string> = { fatal: 'chip--err', warn: 'chip--warn', ok: 'chip--ok' };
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

/* ---------- 控件锁定 ---------- */

export function updateRunControls(): void {
  const r = state.run;
  const f = r.file;
  const startBtn = $<HTMLButtonElement>('#run-start');
  const formal = r.mode === 'formal';

  startBtn.textContent = r.phase === 'submitting'
    ? '提交中…'
    : (r.active ? '运行中…' : (formal ? '申请正式运行' : '开始演练运行'));
  const canStart = !r.active && !!f && !!f.text && !(f.info && f.info.fatal);
  startBtn.disabled = !canStart;

  $<HTMLInputElement>('#file-input').disabled = r.active;
  $<HTMLButtonElement>('#pick-file').disabled = r.active;
  $$<HTMLInputElement>('input[name="mode"]').forEach((radio) => { radio.disabled = r.active; });
  $('#dropzone').classList.toggle('is-disabled', r.active);
  $('#run-lock-note').hidden = !r.active;
  $<HTMLButtonElement>('#reload-all').disabled = r.active;
  const historyBtn = $('#run-history-refresh');
  if (historyBtn) (historyBtn as HTMLButtonElement).disabled = r.active;
  $('#analysis-busy').hidden = !r.active;
  document.body.setAttribute('data-busy', r.active ? 'true' : 'false');

  const hint = $('#run-hint');
  if (r.active) hint.textContent = '任务进行中，完成后可再次发起新的运行。';
  else if (!f) hint.textContent = '先选择输入文件，再启动运行。';
  else if (f.info && f.info.fatal) hint.textContent = '输入文件未通过格式检查，无法提交。';
  else hint.textContent = formal ? '正式运行会在提交前再次确认。' : '演练运行不会影响正式产物。';
}

/* ---------- 运行状态 ---------- */

export function renderRunStatus(): void {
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

function elapsedText(): string {
  if (!state.run.startedAt) return '';
  return '浏览器已等待 ' + fmtDuration(Date.now() - state.run.startedAt) + '（仅状态展示，不是模型耗时）';
}

function startElapsed(): void {
  stopElapsed();
  state.run.elapsedTimer = window.setInterval(() => {
    const el = $('#run-elapsed');
    if (el) el.textContent = elapsedText();
  }, 1000);
}

function stopElapsed(): void {
  if (state.run.elapsedTimer !== null) {
    window.clearInterval(state.run.elapsedTimer);
    state.run.elapsedTimer = null;
  }
}

function downloadUrl(runId: string, kind: string): string {
  return API.runs + '/' + encodeURIComponent(runId) + '/download?kind=' + encodeURIComponent(kind);
}

/* ---------- 状态与计时解析 ---------- */

interface StatusInfo {
  raw: string | null;
  state: string;
  terminal: boolean;
}

export function normalizeStatus(detail: WorkerResponse): StatusInfo {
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

/**
 * 候选来源链（先找到的非空值胜出）：
 * 1. summary.worker.timing        —— 墙钟 / 校验 / 推理计时（真实 worker 结构）；
 * 2. summary.worker.summary.meta_content —— model_reused、模型加载与单条耗时；
 * 3. summary.worker.service_startup —— 服务启动计时；
 * 4. summary.worker.summary / summary.worker —— 运行摘要与行数；
 * 5. detail 顶层 timing/meta 等旧字段对象（逐个纳入，向后兼容）；
 * 6. detail 本身（旧扁平字段）。
 */
function workerCandidates(detail: WorkerResponse): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [];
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
  for (const key of ['timing', 'timings', 'metrics', 'meta', 'metadata', 'result']) {
    const obj = isObj(detail[key]) ? detail[key] : null;
    if (obj) out.push(obj);
  }
  out.push(detail);
  return out;
}

function pickChain(candidates: Record<string, unknown>[], keys: string[]): unknown {
  for (const c of candidates) {
    const value = pick(c, ...keys);
    if (value !== undefined && value !== null) return value;
  }
  return undefined;
}

/** 逐候选尝试数字转换（与原实现一致：前一个来源转换失败时继续向后找）。 */
function numChain(candidates: Record<string, unknown>[], keys: string[]): number | null {
  for (const c of candidates) {
    const value = num(pick(c, ...keys));
    if (value !== null) return value;
  }
  return null;
}

function strChain(candidates: Record<string, unknown>[], keys: string[]): string | null {
  for (const c of candidates) {
    const value = str(pick(c, ...keys));
    if (value !== null) return value;
  }
  return null;
}

export function extractTiming(detail: WorkerResponse): RunTiming {
  const candidates = workerCandidates(detail);
  const reusedRaw = pickChain(candidates, ['model_reused', 'reused', 'model_cached']);
  return {
    wallSec: numChain(candidates, ['total_wall_sec', 'wall_sec', 'elapsed_sec', 'run_sec', 'total_sec', 'duration_sec']),
    validationSec: numChain(candidates, ['format_validation_sec', 'format_validation_seconds', 'validation_sec']),
    inferenceSec: numChain(candidates, ['inference_sec', 'inference_seconds']),
    avgMs: numChain(candidates, ['avg_inference_ms', 'mean_inference_ms', 'avg_ms', 'mean_ms']),
    medianMs: numChain(candidates, ['median_inference_ms', 'median_ms', 'p50_ms']),
    p95Ms: numChain(candidates, ['p95_inference_ms', 'p95_ms', 'p95']),
    modelLoadSec: numChain(candidates, ['model_load_sec', 'load_sec', 'load_seconds']),
    serviceStartSec: numChain(candidates, ['service_start_sec', 'service_startup_sec', 'startup_total_sec', 'startup_sec', 'service_start_seconds']),
    modelReused: toBool(reusedRaw),
    batchSize: numChain(candidates, ['batch_size', 'batch']),
    device: strChain(candidates, ['device']),
    precision: strChain(candidates, ['precision', 'dtype']),
  };
}

export function extractSummary(detail: WorkerResponse): RunSummary {
  const candidates = workerCandidates(detail);

  const artifactsChain: Record<string, unknown>[] = [];
  const summaryObj = isObj(detail.summary) ? detail.summary : null;
  const worker = summaryObj && isObj(summaryObj.worker) ? summaryObj.worker : null;
  if (worker && isObj(worker.paths)) artifactsChain.push(worker.paths);
  const legacyArtifacts = firstObj(detail, ['artifacts', 'files', 'paths', 'outputs']);
  if (legacyArtifacts) artifactsChain.push(legacyArtifacts);

  return {
    n: numChain(candidates, ['num_samples', 'n_samples', 'rows', 'count', 'n']),
    pos: numChain(candidates, ['positive', 'n_positive', 'pred_positive', 'positive_count']),
    neg: numChain(candidates, ['negative', 'n_negative', 'pred_negative', 'negative_count']),
    fallback: numChain(candidates, ['empty_review_fallback_count', 'empty_fallback_count']),
    topic: numChain(candidates, ['topic']),
    csvPath: strChain(artifactsChain, ['csv', 'output', 'predictions', 'output_csv']) ||
      strChain(candidates, ['output_csv', 'csv', 'predictions_csv', 'output']),
    metaPath: strChain(artifactsChain, ['meta', 'meta_json']) ||
      strChain(candidates, ['meta_json', 'meta_path']),
    inputPath: strChain(artifactsChain, ['input', 'input_csv']) ||
      strChain(candidates, ['input_csv', 'input_path']),
    runDir: strChain(artifactsChain, ['run_dir', 'dir', 'directory']) ||
      strChain(candidates, ['run_dir', 'dir', 'directory']),
  };
}

/* ---------- 产物 CSV 统计 ---------- */

function statsFromCsv(rows: string[][]): CsvStats | null {
  if (rows.length < 2) return null;
  const header = rows[0].map((c) => c.trim().toLowerCase());
  const iId = header.indexOf('id');
  const iPred = header.indexOf('pred_label');
  const iConf = header.indexOf('confidence');
  const iLat = header.indexOf('latency_ms');
  const data = rows.slice(1);

  const preds = data.map((r) => normalizeLabel(iPred >= 0 ? r[iPred] : null));
  const confs = data.map((r) => num(iConf >= 0 ? r[iConf] : null)).filter((v): v is number => v !== null);
  const lats = data.map((r) => num(iLat >= 0 ? r[iLat] : null)).filter((v): v is number => v !== null);

  const sorted = lats.slice().sort((a, b) => a - b);
  const pickIdx = (q: number) => Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
  const sum = (arr: number[]) => arr.reduce((acc, v) => acc + v, 0);

  const preview: CsvPreviewRow[] = data.slice(0, 10).map((r) => ({
    id: iId >= 0 ? r[iId] : '',
    pred: normalizeLabel(iPred >= 0 ? r[iPred] : null),
    conf: num(iConf >= 0 ? r[iConf] : null),
    lat: num(iLat >= 0 ? r[iLat] : null),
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
    preview: preview,
  };
}

/* ---------- 运行结果 ---------- */

function renderRunResult(): void {
  const box = $('#run-result');
  clear(box);
  const r = state.run;
  if (!r.result || r.phase !== 'success' || !r.runId) return;

  const detail = r.result;
  const timing = extractTiming(detail);
  const summary = extractSummary(detail);

  const timingBlock = h('div', { class: 'resultblock' });
  timingBlock.appendChild(h('p', { class: 'resultblock__title', text: '实测计时（worker 报告）' }));
  const tdl = h('dl', { class: 'kv kv--compact' });
  appendKv(tdl, '运行墙钟耗时', timing.wallSec === null ? null : fmtSec(timing.wallSec), 'is-num');
  appendKv(tdl, '格式校验耗时', timing.validationSec === null ? null : fmtSec(timing.validationSec), 'is-num');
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
  for (const pair of [['csv', '预测结果 CSV'], ['meta', 'meta.json'], ['input', '输入副本']] as Array<[string, string]>) {
    links.appendChild(h('a', {
      href: downloadUrl(r.runId, pair[0]),
      download: '',
      text: pair[1],
    }));
  }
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

/* ---------- run_id 持久化 ---------- */

function persistRunId(runId: string): void {
  try { window.sessionStorage.setItem(RUN_KEY, runId); } catch { /* 忽略存储异常 */ }
}

function clearPersistedRun(): void {
  try { window.sessionStorage.removeItem(RUN_KEY); } catch { /* 忽略存储异常 */ }
}

export function restoreRunId(): string | null {
  try { return window.sessionStorage.getItem(RUN_KEY); } catch { return null; }
}

/** 页面刷新后恢复未完成任务的状态查询。 */
export function resumeRun(runId: string): void {
  const r = state.run;
  r.active = true;
  r.runId = runId;
  r.phase = 'running';
  r.startedAt = Date.now();
  r.pollStartedAt = Date.now();
  r.message = '检测到未完成的任务，正在恢复状态查询。';
  setBusy(true);
  startElapsed();
  renderRunStatus();
  schedulePoll(POLL_FIRST_MS);
}

/* ---------- 正式运行二次确认 ---------- */

function confirmFormal(file: RunFile): Promise<boolean> {
  return new Promise((resolve) => {
    const dlg = $('#confirm-dialog') as HTMLDialogElement;
    const body = $('#confirm-body');
    const check = $<HTMLInputElement>('#confirm-check');
    const okBtn = $<HTMLButtonElement>('#confirm-ok');
    const cancelBtn = $<HTMLButtonElement>('#confirm-cancel');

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
    const finish = (value: boolean) => {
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

/* ---------- 提交与轮询 ---------- */

export async function startRun(): Promise<void> {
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
    const e = asError(err);
    r.active = false;
    r.phase = 'failed';
    r.message = e.status === 409 || e.status === 423
      ? '推理服务已有任务在运行，请等待其完成后再试。'
      : '提交失败：' + e.message;
    r.errorLog = e.payload ? JSON.stringify(e.payload, null, 2) : '';
    setBusy(false);
    renderRunStatus();
  }
}

function schedulePoll(delay: number): void {
  if (state.run.pollTimer !== null) window.clearTimeout(state.run.pollTimer);
  state.run.pollTimer = window.setTimeout(pollOnce, delay);
}

async function pollOnce(): Promise<void> {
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

  let data: unknown;
  try {
    data = await request(API.runs + '/' + encodeURIComponent(r.runId), { timeout: 15000 });
    r.pollErrors = 0;
  } catch (err) {
    const e = asError(err);
    r.pollErrors += 1;
    if (e.status === 404) {
      finishRun('failed', '运行记录不存在（服务可能已重启）。', '');
      clearPersistedRun();
      return;
    }
    r.message = '查询状态失败：' + e.message + '（继续重试 ' + (POLL_MAX_ERRORS - r.pollErrors) + ' 次）';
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
  r.phase = st.state === 'unknown' ? 'running' : (st.state as RunPhase);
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
      finishRun(st.state as RunPhase, st.state === 'cancelled' ? '运行已取消。' : '运行失败。', log || JSON.stringify(detail, null, 2));
    }
    clearPersistedRun();
    return;
  }

  schedulePoll(POLL_MAX_MS);
}

function finishRun(phase: RunPhase, message: string, errorLog: string): void {
  const r = state.run;
  if (r.pollTimer !== null) window.clearTimeout(r.pollTimer);
  r.pollTimer = null;
  stopElapsed();
  r.active = false;
  r.phase = phase;
  r.message = message;
  r.errorLog = errorLog || '';
  setBusy(false);
  renderRunStatus();
  renderRunResult();
  /* 运行结束后刷新历史与耗时对比（只在空闲时请求一次）。 */
  void loadRunHistory();
}

async function loadRunArtifacts(runId: string): Promise<void> {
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
    r.csvError = asError(err).message;
  }
  try {
    const res = await fetch(downloadUrl(runId, 'meta'), { cache: 'no-store' });
    if (res.ok) {
      const text = await res.text();
      r.metaJson = JSON.parse(text) as MetaContent;
    }
  } catch {
    r.metaJson = null;
  }
  if (r.phase === 'success' && r.runId === runId) renderRunResult();
}

/* ---------- 运行历史（GET /api/runs） ---------- */

let historyItems: RunHistoryItem[] = [];
let historyError: string | null = null;
let historyLoaded = false;

function mapStatusKey(raw: string | null): string {
  const key = raw ? raw.trim().toLowerCase() : '';
  return Object.prototype.hasOwnProperty.call(STATUS_MAP, key) ? STATUS_MAP[key] : 'unknown';
}

/** 候选来源链：列表接口的 timing / summary 与 run_state 里的 summary.worker.* 都可能承载计时。 */
function historyCandidates(item: Record<string, unknown>): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [];
  const push = (v: unknown) => { if (isObj(v)) out.push(v); };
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
      if (ws) { push(ws.meta_content); push(ws); }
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

function parseTimeMs(value: string | null): number | null {
  if (!value) return null;
  const ms = Date.parse(value);
  return Number.isFinite(ms) ? ms : null;
}

function normalizeHistoryItem(raw: unknown): RunHistoryItem | null {
  if (!isObj(raw)) return null;
  const candidates = historyCandidates(raw);
  const statusRaw = str(pick(raw, 'status', 'state', 'phase', 'run_status'));
  const createdAt = str(pick(raw, 'created_at', 'created', 'submitted_at', 'started_at'));
  const summaryObj = isObj(raw.summary) ? raw.summary : null;
  const finishedAt = str(pick(raw, 'finished_at', 'completed_at', 'ended_at', 'end_at')) ||
    (summaryObj ? str(pick(summaryObj, 'finished_at', 'completed_at', 'ended_at')) : null);

  const inferenceSec = numChain(candidates, ['inference_sec', 'inference_seconds']);
  const rows = numChain(candidates, ['num_samples', 'n_samples', 'rows', 'n_rows', 'count', 'n']);
  let avgMs = numChain(candidates, ['avg_inference_ms', 'mean_inference_ms', 'avg_ms', 'mean_ms']);
  let avgMsDerived = false;
  if (avgMs === null && inferenceSec !== null && rows) {
    /* 仅在缺少 avg_inference_ms 时用 推理耗时 / 行数 折算，界面以「≈」标注。 */
    avgMs = (inferenceSec * 1000) / rows;
    avgMsDerived = true;
  }

  return {
    runId: str(pick(raw, 'run_id', 'id', 'runId', 'run')),
    mode: str(pick(raw, 'mode', 'run_mode')),
    filename: str(pick(raw, 'filename', 'file_name', 'input_filename', 'input_name')) ||
      strChain(candidates, ['input_filename', 'filename']),
    status: mapStatusKey(statusRaw),
    statusRaw: statusRaw,
    createdAt: createdAt,
    finishedAt: finishedAt,
    timeMs: parseTimeMs(finishedAt || createdAt),
    wallSec: numChain(candidates, ['total_wall_sec', 'wall_sec', 'elapsed_sec', 'run_sec', 'total_sec', 'duration_sec']),
    validationSec: numChain(candidates, ['format_validation_sec', 'format_validation_seconds', 'validation_sec']),
    inferenceSec: inferenceSec,
    avgMs: avgMs,
    avgMsDerived: avgMsDerived,
    medianMs: numChain(candidates, ['median_inference_ms', 'median_ms', 'p50_ms']),
    p95Ms: numChain(candidates, ['p95_inference_ms', 'p95_ms', 'p95']),
    modelLoadSec: numChain(candidates, ['model_load_sec', 'load_sec', 'load_seconds']),
    modelReused: toBool(pickChain(candidates, ['model_reused', 'reused', 'model_cached'])),
    rows: rows,
  };
}

function parseRunHistory(raw: unknown): RunHistoryItem[] {
  const list = Array.isArray(raw) ? raw : (firstArray(isObj(raw) ? raw : {}, ['items', 'runs', 'data', 'records', 'results']) || []);
  return list.map(normalizeHistoryItem).filter((x): x is RunHistoryItem => x !== null);
}

function recentSuccessful(items: RunHistoryItem[], limit: number): RunHistoryItem[] {
  const ok = items.filter((it) => it.status === 'success');
  /* 有时间戳时按时间倒序；全部缺失时保持接口返回顺序。 */
  const sorted = ok.slice().sort((a, b) => {
    if (a.timeMs === null && b.timeMs === null) return 0;
    if (a.timeMs === null) return 1;
    if (b.timeMs === null) return -1;
    return b.timeMs - a.timeMs;
  });
  return sorted.slice(0, limit);
}

function fmtTimeText(iso: string | null): string {
  if (!iso) return '—';
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return iso;
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, '0');
  return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' +
    p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds());
}

/** 文件名过长时保留首尾，中间省略，避免图例行过宽。 */
function middleTruncate(text: string, max: number): string {
  if (text.length <= max) return text;
  const head = Math.ceil((max - 1) / 2);
  const tail = max - 1 - head;
  return text.slice(0, head) + '…' + text.slice(text.length - tail);
}

function reuseText(it: RunHistoryItem): string {
  if (it.modelReused === null) return '';
  return it.modelReused ? ' · 复用' : ' · 重载';
}

/** 图例行：柱下编号 → 文件名、完成时间与模型复用情况。 */
function legendText(it: RunHistoryItem, index: number): string {
  const name = middleTruncate(it.filename || it.runId || '运行', 28);
  const time = shortTime(it);
  return '#' + (index + 1) + ' · ' + name + (time ? ' · ' + time : '') + reuseText(it);
}

function shortTime(it: RunHistoryItem): string {
  if (it.timeMs === null) return it.statusRaw || '';
  const d = new Date(it.timeMs);
  const p = (n: number) => String(n).padStart(2, '0');
  return p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
}

function niceMaxHistory(v: number): number {
  if (!(v > 0)) return 1;
  const exp = Math.pow(10, Math.floor(Math.log10(v)));
  const f = v / exp;
  const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return nice * exp;
}

function renderHistoryChart(box: HTMLElement, capEl: HTMLElement, runs: RunHistoryItem[]): void {
  clear(box);
  if (!runs.length) {
    capEl.textContent = '';
    capEl.hidden = true;
    renderState(box, {
      kind: 'empty', compact: true, title: '暂无可比较的成功运行',
      message: '运行历史中没有状态为成功的记录，完成一次运行后自动比较最近 3 次的耗时。',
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
  const panels: Array<{
    title: string; x0: number; x1: number; unit: string;
    value: (it: RunHistoryItem) => number | null;
    fmt: (v: number) => string;
  }> = [
    {
      title: '总墙钟耗时 (s)', x0: 52, x1: 212, unit: 's',
      value: (it) => it.wallSec,
      fmt: (v) => v.toFixed(2),
    },
    {
      title: '单条耗时 (ms)', x0: 268, x1: 428, unit: 'ms',
      value: (it) => it.avgMs,
      fmt: (v) => v.toFixed(2),
    },
  ];

  const svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-labelledby': 'rh-title rh-desc' });
  svg.appendChild(s('title', { id: 'rh-title' }, '最近成功运行的耗时对比'));
  svg.appendChild(s('desc', { id: 'rh-desc' },
    runs.map((it, i) => legendText(it, i) + '：总墙钟 ' + (it.wallSec === null ? '—' : it.wallSec.toFixed(2) + ' s') +
      '，单条 ' + (it.avgMs === null ? '—' : it.avgMs.toFixed(2) + ' ms')).join('；') + '。'));

  panels.forEach((panel) => {
    const values = runs.map(panel.value);
    const maxVal = Math.max.apply(null, values.map((v) => (v === null ? 0 : v)));
    const yMax = niceMaxHistory(maxVal);
    const sy = (v: number) => yBot - (v / yMax) * (yBot - yTop);
    const band = (panel.x1 - panel.x0) / runs.length;
    const barW = Math.min(40, band - 16);

    svg.appendChild(s('text', { class: 'svg-label', x: panel.x0, y: 20 }, panel.title));
    for (let i = 0; i <= 2; i++) {
      const v = (yMax / 2) * i;
      svg.appendChild(s('line', { class: 'svg-grid', x1: panel.x0, x2: panel.x1, y1: sy(v), y2: sy(v) }));
      svg.appendChild(s('text', { class: 'svg-axis', x: panel.x0 - 6, y: sy(v) + 4, 'text-anchor': 'end' },
        Number.isInteger(v) ? String(v) : v.toFixed(yMax < 1 ? 2 : 1)));
    }

    runs.forEach((it, i) => {
      const cx = panel.x0 + band * i + band / 2;
      const value = values[i];
      const group = s('g');
      group.appendChild(s('title', null,
        '#' + (i + 1) + ' ' + (it.filename || it.runId || '运行') + '：' + panel.title + ' ' +
        (value === null ? '后端未提供' : panel.fmt(value) + ' ' + panel.unit) +
        (it.modelReused === null ? '' : (it.modelReused ? '（模型复用）' : '（重新加载）'))));
      if (value !== null) {
        const y = sy(value);
        group.appendChild(s('rect', {
          class: 'svg-bar', x: cx - barW / 2, y: y, width: barW, height: Math.max(0, yBot - y), rx: 2,
        }));
        group.appendChild(s('text', { class: 'svg-num', x: cx, y: y - 6, 'text-anchor': 'middle' },
          (panel.unit === 'ms' && it.avgMsDerived ? '≈' : '') + panel.fmt(value)));
      } else {
        group.appendChild(s('text', { class: 'svg-axis', x: cx, y: yBot - 6, 'text-anchor': 'middle' }, '—'));
      }
      /* 柱下只放编号，完整信息移到图例行，避免长文件名互相重叠 */
      group.appendChild(s('text', { class: 'svg-num', x: cx, y: axisLabelY, 'text-anchor': 'middle' }, '#' + (i + 1)));
      svg.appendChild(group);
    });

    svg.appendChild(s('line', { class: 'svg-axis-line', x1: panel.x0, x2: panel.x1, y1: yBot, y2: yBot }));
  });

  /* 图例：编号 → 文件名、完成时间、模型复用情况；随 SVG 一起导出 PNG */
  svg.appendChild(s('line', { class: 'svg-grid', x1: 8, x2: W - 8, y1: legendTop - 13, y2: legendTop - 13 }));
  runs.forEach((it, i) => {
    svg.appendChild(s('text', { class: 'svg-axis', x: 8, y: legendTop + i * legendStep }, legendText(it, i)));
  });

  box.appendChild(svg);

  const derived = runs.some((it) => it.avgMsDerived);
  capEl.textContent = '最近 ' + runs.length + ' 次成功运行（按完成时间倒序）。左：总墙钟耗时；右：单条耗时。' +
    (derived ? '带「≈」的数值由 推理耗时 / 行数 折算，后端未直接提供 avg_inference_ms。' : '') +
    '柱下编号对应图内清单（文件名、完成时间与模型复用情况），悬停柱子可看完整数值。';
}

function statusPill(status: string, raw: string | null): HTMLElement {
  const cls = status === 'success' ? 'pill--ok'
    : (status === 'failed' || status === 'cancelled') ? 'pill--err'
      : (status === 'running' || status === 'queued') ? 'pill--run' : 'pill--idle';
  const text = STATUS_TEXT[status] || STATUS_TEXT.unknown;
  return h('span', { class: 'pill ' + cls, title: raw ? '后端状态：' + raw : '', text: text });
}

function historyTable(items: RunHistoryItem[]): HTMLElement {
  const wrap = h('div', { class: 'tablewrap runhistory__tablewrap' });
  const table = h('table', { class: 'minitable runtable' });
  table.appendChild(h('thead', null, h('tr', null,
    h('th', { scope: 'col', text: '文件名' }),
    h('th', { scope: 'col', text: '方式' }),
    h('th', { scope: 'col', text: '状态' }),
    h('th', { scope: 'col', text: '完成时间' }),
    h('th', { scope: 'col', text: '总墙钟' }),
    h('th', { scope: 'col', text: '推理耗时' }),
    h('th', { scope: 'col', text: '单条耗时' }),
    h('th', { scope: 'col', text: '模型复用' }))));
  const tb = h('tbody');
  items.forEach((it) => {
    const modeText = it.mode === 'sample' ? '样例演练' : it.mode === 'formal' ? '正式运行' : (it.mode || '—');
    const timeText = it.finishedAt ? fmtTimeText(it.finishedAt) : (it.createdAt ? fmtTimeText(it.createdAt) + '（创建）' : '—');
    tb.appendChild(h('tr', null,
      h('th', { scope: 'row', class: 'is-mono', title: it.runId || '', text: it.filename || it.runId || '—' }),
      h('td', { class: 'is-text', text: modeText }),
      h('td', { class: 'is-text' }, statusPill(it.status, it.statusRaw)),
      h('td', { class: 'is-text', text: timeText }),
      h('td', { text: it.wallSec === null ? '—' : fmtSec(it.wallSec) }),
      h('td', { text: it.inferenceSec === null ? '—' : fmtSec(it.inferenceSec) }),
      h('td', { text: it.avgMs === null ? '—' : (it.avgMsDerived ? '≈ ' : '') + fmtMs(it.avgMs) + ' ms' }),
      h('td', { class: 'is-text' }, it.modelReused === null
        ? h('span', { class: 'muted', text: '—' })
        : h('span', { class: 'chip ' + (it.modelReused ? 'chip--ok' : 'chip--muted'), text: it.modelReused ? '复用' : '重新加载' }))));
  });
  table.appendChild(tb);
  wrap.appendChild(table);
  return wrap;
}

export function renderRunHistory(): void {
  const stateBox = $('#run-history-state');
  const body = $('#run-history-body');
  const tableBox = $('#run-history-table');
  const chartBox = $('#chart-runhistory');
  const capEl = $('#cap-runhistory');
  if (!stateBox || !body || !tableBox || !chartBox || !capEl) return;

  clear(stateBox);
  clear(tableBox);

  if (!historyLoaded) {
    body.hidden = true;
    renderState(stateBox, { kind: 'loading', compact: true });
    refreshExportButtons();
    return;
  }

  if (historyError) {
    body.hidden = true;
    capEl.textContent = '';
    capEl.hidden = true;
    clear(chartBox);
    renderState(stateBox, {
      kind: 'error', compact: true, title: '运行历史不可用', message: historyError, retry: loadRunHistory,
    });
    refreshExportButtons();
    return;
  }

  if (!historyItems.length) {
    body.hidden = true;
    capEl.textContent = '';
    capEl.hidden = true;
    clear(chartBox);
    renderState(stateBox, {
      kind: 'empty', compact: true, title: '暂无运行记录',
      message: '完成一次运行后，这里会列出历史记录，并比较最近 3 次成功运行的总耗时与单条耗时。',
    });
    refreshExportButtons();
    return;
  }

  body.hidden = false;
  tableBox.appendChild(historyTable(historyItems));
  renderHistoryChart(chartBox, capEl, recentSuccessful(historyItems, 3));
  refreshExportButtons();
}

/** 读取 GET /api/runs；接口缺失或字段缺失都按空状态处理，不影响运行面板。 */
export async function loadRunHistory(): Promise<void> {
  historyLoaded = false;
  renderRunHistory();
  try {
    const data = await request(API.runs, { timeout: 15000 });
    historyItems = parseRunHistory(data);
    historyError = null;
  } catch (err) {
    const e = asError(err);
    historyItems = [];
    historyError = (e.status === 404 || e.status === 405)
      ? '本机服务尚未提供运行历史列表（GET /api/runs 返回 HTTP ' + e.status + '）。'
      : '读取运行历史失败：' + e.message;
  }
  historyLoaded = true;
  renderRunHistory();
}

/* ---------- 文件选择 ---------- */

export async function handleFile(file: File): Promise<void> {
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

  let buffer: ArrayBuffer;
  try {
    buffer = await file.arrayBuffer();
  } catch (err) {
    r.file = {
      name: file.name, size: file.size, text: '', sha256: null,
      info: { header: [], n: 0, fatal: true, issues: [{ level: 'fatal', text: '无法读取文件：' + asError(err).message }] },
    };
    renderFileCard();
    updateRunControls();
    return;
  }

  let text = '';
  try {
    text = new TextDecoder('utf-8').decode(buffer);
  } catch {
    text = String.fromCharCode.apply(null, Array.from(new Uint8Array(buffer.slice(0, 1024))));
  }

  const sha256 = await sha256Hex(buffer);
  r.file = { name: file.name, size: file.size, text: text, sha256: sha256, info: inspectCsv(text) };
  renderFileCard();
  updateRunControls();
}

/* ---------- 事件绑定 ---------- */

export function bindRunEvents(): void {
  const dropzone = $('#dropzone');
  const fileInput = $('#file-input') as HTMLInputElement;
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

  $$('input[name="mode"]').forEach((radio) => {
    const input = radio as HTMLInputElement;
    input.addEventListener('change', () => {
      if (input.checked) {
        state.run.mode = input.value === 'formal' ? 'formal' : 'sample';
        updateRunControls();
      }
    });
  });

  window.addEventListener('dragover', (e) => {
    if (e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types || [], 'Files') >= 0) e.preventDefault();
  });
  window.addEventListener('drop', (e) => {
    if (e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types || [], 'Files') >= 0) e.preventDefault();
  });

  $('#run-start').addEventListener('click', () => void startRun());

  const historyBtn = $('#run-history-refresh');
  if (historyBtn) historyBtn.addEventListener('click', () => { if (!state.run.active) void loadRunHistory(); });
}
