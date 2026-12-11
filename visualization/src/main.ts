/**
 * 入口：加载编排、事件绑定与初始化。
 * 构建方式：esbuild 打包为 IIFE（见 package.json scripts.build），正式运行只使用预构建产物。
 */

import { $, $$, num, fmtClock, debounce, closeDialog } from './utils';
import { state, setBusyHooks } from './state';
import { loadOverview, renderOverview } from './overview';
import { loadPredictions, renderPredictions, resetFilters, clearChartLink, setLinkListener, openDetail, stepDetail } from './predictions';
import { loadAnalysis, renderAnalysis, renderOod } from './charts';
import { loadProvenance, renderProvenance } from './provenance';
import { bindRunEvents, updateRunControls, renderRunStatus, restoreRunId, resumeRun, loadRunHistory, renderRunHistory } from './run-panel';
import { bindExportButtons, bindPrintButton } from './export';
import type { FilterKey } from './types';

/* ---------- 加载与渲染编排 ---------- */

function renderAll(): void {
  renderOverview();
  renderPredictions();
  renderAnalysis();
  renderOod();
  renderProvenance();
  renderRunHistory();
}

async function loadPredictionsAndCharts(): Promise<void> {
  await loadPredictions();
  /* 错误分布图由预测明细派生，需要在明细加载完成后单独刷新。 */
  renderAnalysis();
}

async function loadAll(): Promise<void> {
  state.pendingRender = false;
  const tasks = [loadOverview(), loadPredictionsAndCharts(), loadAnalysis(), loadProvenance()];
  await Promise.allSettled(tasks);
  state.loadedAt = new Date();
  const el = $('#loaded-at');
  if (el) el.textContent = '最近加载 ' + fmtClock(state.loadedAt);
  if (state.busy) state.pendingRender = true;
}

/* ---------- 事件绑定 ---------- */

function bindEvents(): void {
  const reload = $('#reload-all');
  reload.addEventListener('click', () => { if (!state.busy) loadAll(); });

  const form = $('#pred-filters');
  form.addEventListener('submit', (e) => e.preventDefault());

  const apply = () => { state.predictions.page = 1; renderPredictions(); };

  $('#f-q').addEventListener('input', debounce((e: Event) => {
    state.predictions.filters.q = (e.target as HTMLInputElement).value || '';
    apply();
  }, 180));

  const selectFilters: Array<[string, FilterKey]> = [
    ['#f-label', 'label'], ['#f-pred', 'pred'], ['#f-correct', 'correct'], ['#f-slice', 'slice'], ['#f-sort', 'sort'],
  ];
  selectFilters.forEach((pair) => {
    $(pair[0]).addEventListener('change', (e) => {
      state.predictions.filters[pair[1]] = (e.target as HTMLSelectElement).value;
      apply();
    });
  });

  $('#f-size').addEventListener('change', (e) => {
    state.predictions.size = num((e.target as HTMLSelectElement).value) || 20;
    apply();
  });

  $('#f-reset').addEventListener('click', resetFilters);

  $('#f-errors').addEventListener('click', () => {
    clearChartLink();
    const f = state.predictions.filters;
    f.q = ''; f.label = 'all'; f.pred = 'all'; f.slice = 'all';
    f.correct = 'wrong';
    f.sort = 'error_first';
    $<HTMLInputElement>('#f-q').value = '';
    $<HTMLSelectElement>('#f-label').value = 'all';
    $<HTMLSelectElement>('#f-pred').value = 'all';
    $<HTMLSelectElement>('#f-slice').value = 'all';
    $<HTMLSelectElement>('#f-correct').value = 'wrong';
    $<HTMLSelectElement>('#f-sort').value = 'error_first';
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
    const target = e.target as HTMLElement;
    const tr = target.closest('tr');
    if (!tr) return;
    if (target.closest('button')) {
      openDetail(num(tr.dataset.index));
      return;
    }
    const selection = window.getSelection ? String(window.getSelection()) : '';
    if (selection) return;
    openDetail(num(tr.dataset.index));
  });

  const detailDialog = $('#detail-dialog') as HTMLDialogElement;
  $('#detail-close').addEventListener('click', () => closeDialog(detailDialog));
  $('#detail-prev').addEventListener('click', () => stepDetail(-1));
  $('#detail-next').addEventListener('click', () => stepDetail(1));
  detailDialog.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') { e.preventDefault(); stepDetail(-1); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); stepDetail(1); }
  });

  /* 图表联动变化时刷新图表上的选中高亮 */
  setLinkListener(() => { renderAnalysis(); });

  /* 导出 PNG 与打印 */
  bindExportButtons();
  bindPrintButton();

  /* PK 运行面板 */
  bindRunEvents();
}

/* ---------- 章节导航 ---------- */

function initSectionNav(): void {
  const links = $$('.sectionnav__link');
  if (!links.length || !('IntersectionObserver' in window)) return;
  const map = new Map<Element, HTMLElement>();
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

/* ---------- 初始化 ---------- */

function init(): void {
  /* busy 状态变化时刷新运行控件，并在空闲时冲销运行期间挂起的渲染 */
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

  /* 运行进行中不额外请求历史；任务结束后由 finishRun 刷新。 */
  if (!state.busy) void loadRunHistory();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
