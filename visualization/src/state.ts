/**
 * 全局状态与加载状态展示。
 * renderAll / updateRunControls 由 main.ts 注册，避免模块循环依赖。
 */

import { $ } from './utils';
import { h } from './utils';
import type { AppState, EndpointKey, EndpointStatus, StateOptions } from './types';

export const state: AppState = {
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
    csvStats: null,
    csvError: '',
    metaJson: null,
  },
};

interface BusyHooks {
  onChange?: () => void;
  onFlush?: () => void;
}

let busyHooks: BusyHooks = {};

/** main.ts 注册 busy 状态变化时的回调（控件刷新与整页重渲染）。 */
export function setBusyHooks(hooks: BusyHooks): void {
  busyHooks = hooks;
}

export function setBusy(flag: boolean): void {
  state.busy = !!flag;
  if (busyHooks.onChange) busyHooks.onChange();
  if (!state.busy && state.pendingRender) {
    state.pendingRender = false;
    if (busyHooks.onFlush) busyHooks.onFlush();
  }
}

export function setEndpointStatus(key: EndpointKey, status: EndpointStatus, message?: string): void {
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

/** 运行进行中时拦截区块渲染；container 非空时显示占位提示。 */
export function busyGuard(container: HTMLElement | null): boolean {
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

/** 区块加载 / 错误 / 空状态展示。 */
export function renderState(container: HTMLElement | null, opts: StateOptions): void {
  if (!container) return;
  while (container.firstChild) container.removeChild(container.firstChild);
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
      const retry = opts.retry;
      box.appendChild(h('div', { class: 'state__actions' },
        h('button', { class: 'btn btn--ghost btn--sm', type: 'button', text: '重试', onClick: () => void retry() })));
    }
  }
  container.appendChild(box);
}
