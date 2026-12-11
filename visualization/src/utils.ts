/**
 * 基础工具：DOM 构造、动态值守卫与格式化。
 * $ / $$ / h / s 与原实现保持一致：元素缺失时保持原 JS 行为（后续访问自然抛错）。
 */

import { SVG_NS, FIELD_LABELS } from './constants';

/* ---------- DOM 查询 ---------- */

export function $<T extends HTMLElement = HTMLElement>(sel: string, root?: ParentNode): T {
  return ((root || document) as ParentNode).querySelector(sel) as T;
}

export function $$<T extends HTMLElement = HTMLElement>(sel: string, root?: ParentNode): T[] {
  return Array.prototype.slice.call((root || document).querySelectorAll(sel)) as T[];
}

/* ---------- 元素构造 ---------- */

/** h() 的子节点：字符串/数字转文本，其余按 Node 处理。 */
export type Kid = Node | string | number | boolean | null | undefined | Kid[];

/** h() 的属性：class/text/dataset/on* 特殊处理，其余 setAttribute。 */
export interface ElementProps {
  class?: string;
  text?: string;
  dataset?: Record<string, string>;
  [key: string]: unknown;
}

function appendKids(el: HTMLElement | SVGElement, kids: Kid[]): void {
  for (const kid of kids) {
    if (kid === null || kid === undefined || kid === false) continue;
    if (Array.isArray(kid)) { appendKids(el, kid); continue; }
    el.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
}

export function h(tag: string, props?: ElementProps | null, ...kids: Kid[]): HTMLElement {
  const el = document.createElement(tag);
  if (props) {
    for (const key of Object.keys(props)) {
      const value = props[key];
      if (value === null || value === undefined || value === false) continue;
      if (key === 'class') el.className = String(value);
      else if (key === 'text') el.textContent = String(value);
      else if (key === 'dataset') Object.assign(el.dataset, value as Record<string, string>);
      else if (key.slice(0, 2) === 'on' && typeof value === 'function') {
        el.addEventListener(key.slice(2).toLowerCase(), value as EventListener);
      } else if (value === true) el.setAttribute(key, '');
      else el.setAttribute(key, String(value));
    }
  }
  appendKids(el, kids);
  return el;
}

export interface SvgProps {
  [key: string]: string | number | boolean | null | undefined;
}

export function s(tag: string, attrs?: SvgProps | null, ...kids: Kid[]): SVGElement {
  const el = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const key of Object.keys(attrs)) {
      const value = attrs[key];
      if (value === null || value === undefined || value === false) continue;
      el.setAttribute(key, String(value));
    }
  }
  appendKids(el, kids);
  return el;
}

export function clear(el: HTMLElement | null): void {
  if (!el) return;
  while (el.firstChild) el.removeChild(el.firstChild);
}

/* ---------- 动态值守卫与取值 ---------- */

export function isObj(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

/** 依次取第一个非 null 且非 undefined 的字段。 */
export function pick(obj: unknown, ...keys: string[]): unknown {
  if (!isObj(obj)) return undefined;
  for (const key of keys) {
    const value = obj[key];
    if (value !== undefined && value !== null) return value;
  }
  return undefined;
}

/** 返回第一个对象类型的字段。 */
export function firstObj(obj: unknown, keys: string[]): Record<string, unknown> | null {
  if (!isObj(obj)) return null;
  for (const key of keys) {
    if (isObj(obj[key])) return obj[key];
  }
  return null;
}

/** 返回第一个数组类型的字段。 */
export function firstArray(obj: unknown, keys: string[]): unknown[] | null {
  if (!isObj(obj)) return null;
  for (const key of keys) {
    if (Array.isArray(obj[key])) return obj[key];
  }
  return null;
}

/** 宽松转数字；无法解析返回 null。 */
export function num(v: unknown): number | null {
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

/** 宽松转字符串；仅接受 string 与有限数字。 */
export function str(v: unknown): string | null {
  if (typeof v === 'string') return v;
  if (typeof v === 'number' && Number.isFinite(v)) return String(v);
  return null;
}

/** 宽松转布尔；无法识别返回 null。 */
export function toBool(v: unknown): boolean | null {
  if (v === true || v === false) return v;
  if (v === 1 || v === 0) return v === 1;
  if (typeof v === 'string') {
    const t = v.trim().toLowerCase();
    if (['true', '1', 'yes', 'y', '是'].indexOf(t) >= 0) return true;
    if (['false', '0', 'no', 'n', '否'].indexOf(t) >= 0) return false;
  }
  return null;
}

/** 把 notes 类字段宽松转为字符串数组。 */
export function toStrings(v: unknown): string[] {
  if (v === null || v === undefined) return [];
  if (typeof v === 'string') return v.trim() ? [v.trim()] : [];
  if (Array.isArray(v)) {
    return v.map((item: unknown) => {
      if (typeof item === 'string') return item.trim();
      if (isObj(item)) return str(pick(item, 'text', 'message', 'note', 'detail', 'content'));
      return str(item);
    }).filter((x): x is string => !!x);
  }
  if (isObj(v)) {
    const one = str(pick(v, 'text', 'message', 'note', 'detail', 'content'));
    return one ? [one] : [];
  }
  return [];
}

const LABEL_ALIASES: Record<string, 0 | 1> = {
  0: 0, 1: 1,
  neg: 0, negative: 0, neg_label: 0, '负向': 0, '负': 0, '差评': 0,
  pos: 1, positive: 1, pos_label: 1, '正向': 1, '正': 1, '好评': 1,
};

export function normalizeLabel(v: unknown): { code: 0 | 1 | null; text: string } {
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
    if (code !== undefined) return { code: code, text: code === 0 ? '负向' : '正向' };
  }
  return { code: null, text: String(v) };
}

export function fieldLabel(key: string): string {
  if (Object.prototype.hasOwnProperty.call(FIELD_LABELS, key)) {
    const label = FIELD_LABELS[key];
    if (label !== undefined) return label;
  }
  return key;
}

/* ---------- 数字与文本格式 ---------- */

const INT_FMT = new Intl.NumberFormat('zh-CN');

export function fmtInt(v: number | null | undefined): string {
  return v === null || v === undefined ? '—' : INT_FMT.format(v);
}

export function fmt4(v: number | null | undefined): string {
  return v === null || v === undefined ? '—' : v.toFixed(4);
}

export function fmtPct(v: number | null | undefined, digits?: number): string {
  return v === null || v === undefined ? '—' : (v * 100).toFixed(digits === undefined ? 2 : digits) + '%';
}

export function fmtMs(v: number | null | undefined, digits?: number): string {
  return v === null || v === undefined ? '—' : v.toFixed(digits === undefined ? 2 : digits);
}

export function fmtSec(v: number | null | undefined): string {
  return v === null || v === undefined ? '—' : v.toFixed(2) + ' s';
}

export function fmtBytes(n: number | null | undefined): string {
  if (n === null || n === undefined) return '—';
  if (n < 1024) return n + ' B';
  if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
  return (n / 1048576).toFixed(2) + ' MB';
}

export function fmtDuration(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const mm = String(Math.floor(total / 60)).padStart(2, '0');
  const ss = String(total % 60).padStart(2, '0');
  return mm + ':' + ss;
}

export function fmtClock(date: Date): string {
  const p = (n: number) => String(n).padStart(2, '0');
  return p(date.getHours()) + ':' + p(date.getMinutes()) + ':' + p(date.getSeconds());
}

export function splitLabel(v: unknown): string | null {
  if (!v) return null;
  const key = String(v).trim().toLowerCase();
  if (key === 'test' || key === 'holdout' || key === 'internal_test') return '内部留出集';
  if (key === 'validation' || key === 'val' || key === 'dev') return '开发池（validation）';
  if (key === 'train' || key === 'training') return '训练集';
  return String(v);
}

/** 疑似哈希或文件路径，展示时用等宽字体。 */
export function looksMono(v: unknown): boolean {
  if (typeof v !== 'string') return false;
  return /^[0-9a-f]{16,}$/i.test(v) || /[\\/]/.test(v) || /\.(json|csv|joblib|pt|jsonl|txt|md)$/i.test(v);
}

export function debounce<A extends unknown[]>(fn: (...args: A) => void, wait: number): (...args: A) => void {
  let timer: number | null = null;
  return (...args: A) => {
    if (timer !== null) window.clearTimeout(timer);
    timer = window.setTimeout(() => fn(...args), wait);
  };
}

/* ---------- dialog 工具 ---------- */

export function openDialog(dlg: HTMLDialogElement | null): void {
  if (!dlg) return;
  if (typeof dlg.showModal === 'function') {
    if (!dlg.open) dlg.showModal();
  } else {
    dlg.setAttribute('open', '');
  }
}

export function closeDialog(dlg: HTMLDialogElement | null): void {
  if (!dlg) return;
  if (typeof dlg.close === 'function' && dlg.open) dlg.close();
  else dlg.removeAttribute('open');
}

/* ---------- 键值展示 ---------- */

export function appendKv(dl: HTMLElement, label: string, value: unknown, cls?: string): void {
  if (value === null || value === undefined || value === '') return;
  dl.appendChild(h('dt', { text: label }));
  dl.appendChild(h('dd', { class: cls || '', text: String(value) }));
}

/** 把任意对象渲染为递归的 dl 键值列表（血缘 / meta 展示）。 */
export function kvFromObject(obj: unknown, depth: number): HTMLElement {
  const dl = h('dl', { class: 'kv kv--compact' });
  if (!isObj(obj)) return dl;
  const level = depth || 0;
  for (const key of Object.keys(obj)) {
    const value = obj[key];
    if (value === null || value === undefined) continue;
    const dt = h('dt', { text: fieldLabel(key) });
    let dd: HTMLElement;
    if (typeof value === 'boolean') {
      dd = h('dd', null, h('span', { class: 'chip ' + (value ? 'chip--ok' : 'chip--warn'), text: value ? '是' : '否' }));
    } else if (typeof value === 'number') {
      dd = h('dd', { class: 'is-num', text: String(value) });
    } else if (typeof value === 'string') {
      dd = h('dd', { class: looksMono(value) ? 'is-mono' : '', text: value });
    } else if (Array.isArray(value)) {
      if (!value.length) continue;
      if (value.every((x) => typeof x === 'string' || typeof x === 'number')) {
        dd = h('dd', { text: value.map(String).join('、') });
      } else if (level < 2) {
        const details = h('details');
        details.appendChild(h('summary', { text: value.length + ' 项' }));
        const inner = h('div', { class: 'tree' });
        value.slice(0, 20).forEach((item: unknown) => {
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
      continue;
    }
    dl.appendChild(dt);
    dl.appendChild(dd);
  }
  return dl;
}

/* ---------- CSV 解析与哈希 ---------- */

/** 手写 CSV 解析（支持引号字段与 CRLF）。 */
export function parseCSV(text: string): string[][] {
  const src = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const rows: string[][] = [];
  let row: string[] = [];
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

/** 在浏览器内计算 SHA-256；环境不支持或失败时返回 null。 */
export async function sha256Hex(buffer: ArrayBuffer): Promise<string | null> {
  if (!(window.crypto && window.crypto.subtle)) return null;
  try {
    const digest = await window.crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('');
  } catch {
    return null;
  }
}
