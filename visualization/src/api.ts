/**
 * 请求层：带超时的 fetch 封装与错误归一化。
 * 只访问本机同源 /api/*，无外部请求。
 */

import { REQUEST_TIMEOUT_MS } from './constants';

/** request 抛出的错误；status/payload 来自 HTTP 响应，raw 来自非法 JSON 文本。 */
export class AppError extends Error {
  status?: number;
  payload?: unknown;
  raw?: string;
}

/** 把任意抛出值归一化为 AppError，避免在 catch 中触碰 unknown。 */
export function asError(err: unknown): AppError {
  if (err instanceof AppError) return err;
  const message = err instanceof Error ? err.message : String(err);
  const out = new AppError(message);
  return out;
}

/** 从动态 JSON 中提取人类可读的错误信息。 */
export function errorMessage(data: unknown): string | null {
  if (!data) return null;
  if (typeof data === 'string') return data;
  const obj = data as Record<string, unknown>;
  const detail = pickErrorField(obj);
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((item: unknown) => {
      if (item !== null && typeof item === 'object') {
        const rec = item as Record<string, unknown>;
        const msg = pickMsgField(rec);
        return msg || JSON.stringify(item);
      }
      return String(item);
    });
    return parts.join('；');
  }
  if (detail !== null && typeof detail === 'object') {
    const rec = detail as Record<string, unknown>;
    return pickMsgField(rec) || JSON.stringify(detail);
  }
  return null;
}

function pickErrorField(obj: Record<string, unknown>): unknown {
  for (const key of ['detail', 'error', 'message', 'error_message', 'msg']) {
    const value = obj[key];
    if (value !== undefined && value !== null) return value;
  }
  return null;
}

function pickMsgField(obj: Record<string, unknown>): string | null {
  for (const key of ['msg', 'message', 'detail']) {
    const value = obj[key];
    if (typeof value === 'string' && value) return value;
  }
  return null;
}

export interface RequestOptions {
  method?: string;
  /** 序列化为 JSON 的请求体。 */
  body?: unknown;
  timeout?: number;
}

/** 发起同源请求并解析 JSON；非 2xx 或非法 JSON 抛出 AppError。 */
export async function request(url: string, options?: RequestOptions): Promise<unknown> {
  const opts = options || {};
  const controller = new AbortController();
  const timeout = opts.timeout || REQUEST_TIMEOUT_MS;
  const timer = window.setTimeout(() => controller.abort(), timeout);
  let res: Response;
  try {
    res = await fetch(url, {
      method: opts.method || 'GET',
      headers: Object.assign({ Accept: 'application/json' }, opts.body !== undefined ? { 'Content-Type': 'application/json' } : null),
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal: controller.signal,
      cache: 'no-store',
    });
  } catch (err) {
    window.clearTimeout(timer);
    if (err instanceof Error && err.name === 'AbortError') {
      throw new AppError('请求超时（' + Math.round(timeout / 1000) + ' 秒内未响应）');
    }
    const detail = err instanceof Error && err.message ? err.message : '网络错误';
    throw new AppError('无法连接本机服务：' + detail);
  }

  let text = '';
  try {
    text = await res.text();
  } finally {
    window.clearTimeout(timer);
  }

  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text) as unknown;
    } catch {
      data = null;
    }
  }

  if (!res.ok) {
    const msg = errorMessage(data) ||
      (res.statusText ? res.statusText + '（HTTP ' + res.status + '）' : 'HTTP ' + res.status);
    const err = new AppError(msg);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  if (text && data === null) {
    const err = new AppError('接口返回的内容不是合法 JSON');
    err.raw = text.slice(0, 300);
    throw err;
  }
  return data;
}
