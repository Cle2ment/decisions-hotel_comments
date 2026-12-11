/**
 * 图表导出：把页面内的 SVG 以 2x 分辨率导出为 PNG（离线、无第三方依赖）。
 *
 * 页面 SVG 依赖外部样式表与 CSS 变量，直接序列化会丢失颜色与字号；
 * 这里逐元素复制计算样式后再序列化，并用 Blob + canvas 输出 PNG。
 * 同时负责「导出 PNG」按钮的可用状态：有 SVG 才显示。
 */

import { $, $$ } from './utils';

/** 复制到导出 SVG 的样式属性（只取绘图相关，避免把页面布局样式带进图片）。 */
const EXPORT_PROPS = [
  'fill', 'fill-opacity', 'fill-rule',
  'stroke', 'stroke-width', 'stroke-opacity', 'stroke-dasharray', 'stroke-dashoffset',
  'stroke-linecap', 'stroke-linejoin',
  'font-family', 'font-size', 'font-weight', 'font-style', 'font-variant-numeric',
  'letter-spacing', 'text-anchor', 'dominant-baseline', 'paint-order', 'opacity', 'visibility',
];

const EXPORT_SCALE = 2;
const PAPER = '#ffffff';

function svgSize(svg: SVGSVGElement): { w: number; h: number } {
  const vb = svg.viewBox && svg.viewBox.baseVal;
  if (vb && vb.width > 0 && vb.height > 0) return { w: vb.width, h: vb.height };
  const rect = svg.getBoundingClientRect();
  return { w: Math.max(1, rect.width), h: Math.max(1, rect.height) };
}

function inlineStyles(source: SVGSVGElement, clone: SVGSVGElement): void {
  const from: Element[] = [source].concat(Array.from(source.querySelectorAll('*')));
  const to: Element[] = [clone].concat(Array.from(clone.querySelectorAll('*')));
  const len = Math.min(from.length, to.length);
  for (let i = 0; i < len; i++) {
    const src = from[i];
    const dst = to[i];
    const computed = window.getComputedStyle(src);
    let css = '';
    for (const prop of EXPORT_PROPS) {
      const value = computed.getPropertyValue(prop);
      if (value) css += prop + ':' + value + ';';
    }
    dst.setAttribute('style', css);
  }
}

function serialize(svg: SVGSVGElement, w: number, h: number): string {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  inlineStyles(svg, clone);
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', String(w * EXPORT_SCALE));
  clone.setAttribute('height', String(h * EXPORT_SCALE));
  if (!clone.getAttribute('viewBox')) clone.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
  clone.setAttribute('preserveAspectRatio', 'xMidYMid meet');

  /* 透明底在深色查看器里会看不清，统一垫一层纸面白底。 */
  const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  bg.setAttribute('x', '0');
  bg.setAttribute('y', '0');
  bg.setAttribute('width', String(w));
  bg.setAttribute('height', String(h));
  bg.setAttribute('fill', PAPER);
  clone.insertBefore(bg, clone.firstChild);

  const text = new XMLSerializer().serializeToString(clone);
  return '<?xml version="1.0" encoding="UTF-8"?>' + text;
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('浏览器无法把 SVG 渲染为图片'));
    img.src = url;
  });
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('浏览器未返回 PNG 数据'));
    }, 'image/png');
  });
}

function stamp(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, '0');
  return d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) + '-' + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
}

/** 把 SVG 渲染为 2x PNG 并触发浏览器下载。失败时抛出可读错误。 */
export async function exportSvgPng(svg: SVGSVGElement, slug: string): Promise<void> {
  const size = svgSize(svg);
  const markup = serialize(svg, size.w, size.h);
  const svgUrl = URL.createObjectURL(new Blob([markup], { type: 'image/svg+xml;charset=utf-8' }));
  try {
    const img = await loadImage(svgUrl);
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(size.w * EXPORT_SCALE);
    canvas.height = Math.round(size.h * EXPORT_SCALE);
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('浏览器不支持 canvas 2D，无法导出 PNG');
    ctx.fillStyle = PAPER;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const pngUrl = URL.createObjectURL(await canvasToBlob(canvas));
    try {
      const link = document.createElement('a');
      link.href = pngUrl;
      link.download = (slug || 'chart') + '-' + stamp() + '.png';
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } finally {
      window.setTimeout(() => URL.revokeObjectURL(pngUrl), 2000);
    }
  } finally {
    URL.revokeObjectURL(svgUrl);
  }
}

/** 按钮所在图表容器里没有 SVG（空状态 / 加载中）时隐藏导出按钮。 */
export function refreshExportButtons(root?: ParentNode): void {
  $$<HTMLButtonElement>('.chart-export', root).forEach((btn) => {
    const host = btn.closest('figure') || btn.closest('.card');
    const hasSvg = !!(host && host.querySelector('.chart svg'));
    btn.hidden = !hasSvg;
  });
}

/** 事件委托：点击任意「导出 PNG」按钮时导出其所在图表。 */
export function bindExportButtons(): void {
  document.addEventListener('click', (e) => {
    const target = e.target as HTMLElement;
    const btn = target.closest ? target.closest<HTMLButtonElement>('.chart-export') : null;
    if (!btn || btn.disabled) return;
    const host = btn.closest('figure') || btn.closest('.card');
    const svg = host ? host.querySelector<SVGSVGElement>('.chart svg') : null;
    if (!svg) return;
    const label = btn.textContent || '';
    btn.disabled = true;
    btn.textContent = '导出中…';
    exportSvgPng(svg, btn.dataset.slug || 'chart').then(() => {
      btn.textContent = '已导出';
      window.setTimeout(() => { btn.textContent = label; btn.disabled = false; }, 1200);
    }).catch((err: unknown) => {
      const message = err instanceof Error ? err.message : String(err);
      btn.textContent = '导出失败';
      btn.title = message;
      window.setTimeout(() => { btn.textContent = label; btn.disabled = false; }, 2400);
    });
  });
}

/** 打印 / 导出 PDF：浏览器打印对话框，样式见 styles.css 的 @media print。 */
export function bindPrintButton(): void {
  const btn = $('#print-page');
  if (btn) btn.addEventListener('click', () => window.print());
}
