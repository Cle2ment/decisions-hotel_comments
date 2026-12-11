/**
 * 数据与实验血缘（/api/provenance）。
 */

import { $, h, clear, isObj, pick, firstObj, num, str, toBool, splitLabel, fieldLabel, fmtInt, looksMono, appendKv, kvFromObject } from './utils';
import { unwrap } from './overview';
import type { Provenance } from './types';
import { state, setEndpointStatus, renderState, busyGuard } from './state';
import { request, asError } from './api';
import { API } from './constants';

export function parseProvenance(raw: unknown): Provenance | null {
  const root = unwrap(raw);
  if (!isObj(root)) return null;
  return {
    raw: root,
    model: firstObj(root, ['model', 'model_info', 'model_meta']),
    data: firstObj(root, ['data', 'dataset', 'data_info', 'data_lineage']),
    config: firstObj(root, ['config', 'configuration', 'run_config', 'settings']),
    environment: firstObj(root, ['environment', 'env', 'runtime']),
    decisions: pick(root, 'decisions', 'decision_log', 'experiments', 'experiment_decisions', 'decision_records'),
  };
}

export function renderProvenance(): void {
  const stateBox = $('#prov-state');
  const body = $('#prov-body');
  const rawBox = $('#prov-raw');

  if (busyGuard(stateBox)) { body.hidden = true; rawBox.hidden = true; return; }

  if (state.provenanceError) {
    body.hidden = true;
    rawBox.hidden = true;
    renderState(stateBox, {
      kind: 'error',
      title: '血缘数据加载失败',
      message: state.provenanceError.message,
      retry: loadProvenance,
    });
    return;
  }

  if (!state.provenance) {
    body.hidden = true;
    rawBox.hidden = true;
    renderState(stateBox, { kind: 'loading' });
    return;
  }

  const p = state.provenance;
  clear(stateBox);
  clear(body);
  body.hidden = false;

  const cards: HTMLElement[] = [];

  const modelCard = h('section', { class: 'card prov-card' });
  modelCard.appendChild(h('h3', { class: 'card__title', text: '模型' }));
  if (p.model) {
    const dl = h('dl', { class: 'kv kv--compact' });
    appendKv(dl, '模型', str(pick(p.model, 'model_id', 'id', 'name', 'model')));
    appendKv(dl, 'revision', str(pick(p.model, 'revision', 'commit', 'sha')), 'is-mono');
    const frozen = toBool(pick(p.model, 'encoder_frozen', 'frozen', 'is_frozen'));
    if (frozen !== null) {
      dl.appendChild(h('dt', { text: '编码器冻结' }));
      dl.appendChild(h('dd', null, h('span', { class: 'chip ' + (frozen ? 'chip--ok' : 'chip--warn'), text: frozen ? '是' : '否' })));
    }
    const frozenParams = num(pick(p.model, 'frozen_params', 'frozen_parameters'));
    const trainable = num(pick(p.model, 'trainable_params', 'trainable_parameters'));
    appendKv(dl, '冻结参数量', frozenParams === null ? null : fmtInt(frozenParams), 'is-num');
    appendKv(dl, '可训练参数量', trainable === null ? null : fmtInt(trainable), 'is-num');
    appendKv(dl, '决策头', str(pick(p.model, 'head', 'head_path')));
    appendKv(dl, '编码器指纹', str(pick(p.model, 'encoder_fingerprint', 'fingerprint')), 'is-mono');
    appendKv(dl, '精度', str(pick(p.model, 'precision', 'dtype')));
    appendKv(dl, '设备', str(pick(p.model, 'device')));
    const skip = new Set<string>(['model_id', 'id', 'name', 'model', 'revision', 'commit', 'sha', 'encoder_frozen', 'frozen', 'is_frozen',
      'frozen_params', 'frozen_parameters', 'trainable_params', 'trainable_parameters', 'head', 'head_path',
      'encoder_fingerprint', 'fingerprint', 'precision', 'dtype', 'device']);
    for (const key of Object.keys(p.model)) {
      if (skip.has(key)) continue;
      const value = p.model[key];
      if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
        appendKv(dl, fieldLabel(key), typeof value === 'boolean' ? (value ? '是' : '否') : value,
          typeof value === 'number' ? 'is-num' : (looksMono(value) ? 'is-mono' : ''));
      }
    }
    modelCard.appendChild(dl);
  } else {
    modelCard.appendChild(h('p', { class: 'card__hint', text: '后端未提供 model 字段。' }));
  }
  cards.push(modelCard);

  const dataCard = h('section', { class: 'card prov-card' });
  dataCard.appendChild(h('h3', { class: 'card__title', text: '数据' }));
  if (p.data) {
    const dl = h('dl', { class: 'kv kv--compact' });
    appendKv(dl, '数据来源', str(pick(p.data, 'source', 'path', 'csv', 'file')), 'is-mono');
    appendKv(dl, '源文件 SHA-256', str(pick(p.data, 'source_sha256', 'sha256', 'hash')), 'is-mono');
    appendKv(dl, '总行数', num(pick(p.data, 'total_rows', 'rows', 'n_rows')) === null ? null : fmtInt(num(pick(p.data, 'total_rows', 'rows', 'n_rows'))), 'is-num');
    appendKv(dl, '随机种子', num(pick(p.data, 'seed')), 'is-num');
    dataCard.appendChild(dl);

    const splits = pick(p.data, 'splits', 'split_sizes');
    if (isObj(splits)) {
      const table = h('table', { class: 'minitable', style: 'margin-top:.8rem' });
      table.appendChild(h('thead', null, h('tr', null,
        h('th', { scope: 'col', text: '划分' }),
        h('th', { scope: 'col', text: '行数' }),
        h('th', { scope: 'col', text: '正例' }),
        h('th', { scope: 'col', text: '负例' }))));
      const tb = h('tbody');
      for (const key of Object.keys(splits)) {
        const v = splits[key];
        const row = isObj(v) ? v : { rows: v };
        tb.appendChild(h('tr', null,
          h('th', { scope: 'row', text: splitLabel(key) || key }),
          h('td', { text: fmtInt(num(pick(row, 'rows', 'n', 'count'))) }),
          h('td', { text: fmtInt(num(pick(row, 'positive', 'pos', 'n_positive'))) }),
          h('td', { text: fmtInt(num(pick(row, 'negative', 'neg', 'n_negative'))) })));
      }
      table.appendChild(tb);
      dataCard.appendChild(table);
    }

    const checks = pick(p.data, 'checks', 'audit_checks');
    if (isObj(checks)) {
      const dl2 = h('dl', { class: 'kv kv--compact', style: 'margin-top:.8rem' });
      for (const key of Object.keys(checks)) {
        const value = toBool(checks[key]);
        dl2.appendChild(h('dt', { text: key }));
        dl2.appendChild(h('dd', null, h('span', {
          class: 'chip ' + (value === true ? 'chip--ok' : value === false ? 'chip--err' : 'chip--muted'),
          text: value === true ? '通过' : value === false ? '未通过' : String(checks[key]),
        })));
      }
      dataCard.appendChild(dl2);
    }
  } else {
    dataCard.appendChild(h('p', { class: 'card__hint', text: '后端未提供 data 字段。' }));
  }
  cards.push(dataCard);

  const configCard = h('section', { class: 'card prov-card' });
  configCard.appendChild(h('h3', { class: 'card__title', text: '运行配置' }));
  if (p.config) configCard.appendChild(kvFromObject(p.config, 0));
  else configCard.appendChild(h('p', { class: 'card__hint', text: '后端未提供 config 字段。' }));
  cards.push(configCard);

  if (p.environment) {
    const envCard = h('section', { class: 'card prov-card' });
    envCard.appendChild(h('h3', { class: 'card__title', text: '运行环境' }));
    envCard.appendChild(kvFromObject(p.environment, 0));
    cards.push(envCard);
  }

  const decisionCard = h('section', { class: 'card prov-card prov-card--wide' });
  decisionCard.appendChild(h('h3', { class: 'card__title', text: '实验决策记录' }));
  const decisions = p.decisions;
  if (Array.isArray(decisions) && decisions.length) {
    const list = h('div', { class: 'decisions' });
    decisions.forEach((item: unknown) => {
      if (typeof item === 'string') {
        list.appendChild(h('div', { class: 'decision' }, h('p', { class: 'decision__title', text: item })));
        return;
      }
      if (!isObj(item)) return;
      const box = h('div', { class: 'decision' });
      const title = str(pick(item, 'title', 'name', 'attempt', 'experiment', 'change'));
      if (title) box.appendChild(h('p', { class: 'decision__title', text: title }));
      const meta = h('div', { class: 'decision__meta' });
      const pairs: Array<[string, string | null]> = [
        ['做法', str(pick(item, 'method', 'approach', 'change', 'description', 'what'))],
        ['结果', str(pick(item, 'result', 'outcome', 'evidence', 'metrics'))],
        ['结论', str(pick(item, 'conclusion', 'decision', 'verdict', 'status'))],
        ['证据', str(pick(item, 'evidence_path', 'path', 'report', 'branch'))],
      ];
      pairs.forEach((pair) => {
        if (!pair[1]) return;
        meta.appendChild(h('p', null, h('b', { text: pair[0] }), pair[1]));
      });
      if (meta.childNodes.length) box.appendChild(meta);
      if (!title && !meta.childNodes.length) box.appendChild(kvFromObject(item, 1));
      list.appendChild(box);
    });
    decisionCard.appendChild(list);
  } else if (isObj(decisions) && Object.keys(decisions).length) {
    decisionCard.appendChild(kvFromObject(decisions, 0));
  } else {
    decisionCard.appendChild(h('p', { class: 'card__hint', text: '后端未提供实验决策记录（decisions 字段）。' }));
  }
  cards.push(decisionCard);

  cards.forEach((card) => body.appendChild(card));

  rawBox.hidden = false;
  const rawBody = $('#prov-raw-body');
  clear(rawBody);
  const tree = h('div', { class: 'tree rawjson__tree' });
  tree.appendChild(kvFromObject(p.raw, 0));
  rawBody.appendChild(tree);
}

export async function loadProvenance(): Promise<void> {
  setEndpointStatus('provenance', 'loading');
  state.provenanceError = null;
  try {
    state.provenance = parseProvenance(await request(API.provenance));
    if (!state.provenance) throw new Error('血缘接口返回的内容无法解析。');
    setEndpointStatus('provenance', 'ok');
  } catch (err) {
    const e = asError(err);
    state.provenance = null;
    state.provenanceError = e;
    setEndpointStatus('provenance', 'error', e.message);
  }
  renderProvenance();
}
