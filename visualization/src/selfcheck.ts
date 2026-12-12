/**
 * 状态/计时/摘要归一化自检（开发期检查，不进入 static/app.js 构建产物）。
 *
 * 验证 extractTiming / extractSummary 对真实 worker 结构
 * （summary.worker.timing 与 summary.worker.summary.meta_content）与
 * 旧字段形状（detail 顶层 timing/meta 等）的兼容性。
 * 关键验收：model_reused=true 必须被识别为「模型复用」而不是「后端未提供」。
 *
 * 运行：npm run check（esbuild 打包为 CJS 后由 node 执行；断言失败抛错、非零退出）。
 */

import { extractTiming, extractSummary, normalizeStatus } from './run-panel';
import type { WorkerResponse, WorkerReport, WorkerTiming, WorkerMetaContent, WorkerSummaryBlock, WorkerPaths, WorkerServiceStartup } from './types';

/* 按类型定义构造真实 worker 响应 fixture（server.py verbatim 存入 run_state.summary.worker）。 */
const workerReport: WorkerReport = {
  run_id: '20261211-101500-abc123',
  mode: 'sample',
  status: 'ok',
  rows: 10,
  model_reused: true,
  paths: {
    run_dir: 'artifacts/ui_runs/20261211-101500-abc123',
    input: 'artifacts/ui_runs/20261211-101500-abc123/input.csv',
    csv: 'artifacts/ui_runs/20261211-101500-abc123/output.csv',
    meta: 'artifacts/ui_runs/20261211-101500-abc123/output.csv.meta.json',
    run_meta: 'artifacts/ui_runs/20261211-101500-abc123/run_meta.json',
  } satisfies WorkerPaths,
  timing: {
    format_validation_sec: 0.0123,
    inference_sec: 4.5678,
    total_wall_sec: 15.5001,
  } satisfies WorkerTiming,
  service_startup: {
    started_at_utc: '2026-12-11T02:15:00Z',
    model_load_sec: 9.12,
    warmup_sec: 0.45,
    startup_total_sec: 9.7,
  } satisfies WorkerServiceStartup,
  summary: {
    rows: 10,
    output: 'artifacts/ui_runs/20261211-101500-abc123/output.csv',
    meta: 'artifacts/ui_runs/20261211-101500-abc123/output.csv.meta.json',
    meta_content: {
      topic: 7,
      num_samples: 10,
      batch_size: 1,
      device: 'cuda',
      model_load_sec: 9.12,
      inference_sec: 4.5678,
      avg_inference_ms: 456.78,
      model_reused: true,
      service_startup_sec: 9.7,
    } satisfies WorkerMetaContent,
    empty_review_fallback_count: 0,
    decision_threshold: 0.5,
    model_reused: true,
  } satisfies WorkerSummaryBlock,
};

const realShape: WorkerResponse = {
  status: 'success',
  run_dir: 'artifacts/ui_runs/20261211-101500-abc123',
  summary: { worker: workerReport },
};

/* 旧字段形状：timing/meta 直接位于顶层（历史 UI 兼容路径）。 */
const legacyFlat: WorkerResponse = {
  status: 'success',
  timing: { total_wall_sec: 12.5, inference_sec: 2.25 },
  meta: { model_reused: true, model_load_sec: 8.8, avg_inference_ms: 225, batch_size: 2, device: 'cpu' },
  n_samples: 5,
  run_dir: 'artifacts/ui_runs/legacy',
};

/* 无任何已知字段：全部回退为空。 */
const emptyShape: WorkerResponse = { status: 'success' };

let failures = 0;
function eq(name: string, actual: unknown, expected: unknown): void {
  if (actual !== expected) {
    failures += 1;
    console.error('FAIL ' + name + '：期望 ' + String(expected) + '，实际 ' + String(actual));
  }
}

/* 服务重启后回查遗留任务时，应走失败终态，而不是继续轮询。 */
const interrupted = normalizeStatus({ status: 'interrupted' });
eq('interrupted.state', interrupted.state, 'failed');
eq('interrupted.terminal', interrupted.terminal, true);
eq('running.terminal', normalizeStatus({ status: 'running' }).terminal, false);

/* --- 真实结构（summary.worker.*） --- */
const t1 = extractTiming(realShape);
eq('real.wallSec', t1.wallSec, 15.5001);
eq('real.validationSec', t1.validationSec, 0.0123);
eq('real.inferenceSec', t1.inferenceSec, 4.5678);
eq('real.avgMs', t1.avgMs, 456.78);
eq('real.modelReused', t1.modelReused, true);
eq('real.modelLoadSec', t1.modelLoadSec, 9.12);
eq('real.serviceStartSec', t1.serviceStartSec, 9.7);
eq('real.batchSize', t1.batchSize, 1);
eq('real.device', t1.device, 'cuda');
eq('real.precision', t1.precision, null);

const s1 = extractSummary(realShape);
eq('real.summary.n', s1.n, 10);
eq('real.summary.fallback', s1.fallback, 0);
eq('real.summary.topic', s1.topic, 7);
eq('real.summary.csvPath', s1.csvPath, 'artifacts/ui_runs/20261211-101500-abc123/output.csv');
eq('real.summary.metaPath', s1.metaPath, 'artifacts/ui_runs/20261211-101500-abc123/output.csv.meta.json');
eq('real.summary.inputPath', s1.inputPath, 'artifacts/ui_runs/20261211-101500-abc123/input.csv');
eq('real.summary.runDir', s1.runDir, 'artifacts/ui_runs/20261211-101500-abc123');

/* --- 旧字段形状兼容 --- */
const t2 = extractTiming(legacyFlat);
eq('legacy.wallSec', t2.wallSec, 12.5);
eq('legacy.inferenceSec', t2.inferenceSec, 2.25);
eq('legacy.avgMs', t2.avgMs, 225);
eq('legacy.modelReused', t2.modelReused, true);
eq('legacy.modelLoadSec', t2.modelLoadSec, 8.8);
eq('legacy.batchSize', t2.batchSize, 2);
eq('legacy.device', t2.device, 'cpu');
eq('legacy.validationSec', t2.validationSec, null);

const s2 = extractSummary(legacyFlat);
eq('legacy.summary.n', s2.n, 5);
eq('legacy.summary.runDir', s2.runDir, 'artifacts/ui_runs/legacy');

/* --- 空字段：显示空值而不是崩溃 --- */
const t3 = extractTiming(emptyShape);
eq('empty.modelReused', t3.modelReused, null);
eq('empty.wallSec', t3.wallSec, null);
eq('empty.avgMs', t3.avgMs, null);

const s3 = extractSummary(emptyShape);
eq('empty.summary.n', s3.n, null);
eq('empty.summary.csvPath', s3.csvPath, null);

if (failures > 0) {
  throw new Error('归一化自检失败：' + failures + ' 项断言未通过');
}
console.log('状态、计时和摘要归一化自检通过（中断终态、真实 worker 结构、旧字段形状与空回退）。');
