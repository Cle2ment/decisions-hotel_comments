/**
 * 共享类型定义。
 *
 * 后端 /api/* 返回动态 JSON，字段可能缺失或使用别名；
 * 解析层使用 unknown + 类型守卫收窄，归一化后产出这里的强类型接口。
 */

import type { AppError } from './api';

/** 标签归一化结果：code 为 0（负向）/ 1（正向）或 null（未标注/未知）。 */
export interface LabelInfo {
  code: 0 | 1 | null;
  text: string;
}

/** 归一化后的一条预测明细。 */
export interface Prediction {
  index: number;
  id: string;
  review: string;
  label: LabelInfo;
  pred: LabelInfo;
  conf: number | null;
  probPos: number | null;
  probNeg: number | null;
  correct: boolean | null;
  latency: number | null;
  /** 评论字符数（后端 review_length；缺失时按评论文本长度计算）。 */
  reviewLength: number | null;
  slice: string | null;
  negation: boolean | null;
  contrast: boolean | null;
  errorType: string | null;
  reasonTag: string | null;
  reviewStatus: string | null;
  errorMessage: string | null;
  /** 后端原始行（动态 JSON）。 */
  raw: Record<string, unknown>;
  /** 已被已知字段消费的原始键。 */
  consumed: Set<string>;
}

/** 延迟统计（概览卡片）。 */
export interface LatencySummary {
  mean: number | null;
  median: number | null;
  p95: number | null;
  min: number | null;
  max: number | null;
  count: number | null;
}

/** 概览接口解析结果。 */
export interface Overview {
  raw: Record<string, unknown>;
  accuracy: number | null;
  macroF1: number | null;
  negRecall: number | null;
  posRecall: number | null;
  ece: number | null;
  eceBins: number | null;
  n: number | null;
  negSupport: number | null;
  posSupport: number | null;
  threshold: number | null;
  latency: LatencySummary;
  meta: Record<string, unknown>;
  split: string | null;
  notes: string[];
}

/** 2×2 混淆矩阵（行=真实，列=预测，[0]=负向、[1]=正向）。 */
export interface ConfusionData {
  matrix: number[][];
  ordered: boolean;
}

/** 可靠性图单个分箱。 */
export interface ReliabilityBin {
  count: number | null;
  acc: number | null;
  conf: number | null;
  lower: number | null;
  upper: number | null;
  center: number | null;
}

export interface ReliabilityData {
  bins: ReliabilityBin[];
  nBins: number | null;
  inferred: boolean;
}

/** 风险—覆盖曲线上的一个点。 */
export interface RiskPoint {
  coverage: number;
  risk: number;
  threshold: number | null;
  /** 后端给出的保留条数（n_kept）；未提供时为 null，界面不推算。 */
  kept: number | null;
  /** 后端给出的拒答条数（n_rejected）；未提供时为 null。 */
  rejected: number | null;
}

/** 随机拒答基线：均匀随机拒答不改变保留集期望错误率，表现为常数线。 */
export interface RiskBaseline {
  risk: number | null;
  description: string | null;
  points: RiskPoint[];
}

export interface RiskCoverageData {
  points: RiskPoint[];
  /** 后端显式给出的当前工作点；没有则为 null（界面不编造）。 */
  operating: RiskPoint | null;
  /** 后端是否提供了 operating_point 字段（用于区分「未提供」与「提供但不可解析」）。 */
  operatingProvided: boolean;
  baseline: RiskBaseline | null;
  overallErrorRate: number | null;
  criterion: string | null;
}

/** 语言现象切片统计。 */
export interface SliceEntry {
  key: string;
  name: string;
  rawName: string;
  n: number | null;
  accuracy: number | null;
  macroF1: number | null;
  negRecall: number | null;
  posRecall: number | null;
  ece: number | null;
  errors: number | null;
  sufficient: boolean | null;
  notes: string[];
}

/** 域外诊断单个条目的指标。 */
export interface OodMetrics {
  n: number | null;
  accuracy: number | null;
  macroF1: number | null;
  negRecall: number | null;
  posRecall: number | null;
  ece: number | null;
  errors: number | null;
}

/** 域外诊断单个条目。 */
export interface OodEntry {
  key: string;
  name: string;
  metrics: OodMetrics;
  notes: string[];
  reference: Record<string, unknown> | null;
  rows: unknown[];
  source: string | null;
}

/**
 * /api/analysis 的 external_diagnostic 独立块（ui_data.build_external_diagnostic）。
 * summary 为 transfer_summary.json 原文；exists=false 时后端明确报告产物不存在。
 */
export interface ExternalDiagnostic {
  exists: boolean | null;
  summary: Record<string, unknown> | null;
  source: string | null;
  note: string | null;
}

/** /api/analysis 解析结果。 */
export interface Analysis {
  raw: Record<string, unknown>;
  confusion: ConfusionData | null;
  reliability: ReliabilityData | null;
  riskCoverage: RiskCoverageData | null;
  slices: SliceEntry[];
  slicesNote: string | null;
  ood: OodEntry[];
  externalDiagnostic: ExternalDiagnostic | null;
}

/** /api/provenance 解析结果。 */
export interface Provenance {
  raw: Record<string, unknown>;
  model: Record<string, unknown> | null;
  data: Record<string, unknown> | null;
  config: Record<string, unknown> | null;
  environment: Record<string, unknown> | null;
  decisions: unknown;
}

/**
 * GET /api/runs/{run_id} 的响应（run_state + 嵌套 worker 报告）。
 * 已知字段在下面给出类型，其余字段经索引签名兜底；
 * 所有值仍经 pick/num/str/isObj 守卫后使用，形状缺失时回退旧字段。
 */
export interface WorkerResponse {
  status?: unknown;
  /** 成功时承载 worker 原始响应（verbatim）。 */
  summary?: { worker?: WorkerReport; [key: string]: unknown };
  error?: unknown;
  run_dir?: unknown;
  [key: string]: unknown;
}

/** worker 响应中的分项计时（run_meta 同构）。 */
export interface WorkerTiming {
  format_validation_sec?: unknown;
  inference_sec?: unknown;
  total_wall_sec?: unknown;
  [key: string]: unknown;
}

/** 产物 meta.json 的内容（固定 7 键 + 服务追加字段）。 */
export interface WorkerMetaContent {
  topic?: unknown;
  num_samples?: unknown;
  batch_size?: unknown;
  device?: unknown;
  model_load_sec?: unknown;
  inference_sec?: unknown;
  avg_inference_ms?: unknown;
  model_reused?: unknown;
  service_startup_sec?: unknown;
  service_warmup_sec?: unknown;
  [key: string]: unknown;
}

/** predict_csv 运行摘要（含产物路径与 meta_content）。 */
export interface WorkerSummaryBlock {
  rows?: unknown;
  output?: unknown;
  meta?: unknown;
  meta_content?: WorkerMetaContent;
  empty_review_fallback_count?: unknown;
  decision_threshold?: unknown;
  model_reused?: unknown;
  [key: string]: unknown;
}

/** worker 产物绝对路径。 */
export interface WorkerPaths {
  run_dir?: unknown;
  input?: unknown;
  csv?: unknown;
  meta?: unknown;
  run_meta?: unknown;
  [key: string]: unknown;
}

/** 常驻服务启动计时（单列，不计入单条耗时）。 */
export interface WorkerServiceStartup {
  started_at_utc?: unknown;
  model_load_sec?: unknown;
  warmup_sec?: unknown;
  startup_total_sec?: unknown;
  [key: string]: unknown;
}

/** server.py verbatim 存入 run_state.summary.worker 的 worker 原始响应。 */
export interface WorkerReport {
  run_id?: unknown;
  mode?: unknown;
  status?: unknown;
  rows?: unknown;
  model_reused?: unknown;
  paths?: WorkerPaths;
  timing?: WorkerTiming;
  service_startup?: WorkerServiceStartup;
  summary?: WorkerSummaryBlock;
  [key: string]: unknown;
}

/** 产物 meta.json 的内容（动态 JSON，用于原始字段展示）。 */
export type MetaContent = Record<string, unknown>;

/** 单次运行提取出的计时信息。 */
export interface RunTiming {
  wallSec: number | null;
  validationSec: number | null;
  inferenceSec: number | null;
  avgMs: number | null;
  medianMs: number | null;
  p95Ms: number | null;
  modelLoadSec: number | null;
  serviceStartSec: number | null;
  modelReused: boolean | null;
  batchSize: number | null;
  device: string | null;
  precision: string | null;
}

/** 单次运行提取出的结果摘要。 */
export interface RunSummary {
  n: number | null;
  pos: number | null;
  neg: number | null;
  fallback: number | null;
  topic: number | null;
  csvPath: string | null;
  metaPath: string | null;
  inputPath: string | null;
  runDir: string | null;
}

/**
 * GET /api/runs 列表中的一条运行记录（归一化后）。
 * 约定形状 `{run_id, mode, filename, status, created_at, timing, summary}`；
 * 任何字段缺失都归一化为 null，界面显示「—」而不推算。
 */
export interface RunHistoryItem {
  runId: string | null;
  mode: string | null;
  filename: string | null;
  /** 归一化后的状态键（success / failed / running / queued / cancelled / unknown）。 */
  status: string;
  statusRaw: string | null;
  createdAt: string | null;
  finishedAt: string | null;
  /** 用于排序的时间戳（毫秒）；无法解析时为 null。 */
  timeMs: number | null;
  wallSec: number | null;
  validationSec: number | null;
  inferenceSec: number | null;
  avgMs: number | null;
  /** avgMs 是否由 inference_sec / 行数 推算（界面以「≈」标注）。 */
  avgMsDerived: boolean;
  medianMs: number | null;
  p95Ms: number | null;
  modelLoadSec: number | null;
  modelReused: boolean | null;
  rows: number | null;
}

/** 由产物 CSV 计算出的统计。 */
export interface CsvPreviewRow {
  id: string;
  pred: LabelInfo;
  conf: number | null;
  lat: number | null;
}

export interface CsvStats {
  n: number;
  pos: number;
  neg: number;
  unknown: number;
  confMin: number | null;
  confMax: number | null;
  confMean: number | null;
  latMean: number | null;
  latMedian: number | null;
  latP95: number | null;
  latMax: number | null;
  preview: CsvPreviewRow[];
}

/** 输入 CSV 检查问题。 */
export interface CsvIssue {
  level: 'fatal' | 'warn' | 'ok';
  text: string;
}

/** 输入 CSV 检查结果。 */
export interface CsvInfo {
  header: string[];
  n: number;
  issues: CsvIssue[];
  fatal: boolean;
}

/** 已选择的运行输入文件。 */
export interface RunFile {
  name: string;
  size: number;
  text: string;
  sha256: string | null;
  info: CsvInfo;
}

/** 运行任务所处阶段。 */
export type RunPhase = 'idle' | 'submitting' | 'queued' | 'running' | 'success' | 'failed' | 'cancelled';

/** 运行方式。 */
export type RunMode = 'sample' | 'formal';

/** 运行面板状态。 */
export interface RunState {
  file: RunFile | null;
  mode: RunMode;
  active: boolean;
  phase: RunPhase;
  runId: string | null;
  detail: WorkerResponse | null;
  message: string;
  errorLog: string;
  startedAt: number;
  elapsedTimer: number | null;
  pollTimer: number | null;
  pollErrors: number;
  pollStartedAt: number;
  result: WorkerResponse | null;
  csvStats: CsvStats | null;
  csvError: string;
  metaJson: MetaContent | null;
}

/** 预测明细筛选条件。 */
export type FilterKey = 'label' | 'pred' | 'correct' | 'slice' | 'sort';

export interface Filters {
  q: string;
  label: string;
  pred: string;
  correct: string;
  slice: string;
  sort: string;
}

/** 预测明细区块状态。 */
export interface PredictionsState {
  rows: Prediction[];
  total: number | null;
  error: AppError | null;
  loaded: boolean;
  view: Prediction[];
  page: number;
  size: number;
  filters: Filters;
}

/**
 * 图表 → 预测表联动筛选：点击图表元素后应用到预测明细表。
 * 只读筛选，不包含任何阈值或调参控件。
 */
export interface ChartLink {
  /** 唯一键，图表据此高亮当前选择。 */
  key: string;
  /** 来源图表名。 */
  source: string;
  /** 面向用户的筛选描述。 */
  label: string;
  /** 同步到工具栏控件的筛选值（仅使用现有控件）。 */
  filters?: Partial<Filters>;
  /** 工具栏无法表达的附加条件（置信度区间、长度区间、语言机制分组）。 */
  test?: (row: Prediction) => boolean;
}

/** 错误类型：FN = 真实正向误判为负向；FP = 真实负向误判为正向。 */
export type ErrorKind = 'fn' | 'fp';

/** FN/FP 置信度分布的一个分箱。 */
export interface ErrorHistBin {
  lo: number;
  hi: number;
  fn: number;
  fp: number;
}

/** 语言机制分组（negation / contrast / both / plain）的错误统计。 */
export interface MechanismGroupStat {
  key: string;
  name: string;
  n: number;
  errors: number;
  rate: number | null;
}

/** 评论长度分箱的错误统计。 */
export interface LengthBinStat {
  key: string;
  label: string;
  lo: number;
  /** 上界（不含）；最后一箱为 null 表示无上界。 */
  hi: number | null;
  n: number;
  errors: number;
  rate: number | null;
}

/** 概览/分析/血缘各端点的加载状态。 */
export type EndpointKey = 'overview' | 'predictions' | 'analysis' | 'provenance';

export type EndpointStatus = 'idle' | 'loading' | 'ok' | 'error';

export interface EndpointState {
  status: EndpointStatus;
  message: string;
}

/** 详情抽屉状态。 */
export interface DetailState {
  pos: number;
}

/** 应用全局状态。 */
export interface AppState {
  endpoints: Record<EndpointKey, EndpointState>;
  overview: Overview | null;
  overviewError: AppError | null;
  analysis: Analysis | null;
  analysisError: AppError | null;
  provenance: Provenance | null;
  provenanceError: AppError | null;
  predictions: PredictionsState;
  busy: boolean;
  pendingRender: boolean;
  loadedAt: Date | null;
  detail: DetailState;
  run: RunState;
}

/** renderState 的展示选项。 */
export interface StateOptions {
  kind?: 'info' | 'error' | 'loading' | 'empty';
  compact?: boolean;
  title?: string;
  message?: string;
  detail?: string;
  retry?: () => void | Promise<void>;
}
