/** 前端常量：接口路径、超时、轮询与文案映射。 */

export const API = {
  overview: '/api/overview',
  predictions: '/api/predictions',
  analysis: '/api/analysis',
  provenance: '/api/provenance',
  runs: '/api/runs',
} as const;

export const REQUEST_TIMEOUT_MS = 20000;
export const POST_TIMEOUT_MS = 60000;
/** 预测明细分页提示（后端不支持时会被忽略） */
export const PAGE_HINT = 2000;
export const MAX_PAGES = 40;
export const POLL_FIRST_MS = 1200;
export const POLL_MAX_MS = 3000;
export const POLL_LIMIT_MS = 20 * 60 * 1000;
export const POLL_MAX_ERRORS = 5;
export const MAX_FILE_BYTES = 8 * 1024 * 1024;
export const RUN_KEY = 'htl-sentiment-viz:active-run';
export const SVG_NS = 'http://www.w3.org/2000/svg';

/** 字段中文名（未收录的键按原名展示，不猜测含义） */
export const FIELD_LABELS: Record<string, string> = {
  accuracy: 'Accuracy',
  acc: 'Accuracy',
  macro_f1: 'Macro-F1',
  macroF1: 'Macro-F1',
  negative_recall: '负类召回',
  positive_recall: '正类召回',
  ece: 'ECE',
  ece_n_bins: 'ECE 分箱数',
  n_samples: '样本数',
  num_samples: '样本数',
  threshold: '判定阈值',
  decision_threshold: '判定阈值',
  negative_support: '负类样本数',
  positive_support: '正类样本数',
  split: '数据划分',
  device: '设备',
  batch_size: '批大小',
  precision: '精度',
  max_len: '最大输入长度',
  head_max_len: '决策头最大长度',
  calibration: '校准',
  inference_option_order: '选项顺序',
  latency_scope: '计时口径',
  empty_review_fallback: '空评论回退',
  empty_review_fallback_count: '空评论回退条数',
  model_load_sec: '模型加载耗时 (s)',
  inference_sec: '纯推理耗时 (s)',
  avg_inference_ms: '平均单条耗时 (ms)',
  median_inference_ms: '中位单条耗时 (ms)',
  p95_inference_ms: 'P95 单条耗时 (ms)',
  total_wall_sec: '运行墙钟耗时 (s)',
  model_reused: '模型复用',
  service_start_sec: '服务启动耗时 (s)',
  revision: '模型 revision',
  model_id: '模型',
  encoder_fingerprint: '编码器指纹',
  encoder_frozen: '编码器冻结',
  frozen_params: '冻结参数量',
  trainable_params: '可训练参数量',
  source: '数据来源',
  source_sha256: '源文件 SHA-256',
  sha256: 'SHA-256',
  split_csv: '划分文件',
  predictions_csv: '预测产物',
  run_dir: '运行目录',
  load_seconds: '模型加载耗时 (s)',
  train_config: '训练配置',
  calibration_scope: '校准范围',
  calibration_model: '校准器',
  baseline_model: '基线模型',
  laya_weight: 'Laya 权重',
  baseline_weight: '基线权重',
  fit_scope: '拟合范围',
  ids_unique_across_splits: '跨划分 ID 唯一',
  no_exact_text_overlap_across_splits: '跨划分无重复文本',
  row_count_preserved: '行数保持一致',
  seed: '随机种子',
  rows: '行数',
  total_rows: '总行数',
  source_rows: '源文件行数',
  best_epoch: '最佳 epoch',
  temperature: '温度',
  confidence_threshold: '置信回退阈值',
  fusion: '融合',
  method: '方法',
  head: '决策头',
  python: 'Python',
  topic: '课题编号',
};

export const SLICE_NAMES: Record<string, string> = {
  negation: '含否定',
  contrast: '含转折',
  both: '否定 + 转折',
  plain: '无标记',
  overall: '全量',
};

export const OOD_NAMES: Record<string, string> = {
  maide: 'MAiDE-up 真实中文评论',
  maide_up: 'MAiDE-up 真实中文评论',
  maide_up_all_data: 'MAiDE-up 真实中文评论',
  sample: '官方样例',
  official_sample: '官方样例',
  sample_10: '官方样例',
  kaggle: 'Kaggle 携程评论',
  kaggle_ctrip: 'Kaggle 携程评论',
  online_shopping: 'online_shopping 酒店类',
  online_shopping_hotel: 'online_shopping 酒店类',
  transfer: '域外迁移集',
};

export const STATUS_MAP: Record<string, string> = {
  queued: 'queued', pending: 'queued', accepted: 'queued', waiting: 'queued', created: 'queued',
  running: 'running', in_progress: 'running', started: 'running', processing: 'running',
  success: 'success', succeeded: 'success', completed: 'success', done: 'success', finished: 'success', ok: 'success',
  failed: 'failed', error: 'failed', failure: 'failed', interrupted: 'failed',
  cancelled: 'cancelled', canceled: 'cancelled', aborted: 'cancelled',
};

export const STATUS_TEXT: Record<string, string> = {
  idle: '空闲',
  submitting: '提交中',
  queued: '排队中',
  running: '运行中',
  success: '已完成',
  failed: '失败',
  cancelled: '已取消',
  unknown: '状态未知',
};
