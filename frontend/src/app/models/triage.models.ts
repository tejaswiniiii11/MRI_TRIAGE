export type ActiveTab = 'analysis' | 'performance' | 'about';
export type CohortFilter = 'test' | 'val' | 'train' | 'all';
export type SliceViewMode = 'original' | 'preprocessed';

export interface HealthResponse {
  status: string;
  device: string;
  total_models: number;
  total_patients: number;
  cohort_counts: Record<string, number>;
  default_model_id: string;
}

export interface ClassificationMetrics {
  roc_auc: number;
  accuracy: number;
  balanced_accuracy: number;
  sensitivity: number;
  specificity: number;
  precision: number;
  f1_score: number;
}

export interface ConfusionMatrixData {
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  total: number;
  matrix: number[][];
}

export interface RocOperatingPoint {
  threshold: number;
  fpr: number;
  tpr: number;
}

export interface RocCurveData {
  fpr: number[];
  tpr: number[];
  thresholds: number[];
  auc: number;
  operating_point: RocOperatingPoint;
}

export interface ModelDetailsInfo {
  backbone: string;
  backbone_display: string;
  embedding_dim: number;
  pooling: string;
  pooling_display: string;
  formulation: 'Age-Aware' | 'Age-Independent';
  is_age_aware: boolean;
  supports_attention: boolean;
  checkpoint_filename: string;
  version: string;
  epoch: number;
  preprocessing_summary: string;
}

export interface ModelSummary {
  id: string;
  name: string;
  short_name: string;
  group: string;
  is_default: boolean;
  details: ModelDetailsInfo;
  metrics_at_default: ClassificationMetrics;
}

export interface ModelListResponse {
  default_model_id: string;
  models: ModelSummary[];
  disclaimer: string;
}

export interface ModelPerformanceResponse {
  model_id: string;
  model_name: string;
  formulation: 'Age-Aware' | 'Age-Independent';
  cohort_name: string;
  cohort_size: number;
  threshold: number;
  metrics: ClassificationMetrics;
  confusion_matrix: ConfusionMatrixData;
  roc_curve: RocCurveData;
}

export interface GroundTruthInfo {
  classification: string;
  classification_age_aware: string;
  classification_age_independent: string;
  diagnosis: string | null;
  significance: string | null;
}

export interface PatientSummary {
  patient_id: string;
  study_instance_uid: string;
  cohort: 'test' | 'val' | 'train';
  clinical_age: number;
  mri_sequence: string;
}

export interface PatientListResponse {
  cohort: string;
  total: number;
  limit: number;
  offset: number;
  cohort_counts: Record<string, number>;
  patients: PatientSummary[];
}

export interface PatientDetailResponse extends PatientSummary {
  original_slice_count: number;
  retained_slice_count: number;
  ground_truth: GroundTruthInfo;
}

export interface InferenceRequest {
  patient_id: string;
  model_id?: string | null;
  threshold?: number;
  age?: number | null;
}

export interface TriageRecommendation {
  level: 'routine' | 'urgent';
  label: string;
  description: string;
}

export interface SliceAttentionItem {
  slice_index: number;
  slice_number: number;
  relative_position: number;
  attention_weight: number | null;
  attention_percentage: number | null;
  is_top_contributing: boolean;
  top_rank: number | null;
}

export interface InferenceResponse {
  patient_id: string;
  study_instance_uid: string;
  cohort: 'test' | 'val' | 'train';
  mri_sequence: string;
  model_id: string;
  model_name: string;
  model_details: ModelDetailsInfo;
  prediction: 'NORMAL' | 'ABNORMAL';
  abnormality_probability: number;
  confidence: number;
  threshold: number;
  triage_recommendation: TriageRecommendation;
  is_age_aware: boolean;
  age_used: number | null;
  clinical_age: number;
  original_slice_count: number;
  retained_slice_count: number;
  supports_attention: boolean;
  slices: SliceAttentionItem[];
  top_contributing_slices: SliceAttentionItem[];
  ground_truth: GroundTruthInfo;
  is_concordant_with_ground_truth: boolean;
  disclaimer: string;
}
