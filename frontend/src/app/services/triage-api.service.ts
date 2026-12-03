import { HttpClient, HttpParams } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import {
  CohortFilter,
  HealthResponse,
  InferenceRequest,
  InferenceResponse,
  ModelListResponse,
  ModelPerformanceResponse,
  PatientDetailResponse,
  PatientListResponse,
  SliceViewMode,
} from '../models/triage.models';

@Injectable({ providedIn: 'root' })
export class TriageApiService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = '/api';

  getHealth(): Observable<HealthResponse> {
    return this.http.get<HealthResponse>(`${this.baseUrl}/health`);
  }

  getModels(): Observable<ModelListResponse> {
    return this.http.get<ModelListResponse>(`${this.baseUrl}/models`);
  }

  getModelPerformance(modelId: string, threshold: number): Observable<ModelPerformanceResponse> {
    const params = new HttpParams().set('threshold', threshold.toFixed(2));
    return this.http.get<ModelPerformanceResponse>(
      `${this.baseUrl}/models/${encodeURIComponent(modelId)}/performance`,
      { params }
    );
  }

  getPatients(
    cohort: CohortFilter,
    search = '',
    limit = 1000,
    offset = 0
  ): Observable<PatientListResponse> {
    let params = new HttpParams()
      .set('cohort', cohort)
      .set('limit', String(limit))
      .set('offset', String(offset));

    if (search.trim()) {
      params = params.set('search', search.trim());
    }

    return this.http.get<PatientListResponse>(`${this.baseUrl}/patients`, { params });
  }

  getPatientDetail(patientId: string): Observable<PatientDetailResponse> {
    return this.http.get<PatientDetailResponse>(
      `${this.baseUrl}/patients/${encodeURIComponent(patientId)}`
    );
  }

  runInference(payload: InferenceRequest): Observable<InferenceResponse> {
    return this.http.post<InferenceResponse>(`${this.baseUrl}/inference`, payload);
  }

  getSliceImageUrl(patientId: string, sliceIndex: number, mode: SliceViewMode): string {
    return `${this.baseUrl}/patients/${encodeURIComponent(patientId)}/slices/${sliceIndex}?mode=${mode}`;
  }
}
