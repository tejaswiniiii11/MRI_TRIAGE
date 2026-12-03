import { Component, OnDestroy, OnInit, computed, inject, signal } from '@angular/core';
import { Subject, Subscription, catchError, debounceTime, of, switchMap } from 'rxjs';
import {
  ActiveTab,
  CohortFilter,
  HealthResponse,
  InferenceResponse,
  ModelPerformanceResponse,
  ModelSummary,
  PatientSummary,
  SliceViewMode,
} from './models/triage.models';
import { TriageApiService } from './services/triage-api.service';
import { SidebarComponent } from './components/sidebar/sidebar.component';
import { TopBarComponent } from './components/top-bar/top-bar.component';
import { PatientAnalysisComponent } from './components/patient-analysis/patient-analysis.component';
import { ModelPerformanceComponent } from './components/model-performance/model-performance.component';
import { AboutModelComponent } from './components/about-model/about-model.component';

interface InferenceParams {
  patientId: string;
  modelId: string;
  threshold: number;
  ageOverride: number | null;
}

interface PerformanceParams {
  modelId: string;
  threshold: number;
}

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [
    SidebarComponent,
    TopBarComponent,
    PatientAnalysisComponent,
    ModelPerformanceComponent,
    AboutModelComponent,
  ],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App implements OnInit, OnDestroy {
  private readonly api = inject(TriageApiService);
  private readonly subs = new Subscription();

  private readonly inferenceTrigger$ = new Subject<InferenceParams>();
  private readonly performanceTrigger$ = new Subject<PerformanceParams>();
  private lastAutoCenteredKey = '';

  readonly activeTab = signal<ActiveTab>('analysis');
  readonly health = signal<HealthResponse | null>(null);
  readonly models = signal<ModelSummary[]>([]);
  readonly selectedModelId = signal<string>('');
  readonly selectedCohort = signal<CohortFilter>('test');
  readonly cohortCounts = signal<Record<string, number>>({});
  readonly patients = signal<PatientSummary[]>([]);
  readonly selectedPatientId = signal<string>('');
  readonly threshold = signal<number>(0.5);
  readonly ageOverride = signal<number | null>(null);
  readonly currentSliceIndex = signal<number>(0);
  readonly sliceViewMode = signal<SliceViewMode>('original');

  readonly inferenceResult = signal<InferenceResponse | null>(null);
  readonly modelPerformance = signal<ModelPerformanceResponse | null>(null);
  readonly loadingInference = signal<boolean>(false);
  readonly loadingPerformance = signal<boolean>(false);
  readonly errorMessage = signal<string | null>(null);
  readonly disclaimer = signal<string>(
    'This system is intended for AI-assisted MRI triage and worklist prioritisation. It does not provide an autonomous radiological diagnosis.'
  );

  readonly activeModel = computed<ModelSummary | null>(() => {
    const id = this.selectedModelId();
    return this.models().find((m) => m.id === id) ?? null;
  });

  ngOnInit(): void {
    this.setupReactivePipelines();
    this.loadInitialData();
  }

  ngOnDestroy(): void {
    this.subs.unsubscribe();
  }

  private setupReactivePipelines(): void {
    this.subs.add(
      this.inferenceTrigger$
        .pipe(
          debounceTime(60),
          switchMap((params) => {
            this.loadingInference.set(true);
            this.errorMessage.set(null);
            return this.api
              .runInference({
                patient_id: params.patientId,
                model_id: params.modelId,
                threshold: params.threshold,
                age: params.ageOverride,
              })
              .pipe(
                catchError((err) => {
                  const detail = err?.error?.detail || 'Failed to run inference on backend API.';
                  this.errorMessage.set(String(detail));
                  this.loadingInference.set(false);
                  return of(null);
                })
              );
          })
        )
        .subscribe((res) => {
          this.loadingInference.set(false);
          if (!res) {
            return;
          }
          this.inferenceResult.set(res);

          // Auto-center slice viewer on top contributing slice when switching patient/model
          const key = `${res.patient_id}::${res.model_id}`;
          if (key !== this.lastAutoCenteredKey) {
            this.lastAutoCenteredKey = key;
            if (res.supports_attention && res.top_contributing_slices.length > 0) {
              this.currentSliceIndex.set(res.top_contributing_slices[0].slice_index);
            } else {
              this.currentSliceIndex.set(Math.floor(res.retained_slice_count / 2));
            }
          } else if (this.currentSliceIndex() >= res.retained_slice_count) {
            this.currentSliceIndex.set(Math.max(0, res.retained_slice_count - 1));
          }
        })
    );

    this.subs.add(
      this.performanceTrigger$
        .pipe(
          debounceTime(60),
          switchMap((params) => {
            this.loadingPerformance.set(true);
            return this.api.getModelPerformance(params.modelId, params.threshold).pipe(
              catchError((err) => {
                const detail = err?.error?.detail || 'Failed to load model performance metrics.';
                this.errorMessage.set(String(detail));
                this.loadingPerformance.set(false);
                return of(null);
              })
            );
          })
        )
        .subscribe((perf) => {
          this.loadingPerformance.set(false);
          if (perf) {
            this.modelPerformance.set(perf);
          }
        })
    );
  }

  private loadInitialData(): void {
    this.subs.add(
      this.api
        .getHealth()
        .pipe(catchError(() => of(null)))
        .subscribe((h) => {
          if (h) {
            this.health.set(h);
            this.cohortCounts.set(h.cohort_counts);
          }
        })
    );

    this.subs.add(
      this.api
        .getModels()
        .pipe(
          catchError(() => {
            this.errorMessage.set(
              'Unable to connect to the FastAPI backend on port 8000. Ensure uvicorn is running.'
            );
            return of(null);
          })
        )
        .subscribe((res) => {
          if (!res) {
            return;
          }
          this.models.set(res.models);
          this.disclaimer.set(res.disclaimer);
          this.selectedModelId.set(res.default_model_id);
          this.triggerPerformance();
          this.loadCohortPatients(this.selectedCohort(), '996299-000085');
        })
    );
  }

  private loadCohortPatients(cohort: CohortFilter, preferredPatientId?: string): void {
    this.subs.add(
      this.api
        .getPatients(cohort, '', 1000, 0)
        .pipe(
          catchError(() => {
            this.errorMessage.set('Failed to fetch patient cohort from backend.');
            return of(null);
          })
        )
        .subscribe((res) => {
          if (!res) {
            return;
          }
          this.patients.set(res.patients);
          this.cohortCounts.set(res.cohort_counts);

          if (res.patients.length === 0) {
            this.selectedPatientId.set('');
            return;
          }

          const preferred = preferredPatientId
            ? res.patients.find((p) => p.patient_id === preferredPatientId)
            : undefined;
          const nextPid = preferred ? preferred.patient_id : res.patients[0].patient_id;
          this.selectedPatientId.set(nextPid);
          this.ageOverride.set(null);
          this.triggerInference();
        })
    );
  }

  private triggerInference(): void {
    const patientId = this.selectedPatientId();
    const modelId = this.selectedModelId();
    if (!patientId || !modelId) {
      return;
    }
    this.inferenceTrigger$.next({
      patientId,
      modelId,
      threshold: this.threshold(),
      ageOverride: this.ageOverride(),
    });
  }

  private triggerPerformance(): void {
    const modelId = this.selectedModelId();
    if (!modelId) {
      return;
    }
    this.performanceTrigger$.next({
      modelId,
      threshold: this.threshold(),
    });
  }

  onTabSelected(tab: ActiveTab): void {
    this.activeTab.set(tab);
  }

  onCohortChanged(cohort: CohortFilter): void {
    this.selectedCohort.set(cohort);
    this.loadCohortPatients(cohort);
  }

  onPatientChanged(patientId: string): void {
    this.selectedPatientId.set(patientId);
    this.ageOverride.set(null);
    this.triggerInference();
  }

  onStepPatient(delta: -1 | 1): void {
    const list = this.patients();
    if (list.length <= 1) {
      return;
    }
    const idx = list.findIndex((p) => p.patient_id === this.selectedPatientId());
    const current = idx >= 0 ? idx : 0;
    const nextIdx = (current + delta + list.length) % list.length;
    this.onPatientChanged(list[nextIdx].patient_id);
  }

  onModelChanged(modelId: string): void {
    this.selectedModelId.set(modelId);
    this.triggerInference();
    this.triggerPerformance();
  }

  onThresholdChanged(nextThreshold: number): void {
    this.threshold.set(nextThreshold);
    this.triggerInference();
    this.triggerPerformance();
  }

  onAgeChanged(nextAge: number | null): void {
    this.ageOverride.set(nextAge);
    this.triggerInference();
  }

  onSliceChanged(idx: number): void {
    this.currentSliceIndex.set(idx);
  }

  onViewModeChanged(mode: SliceViewMode): void {
    this.sliceViewMode.set(mode);
  }
}
