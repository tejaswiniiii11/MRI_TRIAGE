import { Component, computed, inject, input, output, signal } from '@angular/core';
import {
  InferenceResponse,
  ModelSummary,
  SliceAttentionItem,
  SliceViewMode,
} from '../../models/triage.models';
import { TriageApiService } from '../../services/triage-api.service';
import { AttentionChartComponent } from '../attention-chart/attention-chart.component';
import { MriViewerComponent } from '../mri-viewer/mri-viewer.component';

@Component({
  selector: 'app-patient-analysis',
  standalone: true,
  imports: [MriViewerComponent, AttentionChartComponent],
  templateUrl: './patient-analysis.component.html',
  styleUrl: './patient-analysis.component.scss',
})
export class PatientAnalysisComponent {
  private readonly api = inject(TriageApiService);

  readonly inference = input<InferenceResponse | null>(null);
  readonly activeModel = input<ModelSummary | null>(null);
  readonly currentSliceIndex = input<number>(0);
  readonly sliceViewMode = input<SliceViewMode>('original');
  readonly threshold = input<number>(0.5);
  readonly ageOverride = input<number | null>(null);
  readonly loading = input<boolean>(false);

  readonly sliceChanged = output<number>();
  readonly viewModeChanged = output<SliceViewMode>();
  readonly thresholdChanged = output<number>();
  readonly ageChanged = output<number | null>();
  readonly openPerformanceTab = output<void>();

  readonly revealGroundTruth = signal(false);
  readonly modelDetailsOpen = signal(false);
  readonly copiedUid = signal(false);

  readonly currentSliceInfo = computed<SliceAttentionItem | null>(() => {
    const res = this.inference();
    if (!res || res.slices.length === 0) {
      return null;
    }
    const idx = this.currentSliceIndex();
    return res.slices.find((s) => s.slice_index === idx) ?? res.slices[0];
  });

  readonly displayedAge = computed<number>(() => {
    const override = this.ageOverride();
    if (override !== null) {
      return override;
    }
    const res = this.inference();
    return res?.age_used ?? res?.clinical_age ?? 50;
  });

  readonly isAgeModified = computed<boolean>(() => {
    const res = this.inference();
    const override = this.ageOverride();
    return Boolean(res && override !== null && override !== res.clinical_age);
  });

  truncateUid(uid: string): string {
    if (uid.length <= 20) {
      return uid;
    }
    return `${uid.slice(0, 8)}…${uid.slice(-8)}`;
  }

  async copyUid(uid: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(uid);
      this.copiedUid.set(true);
      setTimeout(() => this.copiedUid.set(false), 1800);
    } catch {
      // Clipboard API unavailable in non-secure context; ignore gracefully
    }
  }

  onThresholdInput(event: Event): void {
    const val = Number((event.target as HTMLInputElement).value);
    if (!Number.isNaN(val)) {
      this.thresholdChanged.emit(Number(val.toFixed(2)));
    }
  }

  resetThreshold(): void {
    this.thresholdChanged.emit(0.5);
  }

  onAgeInput(event: Event): void {
    const raw = (event.target as HTMLInputElement).value;
    if (!raw.trim()) {
      return;
    }
    const parsed = Math.round(Number(raw));
    if (!Number.isNaN(parsed)) {
      const clamped = Math.max(1, Math.min(120, parsed));
      this.ageChanged.emit(clamped);
    }
  }

  stepAge(delta: number): void {
    const next = Math.max(1, Math.min(120, this.displayedAge() + delta));
    this.ageChanged.emit(next);
  }

  resetAge(): void {
    this.ageChanged.emit(null);
  }

  getThumbnailUrl(sliceIndex: number): string {
    const res = this.inference();
    if (!res) {
      return '';
    }
    return this.api.getSliceImageUrl(res.patient_id, sliceIndex, this.sliceViewMode());
  }

  toggleGroundTruth(): void {
    this.revealGroundTruth.update((v) => !v);
  }

  toggleModelDetails(): void {
    this.modelDetailsOpen.update((v) => !v);
  }
}
