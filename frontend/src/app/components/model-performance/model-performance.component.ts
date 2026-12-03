import { Component, computed, input, output } from '@angular/core';
import { ModelPerformanceResponse, ModelSummary } from '../../models/triage.models';
import { ConfusionMatrixComponent } from '../confusion-matrix/confusion-matrix.component';
import { RocCurveComponent } from '../roc-curve/roc-curve.component';

@Component({
  selector: 'app-model-performance',
  standalone: true,
  imports: [RocCurveComponent, ConfusionMatrixComponent],
  templateUrl: './model-performance.component.html',
  styleUrl: './model-performance.component.scss',
})
export class ModelPerformanceComponent {
  readonly performance = input<ModelPerformanceResponse | null>(null);
  readonly models = input<ModelSummary[]>([]);
  readonly selectedModelId = input<string>('');
  readonly threshold = input<number>(0.5);
  readonly loading = input<boolean>(false);

  readonly thresholdChanged = output<number>();
  readonly modelSelected = output<string>();

  readonly keyFormulations = computed(() => {
    const map = new Map(this.models().map((m) => [m.id, m]));
    return [
      {
        badge: 'v3 Best Model',
        title: 'Age-Independent v3',
        subtitle: 'DINOv2-Base · Attention Pooling',
        model: map.get('dinov2_attn_v3') ?? null,
      },
      {
        badge: 'Age-Independent v2',
        title: 'Age-Independent Model',
        subtitle: 'DINOv2-Base · Position-Aware Attention',
        model: map.get('dinov2_pos_attn_v2_age_ind') ?? null,
      },
      {
        badge: 'Age-Aware v2',
        title: 'Age-Aware Model',
        subtitle: 'DINOv2-Base · Position-Aware Attention + Age',
        model: map.get('dinov2_pos_attn_v2_age_aware') ?? null,
      },
    ];
  });

  onThresholdInput(event: Event): void {
    const val = Number((event.target as HTMLInputElement).value);
    if (!Number.isNaN(val)) {
      this.thresholdChanged.emit(Number(val.toFixed(2)));
    }
  }

  resetThreshold(): void {
    this.thresholdChanged.emit(0.5);
  }

  selectModel(modelId: string): void {
    if (modelId !== this.selectedModelId()) {
      this.modelSelected.emit(modelId);
    }
  }
}
