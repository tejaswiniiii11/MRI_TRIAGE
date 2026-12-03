import { Component, input } from '@angular/core';
import { ConfusionMatrixData } from '../../models/triage.models';

@Component({
  selector: 'app-confusion-matrix',
  standalone: true,
  templateUrl: './confusion-matrix.component.html',
  styleUrl: './confusion-matrix.component.scss',
})
export class ConfusionMatrixComponent {
  readonly cm = input<ConfusionMatrixData | null>(null);
  readonly threshold = input<number>(0.5);

  pct(count: number, total: number): string {
    if (!total) {
      return '0.0%';
    }
    return `${((count / total) * 100).toFixed(1)}%`;
  }
}
