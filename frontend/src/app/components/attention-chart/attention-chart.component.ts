import { Component, computed, input, output, signal } from '@angular/core';
import { SliceAttentionItem } from '../../models/triage.models';

interface ChartPoint {
  slice: SliceAttentionItem;
  x: number;
  y: number;
}

@Component({
  selector: 'app-attention-chart',
  standalone: true,
  templateUrl: './attention-chart.component.html',
  styleUrl: './attention-chart.component.scss',
})
export class AttentionChartComponent {
  readonly slices = input<SliceAttentionItem[]>([]);
  readonly supportsAttention = input<boolean>(true);
  readonly currentSliceIndex = input<number>(0);

  readonly sliceSelected = output<number>();

  readonly hoveredIndex = signal<number | null>(null);

  readonly padLeft = 48;
  readonly padRight = 20;
  readonly padTop = 14;
  readonly padBottom = 32;
  readonly svgWidth = 640;
  readonly svgHeight = 168;

  readonly plotWidth = this.svgWidth - this.padLeft - this.padRight;
  readonly plotHeight = this.svgHeight - this.padTop - this.padBottom;

  readonly chartData = computed(() => {
    const items = this.slices();
    if (!this.supportsAttention() || items.length === 0) {
      return null;
    }

    const weights = items.map((s) => s.attention_weight ?? 0);
    const maxW = Math.max(...weights, 0.05);
    // Round up cleanly to nearest 0.05 step
    const yMax = Math.max(0.10, Math.ceil((maxW * 1.18) / 0.05) * 0.05);

    const points: ChartPoint[] = items.map((s, idx) => {
      const rel = items.length > 1 ? s.relative_position : 0.5;
      const x = this.padLeft + rel * this.plotWidth;
      const w = s.attention_weight ?? 0;
      const y = this.padTop + this.plotHeight - (w / yMax) * this.plotHeight;
      return { slice: s, x, y };
    });

    const linePath = points
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
      .join(' ');

    const baselineY = this.padTop + this.plotHeight;
    const areaPath =
      `${linePath} L ${points[points.length - 1].x.toFixed(1)} ${baselineY.toFixed(1)} ` +
      `L ${points[0].x.toFixed(1)} ${baselineY.toFixed(1)} Z`;

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => {
      const val = yMax * frac;
      const y = this.padTop + this.plotHeight * (1 - frac);
      return { val, y, label: val.toFixed(2) };
    });

    const xTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0].map((val) => ({
      val,
      x: this.padLeft + val * this.plotWidth,
      label: val.toFixed(1),
    }));

    return { points, linePath, areaPath, yTicks, xTicks, yMax };
  });

  readonly activePoint = computed(() => {
    const data = this.chartData();
    if (!data) {
      return null;
    }
    return data.points.find((p) => p.slice.slice_index === this.currentSliceIndex()) ?? null;
  });

  readonly hoveredPoint = computed(() => {
    const data = this.chartData();
    const hIdx = this.hoveredIndex();
    if (!data || hIdx === null) {
      return null;
    }
    return data.points.find((p) => p.slice.slice_index === hIdx) ?? null;
  });

  selectPoint(sliceIndex: number): void {
    this.sliceSelected.emit(sliceIndex);
  }
}
