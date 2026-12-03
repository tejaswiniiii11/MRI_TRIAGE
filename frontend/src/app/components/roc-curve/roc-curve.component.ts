import { Component, computed, input } from '@angular/core';
import { RocCurveData } from '../../models/triage.models';

@Component({
  selector: 'app-roc-curve',
  standalone: true,
  templateUrl: './roc-curve.component.html',
  styleUrl: './roc-curve.component.scss',
})
export class RocCurveComponent {
  readonly roc = input<RocCurveData | null>(null);

  readonly svgWidth = 420;
  readonly svgHeight = 320;
  readonly padLeft = 52;
  readonly padRight = 24;
  readonly padTop = 20;
  readonly padBottom = 44;

  readonly plotW = this.svgWidth - this.padLeft - this.padRight;
  readonly plotH = this.svgHeight - this.padTop - this.padBottom;

  readonly ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  readonly svgData = computed(() => {
    const data = this.roc();
    if (!data || data.fpr.length === 0) {
      return null;
    }

    const toX = (fpr: number) => this.padLeft + fpr * this.plotW;
    const toY = (tpr: number) => this.padTop + (1 - tpr) * this.plotH;

    const coords = data.fpr.map((fpr, i) => ({
      x: toX(fpr),
      y: toY(data.tpr[i]),
    }));

    const linePath = coords
      .map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
      .join(' ');

    const baseBottom = this.padTop + this.plotH;
    const areaPath =
      `${linePath} L ${coords[coords.length - 1].x.toFixed(1)} ${baseBottom.toFixed(1)} ` +
      `L ${coords[0].x.toFixed(1)} ${baseBottom.toFixed(1)} Z`;

    const op = data.operating_point;
    const opX = toX(op.fpr);
    const opY = toY(op.tpr);

    return {
      linePath,
      areaPath,
      opX,
      opY,
      op,
      auc: data.auc,
      diagStartX: toX(0),
      diagStartY: toY(0),
      diagEndX: toX(1),
      diagEndY: toY(1),
    };
  });

  xPos(v: number): number {
    return this.padLeft + v * this.plotW;
  }

  yPos(v: number): number {
    return this.padTop + (1 - v) * this.plotH;
  }
}
