import { Component, HostListener, computed, effect, inject, input, output, signal } from '@angular/core';
import { SliceAttentionItem, SliceViewMode } from '../../models/triage.models';
import { TriageApiService } from '../../services/triage-api.service';

@Component({
  selector: 'app-mri-viewer',
  standalone: true,
  templateUrl: './mri-viewer.component.html',
  styleUrl: './mri-viewer.component.scss',
})
export class MriViewerComponent {
  private readonly api = inject(TriageApiService);

  readonly patientId = input<string>('');
  readonly totalSlices = input<number>(0);
  readonly currentSliceIndex = input<number>(0);
  readonly viewMode = input<SliceViewMode>('original');
  readonly sliceInfo = input<SliceAttentionItem | null>(null);
  readonly supportsAttention = input<boolean>(true);
  readonly mriSequence = input<string>('Coronal T2-FLAIR');

  readonly sliceChanged = output<number>();
  readonly viewModeChanged = output<SliceViewMode>();

  readonly zoomLevel = signal(1);
  readonly panX = signal(0);
  readonly panY = signal(0);
  readonly isDragging = signal(false);
  readonly fullscreenOpen = signal(false);
  private dragStartX = 0;
  private dragStartY = 0;

  readonly imageUrl = computed(() => {
    const pid = this.patientId();
    const total = this.totalSlices();
    const idx = this.currentSliceIndex();
    if (!pid || total <= 0 || idx < 0 || idx >= total) {
      return '';
    }
    return this.api.getSliceImageUrl(pid, idx, this.viewMode());
  });

  readonly imageTransform = computed(() => {
    const z = this.zoomLevel();
    const x = this.panX();
    const y = this.panY();
    return `translate(${x}px, ${y}px) scale(${z})`;
  });

  constructor() {
    // Preload all retained slice PNGs in the background for smooth slider scrubbing
    effect(() => {
      const pid = this.patientId();
      const total = this.totalSlices();
      const mode = this.viewMode();
      if (!pid || total <= 0) {
        return;
      }
      for (let i = 0; i < total; i++) {
        const img = new Image();
        img.src = this.api.getSliceImageUrl(pid, i, mode);
      }
    });

    // Reset pan/zoom when patient changes
    effect(() => {
      this.patientId();
      this.zoomLevel.set(1);
      this.panX.set(0);
      this.panY.set(0);
    });
  }

  @HostListener('window:keydown', ['$event'])
  onKeydown(event: KeyboardEvent): void {
    const tag = (event.target as HTMLElement | null)?.tagName;
    if (tag && ['INPUT', 'SELECT', 'TEXTAREA'].includes(tag)) {
      return;
    }

    if (event.key === 'Escape' && this.fullscreenOpen()) {
      this.fullscreenOpen.set(false);
      return;
    }

    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      this.prevSlice();
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      this.nextSlice();
    }
  }

  prevSlice(): void {
    const idx = this.currentSliceIndex();
    if (idx > 0) {
      this.sliceChanged.emit(idx - 1);
    }
  }

  nextSlice(): void {
    const idx = this.currentSliceIndex();
    const maxIdx = this.totalSlices() - 1;
    if (idx < maxIdx) {
      this.sliceChanged.emit(idx + 1);
    }
  }

  onSliderInput(event: Event): void {
    const val = Number((event.target as HTMLInputElement).value);
    if (!Number.isNaN(val)) {
      this.sliceChanged.emit(val);
    }
  }

  setMode(mode: SliceViewMode): void {
    if (mode !== this.viewMode()) {
      this.viewModeChanged.emit(mode);
    }
  }

  zoomIn(): void {
    this.zoomLevel.update((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))));
  }

  zoomOut(): void {
    this.zoomLevel.update((z) => {
      const next = Math.max(1.0, Number((z - 0.25).toFixed(2)));
      if (next === 1.0) {
        this.panX.set(0);
        this.panY.set(0);
      }
      return next;
    });
  }

  resetZoom(): void {
    this.zoomLevel.set(1);
    this.panX.set(0);
    this.panY.set(0);
  }

  onMouseDown(event: MouseEvent): void {
    if (this.zoomLevel() <= 1) {
      return;
    }
    this.isDragging.set(true);
    this.dragStartX = event.clientX - this.panX();
    this.dragStartY = event.clientY - this.panY();
  }

  onMouseMove(event: MouseEvent): void {
    if (!this.isDragging()) {
      return;
    }
    this.panX.set(event.clientX - this.dragStartX);
    this.panY.set(event.clientY - this.dragStartY);
  }

  onMouseUp(): void {
    this.isDragging.set(false);
  }

  toggleFullscreen(): void {
    this.fullscreenOpen.update((v) => !v);
  }
}
