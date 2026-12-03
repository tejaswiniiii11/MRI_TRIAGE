import { Component, ElementRef, HostListener, computed, inject, input, output, signal } from '@angular/core';
import { CohortFilter, ModelSummary, PatientSummary } from '../../models/triage.models';

interface ModelGroup {
  group: string;
  items: ModelSummary[];
}

@Component({
  selector: 'app-top-bar',
  standalone: true,
  templateUrl: './top-bar.component.html',
  styleUrl: './top-bar.component.scss',
})
export class TopBarComponent {
  private readonly hostRef = inject(ElementRef<HTMLElement>);

  readonly models = input<ModelSummary[]>([]);
  readonly selectedModelId = input<string>('');
  readonly activeModel = input<ModelSummary | null>(null);
  readonly cohort = input<CohortFilter>('test');
  readonly cohortCounts = input<Record<string, number>>({});
  readonly patients = input<PatientSummary[]>([]);
  readonly selectedPatientId = input<string>('');
  readonly loadingInference = input<boolean>(false);

  readonly modelChanged = output<string>();
  readonly cohortChanged = output<CohortFilter>();
  readonly patientChanged = output<string>();
  readonly stepPatient = output<-1 | 1>();

  readonly patientDropdownOpen = signal(false);
  readonly modelDropdownOpen = signal(false);
  readonly patientSearchText = signal('');
  readonly modelSearchText = signal('');

  readonly cohortOptions: { id: CohortFilter; label: string }[] = [
    { id: 'test', label: 'Test' },
    { id: 'val', label: 'Val' },
    { id: 'train', label: 'Train' },
    { id: 'all', label: 'All' },
  ];

  readonly filteredModelGroups = computed<ModelGroup[]>(() => {
    const q = this.modelSearchText().trim().toLowerCase();
    const groups = new Map<string, ModelSummary[]>();
    for (const model of this.models()) {
      if (
        q &&
        !model.short_name.toLowerCase().includes(q) &&
        !model.name.toLowerCase().includes(q) &&
        !model.details.formulation.toLowerCase().includes(q)
      ) {
        continue;
      }
      const arr = groups.get(model.group) ?? [];
      arr.push(model);
      groups.set(model.group, arr);
    }
    return Array.from(groups.entries()).map(([group, items]) => ({ group, items }));
  });

  readonly filteredPatients = computed<PatientSummary[]>(() => {
    const query = this.patientSearchText().trim().toLowerCase();
    const list = this.patients();
    if (!query) {
      return list.slice(0, 120);
    }
    return list
      .filter(
        (p) =>
          p.patient_id.toLowerCase().includes(query) ||
          p.study_instance_uid.toLowerCase().includes(query)
      )
      .slice(0, 120);
  });

  readonly selectedPatient = computed<PatientSummary | null>(() => {
    const pid = this.selectedPatientId();
    return this.patients().find((p) => p.patient_id === pid) ?? null;
  });

  readonly currentPatientPosition = computed<{ index: number; total: number }>(() => {
    const list = this.patients();
    const idx = list.findIndex((p) => p.patient_id === this.selectedPatientId());
    return { index: idx >= 0 ? idx + 1 : 0, total: list.length };
  });

  @HostListener('document:click', ['$event'])
  onDocumentClick(event: MouseEvent): void {
    if (!this.hostRef.nativeElement.contains(event.target as Node)) {
      this.patientDropdownOpen.set(false);
      this.modelDropdownOpen.set(false);
    }
  }

  @HostListener('window:keydown.escape')
  onEscape(): void {
    this.patientDropdownOpen.set(false);
    this.modelDropdownOpen.set(false);
  }

  togglePatientDropdown(): void {
    const next = !this.patientDropdownOpen();
    this.patientDropdownOpen.set(next);
    if (next) {
      this.modelDropdownOpen.set(false);
      this.patientSearchText.set('');
    }
  }

  toggleModelDropdown(): void {
    const next = !this.modelDropdownOpen();
    this.modelDropdownOpen.set(next);
    if (next) {
      this.patientDropdownOpen.set(false);
      this.modelSearchText.set('');
    }
  }

  onPatientSearchInput(event: Event): void {
    this.patientSearchText.set((event.target as HTMLInputElement).value);
  }

  onModelSearchInput(event: Event): void {
    this.modelSearchText.set((event.target as HTMLInputElement).value);
  }

  selectPatient(patientId: string): void {
    this.patientDropdownOpen.set(false);
    this.patientSearchText.set('');
    if (patientId !== this.selectedPatientId()) {
      this.patientChanged.emit(patientId);
    }
  }

  selectModel(modelId: string): void {
    this.modelDropdownOpen.set(false);
    this.modelSearchText.set('');
    if (modelId && modelId !== this.selectedModelId()) {
      this.modelChanged.emit(modelId);
    }
  }

  selectCohort(c: CohortFilter): void {
    if (c !== this.cohort()) {
      this.patientDropdownOpen.set(false);
      this.modelDropdownOpen.set(false);
      this.cohortChanged.emit(c);
    }
  }

  getCohortCount(c: CohortFilter): number {
    return this.cohortCounts()[c] ?? 0;
  }
}
