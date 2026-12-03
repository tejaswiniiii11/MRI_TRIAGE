import { Component, input } from '@angular/core';
import { ModelSummary } from '../../models/triage.models';

@Component({
  selector: 'app-about-model',
  standalone: true,
  templateUrl: './about-model.component.html',
  styleUrl: './about-model.component.scss',
})
export class AboutModelComponent {
  readonly activeModel = input<ModelSummary | null>(null);
  readonly cohortCounts = input<Record<string, number>>({});
}
