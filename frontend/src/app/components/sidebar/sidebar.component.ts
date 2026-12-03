import { Component, input, output } from '@angular/core';
import { ActiveTab, HealthResponse } from '../../models/triage.models';

@Component({
  selector: 'app-sidebar',
  standalone: true,
  templateUrl: './sidebar.component.html',
  styleUrl: './sidebar.component.scss',
})
export class SidebarComponent {
  readonly activeTab = input.required<ActiveTab>();
  readonly health = input<HealthResponse | null>(null);
  readonly tabSelected = output<ActiveTab>();

  readonly navItems: { id: ActiveTab; label: string }[] = [
    { id: 'analysis', label: 'Patient Analysis' },
    { id: 'performance', label: 'Model Performance' },
    { id: 'about', label: 'About Model' },
  ];

  selectTab(tab: ActiveTab): void {
    this.tabSelected.emit(tab);
  }
}
