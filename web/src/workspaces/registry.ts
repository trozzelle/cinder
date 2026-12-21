export type WorkspaceId = 'chat' | 'monitor' | 'models';

export interface WorkspaceDescriptor {
  id: WorkspaceId | 'scope' | 'audio';
  label: string;
  shortcut?: string;
  comingSoon?: boolean;
  waveLabel?: string;
}

export const WORKSPACE_REGISTRY: readonly WorkspaceDescriptor[] = [
  { id: 'chat', label: 'Chat', shortcut: '⌘1' },
  { id: 'monitor', label: 'Monitor', shortcut: '⌘2' },
  { id: 'models', label: 'Models', shortcut: '⌘3' },
  { id: 'scope', label: 'Scope', comingSoon: true, waveLabel: 'Wave 2' },
  { id: 'audio', label: 'Audio', comingSoon: true, waveLabel: 'Wave 3' },
];
