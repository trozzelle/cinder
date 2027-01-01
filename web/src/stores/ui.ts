import { create } from 'zustand';
import { DEFAULT_UI_PREFERENCES } from '../storage/browser';
import type { StorageAdapter } from '../storage/types';
import type { WorkspaceId } from '../workspaces/registry';
import { useLogsStore } from './logs';
import { getStorage } from './runtime';

export type ChatViewMode = 'chat' | 'logprobs' | 'raw';
export type MonitorTab = 'overview' | 'logs';

export interface ToastItem {
  id: string;
  title: string;
  tone: 'info' | 'success' | 'warning' | 'error';
}

function syncDomTheme(theme: 'light' | 'dark'): void {
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.theme = theme;
  }
}

export interface UiState {
  activeWorkspace: WorkspaceId;
  monitorTab: MonitorTab;
  chatViewMode: ChatViewMode;
  theme: 'light' | 'dark';
  sidebarCollapsed: boolean;
  inspectorOpen: boolean;
  fabricDrawerOpen: boolean;
  commandPaletteOpen: boolean;
  toasts: ToastItem[];
  setActiveWorkspace: (ws: WorkspaceId) => void;
  setMonitorTab: (tab: MonitorTab) => void;
  openLogsForRequest: (requestId: string) => void;
  setChatViewMode: (mode: ChatViewMode) => void;
  setTheme: (theme: 'light' | 'dark') => void;
  toggleTheme: () => void;
  setSidebarCollapsed: (collapsed: boolean) => void;
  toggleSidebar: () => void;
  setInspectorOpen: (open: boolean) => void;
  toggleInspector: () => void;
  setFabricDrawerOpen: (open: boolean) => void;
  toggleFabricDrawer: () => void;
  setCommandPaletteOpen: (open: boolean) => void;
  pushToast: (title: string, tone?: ToastItem['tone']) => void;
  dismissToast: (id: string) => void;
  hydratePreferences: (storage?: StorageAdapter) => void;
  reset: (storage?: StorageAdapter) => void;
}

function persistUiPrefs(partial: {
  theme?: 'light' | 'dark';
  inspectorOpen?: boolean;
  sidebarCollapsed?: boolean;
}): void {
  const storage = getStorage();
  const prev = storage.loadPreferences();
  storage.savePreferences({
    ...prev,
    ...partial,
  });
}

let toastSeq = 0;

export const useUiStore = create<UiState>((set, get) => ({
  activeWorkspace: 'chat',
  monitorTab: 'overview',
  chatViewMode: 'chat',
  theme: DEFAULT_UI_PREFERENCES.theme,
  sidebarCollapsed: DEFAULT_UI_PREFERENCES.sidebarCollapsed,
  inspectorOpen: DEFAULT_UI_PREFERENCES.inspectorOpen,
  fabricDrawerOpen: false,
  commandPaletteOpen: false,
  toasts: [],

  setActiveWorkspace(activeWorkspace) {
    set({ activeWorkspace });
  },

  setMonitorTab(monitorTab) {
    set({ monitorTab });
  },

  openLogsForRequest(requestId) {
    useLogsStore.getState().setFilters({ searchQuery: requestId });
    set({ activeWorkspace: 'monitor', monitorTab: 'logs' });
  },

  setChatViewMode(chatViewMode) {
    set({ chatViewMode });
  },

  setTheme(theme) {
    syncDomTheme(theme);
    persistUiPrefs({ theme });
    set({ theme });
  },

  toggleTheme() {
    const next = get().theme === 'light' ? 'dark' : 'light';
    syncDomTheme(next);
    persistUiPrefs({ theme: next });
    set({ theme: next });
  },

  setSidebarCollapsed(sidebarCollapsed) {
    persistUiPrefs({ sidebarCollapsed });
    set({ sidebarCollapsed });
  },

  toggleSidebar() {
    const next = !get().sidebarCollapsed;
    persistUiPrefs({ sidebarCollapsed: next });
    set({ sidebarCollapsed: next });
  },

  setInspectorOpen(inspectorOpen) {
    persistUiPrefs({ inspectorOpen });
    set({ inspectorOpen });
  },

  toggleInspector() {
    const next = !get().inspectorOpen;
    persistUiPrefs({ inspectorOpen: next });
    set({ inspectorOpen: next });
  },

  setFabricDrawerOpen(fabricDrawerOpen) {
    set({ fabricDrawerOpen });
  },

  toggleFabricDrawer() {
    set((s) => ({ fabricDrawerOpen: !s.fabricDrawerOpen }));
  },

  setCommandPaletteOpen(commandPaletteOpen) {
    set({ commandPaletteOpen });
  },

  pushToast(title, tone = 'info') {
    const id = `toast-${++toastSeq}`;
    set((s) => ({ toasts: [...s.toasts.slice(-4), { id, title, tone }] }));
    if (typeof window !== 'undefined') {
      window.setTimeout(() => {
        get().dismissToast(id);
      }, 4200);
    }
  },

  dismissToast(id) {
    set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
  },

  hydratePreferences(storageOverride) {
    const prefs = (storageOverride ?? getStorage()).loadPreferences();
    syncDomTheme(prefs.theme);
    set({
      theme: prefs.theme,
      sidebarCollapsed: prefs.sidebarCollapsed,
      inspectorOpen: prefs.inspectorOpen,
    });
  },

  reset(storageOverride) {
    const prefs = (storageOverride ?? getStorage()).loadPreferences();
    syncDomTheme(prefs.theme);
    set({
      activeWorkspace: 'chat',
      monitorTab: 'overview',
      chatViewMode: 'chat',
      theme: prefs.theme,
      sidebarCollapsed: false,
      inspectorOpen: false,
      fabricDrawerOpen: false,
      commandPaletteOpen: false,
      toasts: [],
    });
  },
}));
