import { useEffect, type ReactNode } from 'react';
import { useUiStore } from '../stores/ui';
import type { CinderTransport } from '../transport/types';
import { AuthGate } from './AuthGate';
import { BottomHardwareStrip } from './BottomHardwareStrip';
import { CommandPalette } from './CommandPalette';
import { ExpandableFabricDrawer } from './ExpandableFabricDrawer';
import { LeftSidebar } from './LeftSidebar';
import { ToastHost } from './ToastHost';
import { TopBar } from './TopBar';

export interface AppShellProps {
  transport: CinderTransport;
  children: ReactNode;
}

export function AppShell({ transport, children }: AppShellProps) {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (!mod) return;
      const key = e.key.toLowerCase();
      if (key === 'k') {
        e.preventDefault();
        useUiStore.getState().setCommandPaletteOpen(!useUiStore.getState().commandPaletteOpen);
      } else if (key === '1') {
        e.preventDefault();
        useUiStore.getState().setActiveWorkspace('chat');
      } else if (key === '2') {
        e.preventDefault();
        useUiStore.getState().setActiveWorkspace('monitor');
      } else if (key === '3') {
        e.preventDefault();
        useUiStore.getState().setActiveWorkspace('models');
      } else if (key === '\\') {
        e.preventDefault();
        useUiStore.getState().toggleSidebar();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  return (
    <div className="flex h-full flex-col overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <TopBar transport={transport} />

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <LeftSidebar transport={transport} />
        <main className="flex min-w-0 flex-1 flex-col overflow-hidden bg-[var(--bg-canvas)]">
          {children}
        </main>
      </div>

      <ExpandableFabricDrawer />
      <BottomHardwareStrip />
      <CommandPalette transport={transport} />
      <AuthGate transport={transport} />
      <ToastHost />
    </div>
  );
}
