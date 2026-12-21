import * as Dialog from '@radix-ui/react-dialog';
import { Search } from 'lucide-react';
import { useMemo, useState } from 'react';
import { useChatStore } from '../stores/chat';
import { useTelemetryStore } from '../stores/telemetry';
import { useUiStore } from '../stores/ui';
import type { CinderTransport } from '../transport/types';

export interface CommandPaletteProps {
  transport: CinderTransport;
}

interface PaletteCommand {
  id: string;
  label: string;
  hint?: string;
  run: () => void;
}

export function CommandPalette({ transport }: CommandPaletteProps) {
  const open = useUiStore((s) => s.commandPaletteOpen);
  const setOpen = useUiStore((s) => s.setCommandPaletteOpen);
  const setActiveWorkspace = useUiStore((s) => s.setActiveWorkspace);
  const setMonitorTab = useUiStore((s) => s.setMonitorTab);
  const toggleTheme = useUiStore((s) => s.toggleTheme);
  const toggleInspector = useUiStore((s) => s.toggleInspector);
  const toggleFabricDrawer = useUiStore((s) => s.toggleFabricDrawer);
  const pushToast = useUiStore((s) => s.pushToast);

  const createThread = useChatStore((s) => s.createThread);
  const models = useTelemetryStore((s) => s.models);
  const routerModels = useTelemetryStore((s) => s.routerStatus?.models ?? null);
  const setSelectedModelId = useTelemetryStore((s) => s.setSelectedModelId);
  const pollOnce = useTelemetryStore((s) => s.pollOnce);

  const [query, setQuery] = useState('');

  const commands = useMemo<PaletteCommand[]>(() => {
    const base: PaletteCommand[] = [
      {
        id: 'ws-chat',
        label: 'Go to Chat',
        hint: '⌘1',
        run: () => setActiveWorkspace('chat'),
      },
      {
        id: 'ws-monitor',
        label: 'Go to Monitor',
        hint: '⌘2',
        run: () => setActiveWorkspace('monitor'),
      },
      {
        id: 'open-live-logs',
        label: 'Open Live Logs',
        hint: 'Monitor',
        run: () => {
          setMonitorTab('logs');
          setActiveWorkspace('monitor');
        },
      },
      {
        id: 'ws-models',
        label: 'Go to Models',
        hint: '⌘3',
        run: () => setActiveWorkspace('models'),
      },
      {
        id: 'new-thread',
        label: 'New Chat Thread',
        run: () => {
          createThread();
          setActiveWorkspace('chat');
        },
      },
      {
        id: 'toggle-theme',
        label: 'Toggle Light / Dark Theme',
        run: () => toggleTheme(),
      },
      {
        id: 'toggle-inspector',
        label: 'Toggle Chat Inspector',
        run: () => {
          setActiveWorkspace('chat');
          toggleInspector();
        },
      },
      {
        id: 'toggle-fabric',
        label: 'Toggle Compute Fabric Drawer',
        run: () => toggleFabricDrawer(),
      },
      {
        id: 'release-memory',
        label: 'Release Idle Model Memory',
        run: () => {
          void transport
            .releaseMemory('all', false)
            .then((r) => {
              pushToast(r.summary, 'success');
              return pollOnce(transport);
            })
            .catch((e) => {
              pushToast(e instanceof Error ? e.message : 'Release failed', 'error');
            });
        },
      },
    ];

    const modelIds =
      routerModels && routerModels.length > 0
        ? routerModels.map((m) => m.id)
        : models.map((m) => m.id);
    for (const id of modelIds) {
      base.push({
        id: `model-${id}`,
        label: `Switch Model: ${id}`,
        hint: 'Model',
        run: () => setSelectedModelId(id, transport),
      });
    }
    return base;
  }, [
    createThread,
    models,
    pollOnce,
    pushToast,
    routerModels,
    setActiveWorkspace,
    setMonitorTab,
    setSelectedModelId,
    toggleFabricDrawer,
    toggleInspector,
    toggleTheme,
    transport,
  ]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter(
      (c) =>
        c.label.toLowerCase().includes(q) ||
        (c.hint && c.hint.toLowerCase().includes(q))
    );
  }, [commands, query]);

  function executeCommand(cmd: PaletteCommand) {
    setOpen(false);
    setQuery('');
    cmd.run();
  }

  return (
    <Dialog.Root
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (!next) setQuery('');
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/30 backdrop-blur-[1px]" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed top-[18%] left-1/2 z-50 w-[min(92vw,520px)] -translate-x-1/2 overflow-hidden rounded-[12px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] shadow-[var(--shadow-popover)]"
        >
          <Dialog.Title className="sr-only">Command Palette</Dialog.Title>
          <div className="flex items-center gap-2 border-b border-[var(--border-hairline)] px-3.5 py-2.5">
            <Search className="h-4 w-4 shrink-0 text-[var(--text-muted)]" />
            <input
              autoFocus
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && filtered[0]) {
                  e.preventDefault();
                  executeCommand(filtered[0]);
                }
              }}
              placeholder="Jump to workspace, switch model, or run action…"
              className="w-full bg-transparent text-[13px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
            />
          </div>
          <div className="max-h-72 overflow-y-auto p-1.5">
            {filtered.length === 0 ? (
              <div className="px-3 py-4 text-center text-[12px] text-[var(--text-muted)]">
                No matching commands
              </div>
            ) : (
              filtered.map((cmd) => (
                <button
                  key={cmd.id}
                  type="button"
                  onClick={() => executeCommand(cmd)}
                  className="flex w-full cursor-pointer items-center justify-between rounded-[7px] px-3 py-2 text-left text-[12.5px] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                >
                  <span>{cmd.label}</span>
                  {cmd.hint && (
                    <span className="font-mono text-[11px] text-[var(--text-muted)]">
                      {cmd.hint}
                    </span>
                  )}
                </button>
              ))
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
