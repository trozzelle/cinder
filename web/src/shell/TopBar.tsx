import * as Popover from '@radix-ui/react-popover';
import {
  AlertTriangle,
  ChevronDown,
  Command,
  Moon,
  PanelLeft,
  PanelRight,
  Sun,
} from 'lucide-react';
import { Badge, type BadgeTone } from '../design-system/Badge';
import { Button } from '../design-system/Button';
import { SegmentedControl } from '../design-system/SegmentedControl';
import { useTelemetryStore } from '../stores/telemetry';
import { useUiStore, type ChatViewMode } from '../stores/ui';
import type { CinderTransport } from '../transport/types';

export interface TopBarProps {
  transport: CinderTransport;
}

const VIEW_MODES: ReadonlyArray<{ value: ChatViewMode; label: string }> = [
  { value: 'chat', label: 'Chat' },
  { value: 'logprobs', label: 'Logprobs' },
  { value: 'raw', label: 'Raw' },
];

function isResidentState(state: string | undefined): boolean {
  return state === 'ready' || state === 'idle' || state === 'active';
}

function stateTone(state: string | undefined): BadgeTone {
  if (isResidentState(state)) return 'green';
  if (state === 'loading' || state === 'starting') return 'amber';
  if (state === 'error' || state === 'failed') return 'red';
  return 'neutral';
}

export function TopBar({ transport }: TopBarProps) {
  const activeWorkspace = useUiStore((s) => s.activeWorkspace);
  const chatViewMode = useUiStore((s) => s.chatViewMode);
  const theme = useUiStore((s) => s.theme);
  const inspectorOpen = useUiStore((s) => s.inspectorOpen);
  const setActiveWorkspace = useUiStore((s) => s.setActiveWorkspace);
  const setMonitorTab = useUiStore((s) => s.setMonitorTab);
  const setChatViewMode = useUiStore((s) => s.setChatViewMode);
  const toggleTheme = useUiStore((s) => s.toggleTheme);
  const toggleSidebar = useUiStore((s) => s.toggleSidebar);
  const toggleInspector = useUiStore((s) => s.toggleInspector);
  const setCommandPaletteOpen = useUiStore((s) => s.setCommandPaletteOpen);

  const selectedModelId = useTelemetryStore((s) => s.selectedModelId);
  const routerModels = useTelemetryStore((s) => s.routerStatus?.models ?? null);
  const models = useTelemetryStore((s) => s.models);
  const childStatus = useTelemetryStore((s) => s.childStatus);
  const logging = useTelemetryStore((s) => s.logging);
  const connectionState = useTelemetryStore((s) => s.connectionState);
  const setSelectedModelId = useTelemetryStore((s) => s.setSelectedModelId);

  const verboseCaptureActive = Boolean(logging?.full_logging || logging?.log_prompts);

  const selectedMeta = models.find((m) => m.id === selectedModelId);
  const slotLookupId =
    selectedMeta?.parent ?? selectedMeta?.profile_of ?? selectedMeta?.alias_of ?? selectedModelId;
  const activeSlot = routerModels?.find((m) => m.id === slotLookupId);
  const activeState =
    activeSlot?.state ?? selectedMeta?.state ?? (childStatus ? childStatus.status.phase : 'ready');
  const activeMode = activeSlot?.mode ?? selectedMeta?.mode ?? childStatus?.mode;

  const modelChoices = (() => {
    if (routerModels && routerModels.length > 0) {
      const base = routerModels.map((m) => ({
        id: m.id,
        state: m.state,
        mode: m.mode,
        pinned: m.pinned,
      }));
      const seen = new Set(base.map((c) => c.id));
      for (const m of models) {
        if (!seen.has(m.id)) {
          seen.add(m.id);
          base.push({
            id: m.id,
            state: m.state ?? (m.loaded ? 'ready' : 'unloaded'),
            mode: m.mode,
            pinned: m.pinned ?? false,
          });
        }
      }
      return base;
    }
    return models.map((m) => ({
      id: m.id,
      state: m.state ?? (m.loaded ? 'ready' : 'unloaded'),
      mode: m.mode,
      pinned: m.pinned ?? false,
    }));
  })();

  return (
    <header className="flex h-[44px] shrink-0 items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-sidebar)] px-3">
      {/* Left: Brand & Active Model Pill */}
      <div className="flex min-w-0 items-center gap-2">
        <Button
          variant="ghost"
          size="xs"
          aria-label="Toggle sidebar"
          title="Toggle sidebar (⌘\)"
          onClick={toggleSidebar}
        >
          <PanelLeft className="h-3.5 w-3.5" />
        </Button>

        <div className="flex items-center gap-1.5 select-none">
          <span className="text-[13px] font-bold text-[var(--accent-primary)]">◆</span>
          <span className="text-[13.5px] font-semibold tracking-tight text-[var(--text-primary)]">
            Cinder
          </span>
        </div>

        <span className="text-[var(--border-strong)]">/</span>

        <Popover.Root>
          <Popover.Trigger asChild>
            <button
              type="button"
              data-testid="model-pill"
              className="inline-flex max-w-[240px] cursor-pointer items-center gap-1.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-[12px] font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-hover)]"
            >
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  connectionState === 'connected'
                    ? isResidentState(activeState)
                      ? 'bg-[var(--status-green)]'
                      : 'bg-[var(--status-amber)]'
                    : 'bg-[var(--status-red)]'
                }`}
              />
              <span className="truncate">{selectedModelId ?? 'No model'}</span>
              {activeMode && (
                <span className="hidden text-[10.5px] text-[var(--text-muted)] sm:inline">
                  {activeMode}
                </span>
              )}
              <ChevronDown className="h-3 w-3 shrink-0 text-[var(--text-muted)]" />
            </button>
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Content
              align="start"
              sideOffset={6}
              className="z-50 w-72 rounded-[10px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-1.5 shadow-[var(--shadow-popover)]"
            >
              <div className="px-2 py-1 text-[10.5px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
                Active Model
              </div>
              <div className="max-h-64 space-y-0.5 overflow-y-auto">
                {modelChoices.length === 0 ? (
                  <div className="px-2 py-2 text-[12px] text-[var(--text-muted)]">
                    No models reported
                  </div>
                ) : (
                  modelChoices.map((choice) => (
                    <button
                      key={choice.id}
                      type="button"
                      onClick={() => setSelectedModelId(choice.id, transport)}
                      className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-[7px] px-2 py-1.5 text-left text-[12px] transition-colors ${
                        choice.id === selectedModelId
                          ? 'bg-[var(--accent-soft)] text-[var(--text-primary)]'
                          : 'hover:bg-[var(--bg-hover)] text-[var(--text-primary)]'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="truncate font-medium">{choice.id}</div>
                        {choice.mode && (
                          <div className="text-[10.5px] text-[var(--text-muted)]">
                            {choice.mode}
                            {choice.pinned ? ' · pinned' : ''}
                          </div>
                        )}
                      </div>
                      <Badge tone={stateTone(choice.state)}>{choice.state}</Badge>
                    </button>
                  ))
                )}
              </div>
            </Popover.Content>
          </Popover.Portal>
        </Popover.Root>
      </div>

      {/* Center: Contextual Chat | Logprobs | Raw segmented control */}
      <div className="flex items-center">
        {activeWorkspace === 'chat' && (
          <SegmentedControl
            ariaLabel="Chat view mode"
            options={VIEW_MODES}
            value={chatViewMode}
            onChange={setChatViewMode}
          />
        )}
      </div>

      {/* Right: Verbose Logging Badge, Palette, Inspector, Theme */}
      <div className="flex items-center gap-1.5">
        {verboseCaptureActive && (
          <button
            type="button"
            data-testid="verbose-logging-badge"
            onClick={() => {
              setMonitorTab('logs');
              setActiveWorkspace('monitor');
            }}
            title={
              logging?.full_logging
                ? 'Full verbose logging active: untruncated prompt inputs and model outputs are being recorded. Click to review or disable.'
                : 'Prompt logging active: full prompt inputs are being recorded. Click to review or disable.'
            }
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-bold tracking-wide transition-opacity hover:opacity-90 ${
              logging?.full_logging
                ? 'border-[var(--status-red)]/50 bg-[var(--status-red-bg)] text-[var(--status-red)]'
                : 'border-[var(--status-amber)]/50 bg-[var(--status-amber-bg)] text-[var(--status-amber)]'
            }`}
          >
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span>{logging?.full_logging ? 'FULL LOGGING' : 'LOGGING PROMPTS'}</span>
          </button>
        )}

        <Button
          variant="secondary"
          size="xs"
          onClick={() => setCommandPaletteOpen(true)}
          aria-label="Open command palette"
          title="Command Palette (⌘K)"
        >
          <Command className="h-3 w-3 text-[var(--text-muted)]" />
          <span className="font-mono text-[11px]">⌘K</span>
        </Button>

        {activeWorkspace === 'chat' && (
          <Button
            variant={inspectorOpen ? 'primary' : 'secondary'}
            size="xs"
            onClick={toggleInspector}
            aria-label="Toggle Inspector"
            aria-pressed={inspectorOpen}
          >
            <PanelRight className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Inspector</span>
          </Button>
        )}

        <Button
          variant="ghost"
          size="xs"
          onClick={toggleTheme}
          aria-label="Toggle theme"
          title={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}
        >
          {theme === 'light' ? (
            <Moon className="h-3.5 w-3.5" />
          ) : (
            <Sun className="h-3.5 w-3.5" />
          )}
        </Button>
      </div>
    </header>
  );
}
