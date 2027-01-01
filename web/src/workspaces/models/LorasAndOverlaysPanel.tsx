import { Plus, Trash2 } from 'lucide-react';
import { useState, type FormEvent } from 'react';
import { Badge } from '../../design-system/Badge';
import { Button } from '../../design-system/Button';
import { Card } from '../../design-system/Card';
import { ConfirmDialog } from '../../design-system/ConfirmDialog';
import { formatBytes } from '../../lib/format';
import { useTelemetryStore } from '../../stores/telemetry';
import { useUiStore } from '../../stores/ui';
import type { CinderTransport } from '../../transport/types';

export interface LorasAndOverlaysPanelProps {
  transport: CinderTransport;
}

export function LorasAndOverlaysPanel({ transport }: LorasAndOverlaysPanelProps) {
  const serverMode = useTelemetryStore((s) => s.serverMode);
  const loras = useTelemetryStore((s) => s.loras);
  const models = useTelemetryStore((s) => s.models);
  const pollOnce = useTelemetryStore((s) => s.pollOnce);
  const pushToast = useUiStore((s) => s.pushToast);

  const [overlayName, setOverlayName] = useState('');
  const [baseModel, setBaseModel] = useState<string | null>(null);
  const [systemPrompt, setSystemPrompt] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState('');
  const [confirmOpen, setConfirmOpen] = useState(false);

  const removableModels = models.filter((m) => !m.lora && !m.profile_of);
  const effectiveBaseModel = baseModel ?? models[0]?.id ?? '';
  const validDeleteTarget = removableModels.some((m) => m.id === deleteTarget) ? deleteTarget : '';

  async function handleCreateOverlay(e: FormEvent) {
    e.preventDefault();
    const name = overlayName.trim();
    const from = effectiveBaseModel.trim();
    if (!name || !from) return;

    setSubmitting(true);
    try {
      const res = await transport.createOllamaModel({
        model: name,
        from,
        system: systemPrompt.trim() || undefined,
      });
      pushToast(res.summary, 'success');
      setOverlayName('');
      setSystemPrompt('');
      await pollOnce(transport);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Failed to create overlay', 'error');
    } finally {
      setSubmitting(false);
    }
  }

  async function confirmDelete() {
    if (!validDeleteTarget) return;
    setSubmitting(true);
    try {
      const res = await transport.deleteOllamaModel(validDeleteTarget);
      pushToast(res.summary, 'success');
      setConfirmOpen(false);
      setDeleteTarget('');
      await pollOnce(transport);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Failed to delete model', 'error');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      {/* Runtime LoRAs */}
      <Card
        title="Runtime LoRA Adapters"
        subtitle={serverMode === 'router' ? 'Synthesized from /v1/models' : '/v1/loras'}
      >
        {loras.length === 0 ? (
          <div className="text-[12px] text-[var(--text-muted)]">
            No runtime LoRA adapters loaded on the active model.
          </div>
        ) : (
          <div className="space-y-2">
            {loras.map((l) => (
              <div
                key={l.name}
                className="flex items-center justify-between gap-2 rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 px-3 py-2 text-[12px]"
              >
                <div className="min-w-0">
                  <div className="truncate font-medium text-[var(--text-primary)]">{l.name}</div>
                  <div className="font-mono text-[11px] text-[var(--text-muted)]">
                    {l.format}
                    {l.rank_max > 0 ? ` · rank≤${l.rank_max}` : ''}
                    {l.memory_bytes > 0 ? ` · ${formatBytes(l.memory_bytes)}` : ''}
                  </div>
                </div>
                <Badge tone={l.draining ? 'amber' : l.default_active ? 'green' : 'neutral'}>
                  {l.draining ? 'Draining' : l.default_active ? 'Default' : `scale ${l.default_scale}`}
                </Badge>
              </div>
            ))}
          </div>
        )}
      </Card>

      {/* Ollama Custom Overlays */}
      <Card title="Custom Model Overlays" subtitle="POST /api/create & DELETE /api/delete">
        {serverMode !== 'router' ? (
          <div className="text-[12px] text-[var(--text-muted)]">
            Custom overlay creation and deletion require{' '}
            <code className="rounded bg-[var(--bg-subtle)] px-1 py-0.5 font-mono text-[11px] text-[var(--text-primary)]">
              cinder serve --router
            </code>
            .
          </div>
        ) : (
          <form onSubmit={(e) => void handleCreateOverlay(e)} className="space-y-2.5">
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <input
                type="text"
                value={overlayName}
                onChange={(e) => setOverlayName(e.target.value)}
                placeholder="Overlay name (e.g. coder-strict)"
                className="rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[12px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
              />
              <input
                type="text"
                value={effectiveBaseModel}
                onChange={(e) => setBaseModel(e.target.value)}
                placeholder="Base model ID"
                aria-label="Base model ID"
                className="rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[12px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
              />
            </div>
            <input
              type="text"
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              placeholder="Optional system prompt override"
              className="w-full rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[12px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Button
                type="submit"
                variant="secondary"
                size="sm"
                disabled={submitting || !overlayName.trim() || !effectiveBaseModel.trim()}
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Create Overlay</span>
              </Button>
              {removableModels.length > 0 && (
                <div className="flex items-center gap-1.5">
                  <select
                    aria-label="Select model or overlay to delete"
                    value={validDeleteTarget}
                    onChange={(e) => setDeleteTarget(e.target.value)}
                    className="h-7 max-w-[190px] rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 text-[11.5px] text-[var(--text-primary)]"
                  >
                    <option value="">Select target to delete…</option>
                    {removableModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.custom_from ? `${m.id} (overlay of ${m.custom_from})` : m.id}
                      </option>
                    ))}
                  </select>
                  <Button
                    type="button"
                    variant="ghost"
                    size="xs"
                    disabled={!validDeleteTarget || submitting}
                    onClick={() => setConfirmOpen(true)}
                  >
                    <Trash2 className="h-3 w-3 text-[var(--status-red)]" />
                    <span>Delete</span>
                  </Button>
                </div>
              )}
            </div>
          </form>
        )}
      </Card>

      <ConfirmDialog
        open={confirmOpen && Boolean(validDeleteTarget)}
        onOpenChange={(open) => {
          setConfirmOpen(open);
        }}
        title={`Delete ${validDeleteTarget}?`}
        description={`Removes ${validDeleteTarget} via DELETE /api/delete.`}
        confirmLabel="Delete"
        danger
        busy={submitting}
        onConfirm={confirmDelete}
      />
    </div>
  );
}
