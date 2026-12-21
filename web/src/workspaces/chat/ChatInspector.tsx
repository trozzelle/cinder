import * as Switch from '@radix-ui/react-switch';
import { Badge } from '../../design-system/Badge';
import type { StructuredOutputMode } from '../../storage/types';
import { useChatStore } from '../../stores/chat';
import { useTelemetryStore } from '../../stores/telemetry';
import { useUiStore } from '../../stores/ui';

function isValidJsonSchema(raw: string): boolean {
  try {
    const v = JSON.parse(raw) as unknown;
    return typeof v === 'object' && v !== null && !Array.isArray(v);
  } catch {
    return false;
  }
}

export function ChatInspector() {
  const inspectorOpen = useUiStore((s) => s.inspectorOpen);
  const systemPrompt = useChatStore((s) => s.systemPrompt);
  const sampler = useChatStore((s) => s.sampler);
  const setSystemPrompt = useChatStore((s) => s.setSystemPrompt);
  const updateSampler = useChatStore((s) => s.updateSampler);

  const loras = useTelemetryStore((s) => s.loras);
  const childStatus = useTelemetryStore((s) => s.childStatus);

  if (!inspectorOpen) return null;

  const jsonSchemaOk = isValidJsonSchema(sampler.jsonSchemaText);
  const gbnfOk = sampler.gbnfText.trim().length > 0 && sampler.gbnfText.includes('::=');

  const kvUsed = childStatus?.kv_pool.used_blocks ?? 0;
  const kvTotal = childStatus?.kv_pool.total_blocks ?? 0;
  const prefixHits = childStatus?.prefix_cache.hits ?? 0;
  const specActive = childStatus?.batch.spec_mode_active ?? false;

  return (
    <aside
      data-testid="chat-inspector"
      className="flex w-[288px] shrink-0 flex-col gap-4 overflow-y-auto border-l border-[var(--border-hairline)] bg-[var(--bg-sidebar)] p-3.5 text-[12px]"
    >
      <div>
        <h3 className="mb-1.5 text-[11px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
          System Prompt
        </h3>
        <textarea
          rows={3}
          value={systemPrompt}
          onChange={(e) => setSystemPrompt(e.target.value)}
          placeholder="Optional system instruction…"
          className="w-full rounded-[8px] border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2 text-[12px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
        />
      </div>

      {/* Sampling Controls */}
      <div className="space-y-2.5">
        <h3 className="text-[11px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
          Sampling
        </h3>

        <label className="block space-y-1">
          <div className="flex justify-between">
            <span className="text-[var(--text-secondary)]">Temperature</span>
            <span className="font-mono tabular-nums">{sampler.temperature.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={2}
            step={0.05}
            value={sampler.temperature}
            onChange={(e) => updateSampler({ temperature: Number(e.target.value) })}
            className="w-full accent-[var(--accent-primary)]"
          />
        </label>

        <label className="block space-y-1">
          <div className="flex justify-between">
            <span className="text-[var(--text-secondary)]">Top-P</span>
            <span className="font-mono tabular-nums">{sampler.topP.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.05}
            max={1}
            step={0.05}
            value={sampler.topP}
            onChange={(e) => updateSampler({ topP: Number(e.target.value) })}
            className="w-full accent-[var(--accent-primary)]"
          />
        </label>

        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-1">
            <span className="text-[11px] text-[var(--text-secondary)]">Top-K</span>
            <input
              type="number"
              min={0}
              max={500}
              value={sampler.topK}
              onChange={(e) => updateSampler({ topK: Number(e.target.value) })}
              className="w-full rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-[12px] tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-[var(--text-secondary)]">Min-P</span>
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={sampler.minP}
              onChange={(e) => updateSampler({ minP: Number(e.target.value) })}
              className="w-full rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-[12px] tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-[var(--text-secondary)]">Repeat Penalty</span>
            <input
              type="number"
              min={0.8}
              max={2}
              step={0.01}
              value={sampler.repeatPenalty}
              onChange={(e) => updateSampler({ repeatPenalty: Number(e.target.value) })}
              className="w-full rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-[12px] tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-[var(--text-secondary)]">Max Tokens</span>
            <input
              type="number"
              min={1}
              max={32768}
              value={sampler.maxTokens}
              onChange={(e) => updateSampler({ maxTokens: Number(e.target.value) })}
              className="w-full rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-[12px] tabular-nums"
            />
          </label>
        </div>

        <label className="block space-y-1">
          <span className="text-[11px] text-[var(--text-secondary)]">Seed (blank = random)</span>
          <input
            type="number"
            value={sampler.seed ?? ''}
            onChange={(e) =>
              updateSampler({
                seed: e.target.value === '' ? null : Number(e.target.value),
              })
            }
            placeholder="Random"
            className="w-full rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-[12px] tabular-nums"
          />
        </label>
      </div>

      {/* Thinking & Logprobs */}
      <div className="space-y-2.5 border-t border-[var(--border-hairline)] pt-3">
        <div className="flex items-center justify-between">
          <span className="font-medium text-[var(--text-primary)]">Thinking Budget</span>
          <Switch.Root
            checked={sampler.thinkingEnabled}
            onCheckedChange={(checked) => updateSampler({ thinkingEnabled: checked })}
            aria-label="Enable thinking"
            className="relative h-5 w-9 cursor-pointer rounded-full bg-[var(--border-strong)] transition-colors data-[state=checked]:bg-[var(--accent-primary)]"
          >
            <Switch.Thumb className="block h-4 w-4 translate-x-0.5 rounded-full bg-white transition-transform data-[state=checked]:translate-x-4.5" />
          </Switch.Root>
        </div>
        {sampler.thinkingEnabled && (
          <input
            type="number"
            min={0}
            max={16384}
            step={128}
            value={sampler.thinkingBudgetTokens}
            onChange={(e) => updateSampler({ thinkingBudgetTokens: Number(e.target.value) })}
            aria-label="Thinking budget tokens"
            className="w-full rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-[12px] tabular-nums"
          />
        )}

        <div className="flex items-center justify-between">
          <span className="font-medium text-[var(--text-primary)]">Capture Logprobs</span>
          <Switch.Root
            checked={sampler.logprobsEnabled}
            onCheckedChange={(checked) => updateSampler({ logprobsEnabled: checked })}
            aria-label="Capture logprobs"
            className="relative h-5 w-9 cursor-pointer rounded-full bg-[var(--border-strong)] transition-colors data-[state=checked]:bg-[var(--accent-primary)]"
          >
            <Switch.Thumb className="block h-4 w-4 translate-x-0.5 rounded-full bg-white transition-transform data-[state=checked]:translate-x-4.5" />
          </Switch.Root>
        </div>
      </div>

      {/* Runtime LoRA */}
      <div className="space-y-1.5 border-t border-[var(--border-hairline)] pt-3">
        <label className="block space-y-1">
          <span className="text-[11px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
            Runtime LoRA
          </span>
          <select
            value={sampler.selectedLora ?? ''}
            onChange={(e) => updateSampler({ selectedLora: e.target.value || null })}
            className="w-full rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1.5 text-[12px] text-[var(--text-primary)]"
          >
            <option value="">None (base weights)</option>
            {loras
              .filter((l) => !l.draining)
              .map((l) => (
                <option key={l.name} value={l.name}>
                  {l.name} (r≤{l.rank_max})
                </option>
              ))}
          </select>
        </label>
      </div>

      {/* Structured Output */}
      <div className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
            Structured Output
          </span>
          {sampler.structuredMode === 'json_schema' && (
            <Badge tone={jsonSchemaOk ? 'green' : 'red'}>
              {jsonSchemaOk ? 'Valid JSON' : 'Invalid JSON'}
            </Badge>
          )}
          {sampler.structuredMode === 'gbnf' && (
            <Badge tone={gbnfOk ? 'green' : 'amber'}>
              {gbnfOk ? 'GBNF Ready' : 'Need ::= rule'}
            </Badge>
          )}
        </div>

        <div className="grid grid-cols-3 gap-1 rounded-[7px] bg-[var(--bg-subtle)] p-0.5">
          {(
            [
              ['off', 'Off'],
              ['json_schema', 'JSON Schema'],
              ['gbnf', 'GBNF'],
            ] as Array<[StructuredOutputMode, string]>
          ).map(([mode, label]) => (
            <button
              key={mode}
              type="button"
              onClick={() => updateSampler({ structuredMode: mode })}
              className={`cursor-pointer rounded-[5px] px-1.5 py-1 text-[11px] font-medium ${
                sampler.structuredMode === mode
                  ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-2xs'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {sampler.structuredMode === 'json_schema' && (
          <textarea
            rows={5}
            value={sampler.jsonSchemaText}
            onChange={(e) => updateSampler({ jsonSchemaText: e.target.value })}
            className="w-full rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2 font-mono text-[11px] text-[var(--text-primary)] focus:outline-none"
          />
        )}

        {sampler.structuredMode === 'gbnf' && (
          <textarea
            rows={5}
            value={sampler.gbnfText}
            onChange={(e) => updateSampler({ gbnfText: e.target.value })}
            className="w-full rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2 font-mono text-[11px] text-[var(--text-primary)] focus:outline-none"
          />
        )}
      </div>

      {/* Live Engine KV / Prefix / Spec Stats */}
      <div className="space-y-1.5 border-t border-[var(--border-hairline)] pt-3">
        <span className="text-[11px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
          Live Engine State
        </span>
        <div className="grid grid-cols-2 gap-1.5 text-[11px]">
          <div className="rounded-[6px] bg-[var(--bg-surface)] px-2 py-1.5">
            <div className="text-[var(--text-muted)]">KV Blocks</div>
            <div className="font-mono font-medium tabular-nums">
              {kvUsed} / {kvTotal}
            </div>
          </div>
          <div className="rounded-[6px] bg-[var(--bg-surface)] px-2 py-1.5">
            <div className="text-[var(--text-muted)]">Prefix Hits</div>
            <div className="font-mono font-medium tabular-nums">{prefixHits}</div>
          </div>
        </div>
        <div className="flex items-center justify-between rounded-[6px] bg-[var(--bg-surface)] px-2 py-1.5 text-[11px]">
          <span className="text-[var(--text-muted)]">Speculative Decode</span>
          <Badge tone={specActive ? 'green' : 'neutral'}>
            {specActive ? 'Active' : 'Standard'}
          </Badge>
        </div>
      </div>
    </aside>
  );
}
