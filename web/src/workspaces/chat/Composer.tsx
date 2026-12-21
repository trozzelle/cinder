import { Paperclip, Send, Square, X } from 'lucide-react';
import { useRef, useState, type ChangeEvent, type DragEvent, type KeyboardEvent } from 'react';
import { Button } from '../../design-system/Button';
import type { Attachment, AttachmentKind } from '../../storage/types';
import { useChatStore } from '../../stores/chat';
import { useTelemetryStore } from '../../stores/telemetry';
import { useUiStore } from '../../stores/ui';
import type { CinderTransport } from '../../transport/types';

export interface ComposerProps {
  transport: CinderTransport;
}

function classifyAttachment(mime: string, name: string): AttachmentKind | null {
  const lower = name.toLowerCase();
  if (mime.startsWith('image/') || /\.(png|jpe?g|webp|gif)$/.test(lower)) return 'image';
  if (mime === 'application/pdf' || lower.endsWith('.pdf')) return 'pdf';
  if (mime.startsWith('audio/') || /\.(wav|mp3|flac|m4a|ogg)$/.test(lower)) return 'audio';
  return null;
}

function readAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(reader.error ?? new Error('Failed to read file'));
    reader.readAsDataURL(file);
  });
}

export function Composer({ transport }: ComposerProps) {
  const draftText = useChatStore((s) => s.draftText);
  const pendingAttachments = useChatStore((s) => s.pendingAttachments);
  const streamingActive = useChatStore((s) => s.streaming.active);
  const setDraftText = useChatStore((s) => s.setDraftText);
  const addPendingAttachment = useChatStore((s) => s.addPendingAttachment);
  const removePendingAttachment = useChatStore((s) => s.removePendingAttachment);
  const sendPrompt = useChatStore((s) => s.sendPrompt);
  const stopStreaming = useChatStore((s) => s.stopStreaming);

  const childStatus = useTelemetryStore((s) => s.childStatus);
  const models = useTelemetryStore((s) => s.models);
  const selectedModelId = useTelemetryStore((s) => s.selectedModelId);
  const pushToast = useUiStore((s) => s.pushToast);

  const activeModelMeta = models.find((m) => m.id === selectedModelId);
  const supportsVision = Boolean(childStatus?.vision || activeModelMeta?.vision);
  const supportsAudio = Boolean(
    childStatus?.audio || childStatus?.audio_vlm || activeModelMeta?.audio || activeModelMeta?.audio_vlm
  );
  const supportsAttachments = supportsVision || supportsAudio;

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const acceptList = [
    ...(supportsVision ? ['image/*', 'application/pdf'] : []),
    ...(supportsAudio ? ['audio/*'] : []),
  ].join(',');

  async function ingestFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    for (const file of Array.from(files)) {
      const kind = classifyAttachment(file.type, file.name);
      if (!kind) {
        pushToast(`Unsupported file type: ${file.name}`, 'warning');
        continue;
      }
      if ((kind === 'image' || kind === 'pdf') && !supportsVision) {
        pushToast('Active model does not report vision/PDF capability', 'warning');
        continue;
      }
      if (kind === 'audio' && !supportsAudio) {
        pushToast('Active model does not report audio capability', 'warning');
        continue;
      }
      const dataUrl = await readAsDataUrl(file);
      const att: Attachment = {
        id: `att-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        kind,
        name: file.name,
        mimeType: file.type || 'application/octet-stream',
        sizeBytes: file.size,
        dataUrl,
      };
      addPendingAttachment(att);
    }
  }

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    void ingestFiles(e.target.files);
    e.target.value = '';
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    if (!supportsAttachments) return;
    void ingestFiles(e.dataTransfer.files);
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!streamingActive && (draftText.trim() || pendingAttachments.length > 0)) {
        void sendPrompt(draftText, pendingAttachments, transport);
      }
    }
  }

  return (
    <div className="shrink-0 border-t border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-4 py-3">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (supportsAttachments) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`mx-auto max-w-3xl rounded-[12px] border bg-[var(--bg-surface)] p-2.5 transition-colors ${
          dragging
            ? 'border-[var(--accent-primary)] bg-[var(--accent-soft)]/30'
            : 'border-[var(--border-strong)]'
        }`}
      >
        {pendingAttachments.length > 0 && (
          <div className="mb-2 flex flex-wrap gap-1.5">
            {pendingAttachments.map((att) => (
              <span
                key={att.id}
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-0.5 text-[11px] text-[var(--text-primary)]"
              >
                <span className="font-mono uppercase text-[var(--text-muted)]">{att.kind}</span>
                <span className="max-w-[140px] truncate">{att.name}</span>
                <button
                  type="button"
                  aria-label={`Remove ${att.name}`}
                  onClick={() => removePendingAttachment(att.id)}
                  className="cursor-pointer text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            ))}
          </div>
        )}

        <textarea
          rows={2}
          value={draftText}
          onChange={(e) => setDraftText(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Message Cinder… (Enter to send, Shift+Enter for newline)"
          className="max-h-44 w-full resize-none bg-transparent px-1 py-0.5 text-[13.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
        />

        <div className="mt-1.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept={acceptList}
              onChange={handleFileChange}
              className="hidden"
            />
            <Button
              variant="ghost"
              size="xs"
              disabled={!supportsAttachments}
              aria-label="Attach media"
              title={
                supportsAttachments
                  ? 'Attach image, PDF, or audio'
                  : 'Active model has no multimodal attachment capability'
              }
              onClick={() => fileInputRef.current?.click()}
            >
              <Paperclip className="h-3.5 w-3.5" />
              <span>Attach</span>
            </Button>
          </div>

          {streamingActive ? (
            <Button variant="danger" size="sm" onClick={stopStreaming}>
              <Square className="h-3 w-3 fill-current" />
              <span>Stop</span>
            </Button>
          ) : (
            <Button
              variant="primary"
              size="sm"
              disabled={!draftText.trim() && pendingAttachments.length === 0}
              onClick={() => void sendPrompt(draftText, pendingAttachments, transport)}
            >
              <Send className="h-3 w-3" />
              <span>Send</span>
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
