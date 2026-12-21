import { useEffect, useRef, useState } from 'react';

export interface SparklineCanvasProps {
  values: readonly number[];
  color?: string;
  height?: number;
  maxValue?: number;
  unit?: string;
  label?: string;
}

export function SparklineCanvas({
  values,
  color = '#ea580c',
  height = 68,
  maxValue,
  unit = '',
  label,
}: SparklineCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [resizeTick, setResizeTick] = useState(0);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      setResizeTick((n) => n + 1);
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext('2d');
    } catch {
      return;
    }
    if (!ctx) return;

    const width = canvas.clientWidth || 260;
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    canvas.width = Math.max(1, Math.floor(width * dpr));
    canvas.height = Math.max(1, Math.floor(height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const padX = 2;
    const padY = 6;
    const plotW = Math.max(1, width - padX * 2);
    const plotH = Math.max(1, height - padY * 2);

    // Subtle baseline grid
    ctx.strokeStyle = 'rgba(128, 128, 128, 0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, padY + plotH * 0.5);
    ctx.lineTo(padX + plotW, padY + plotH * 0.5);
    ctx.moveTo(padX, padY + plotH);
    ctx.lineTo(padX + plotW, padY + plotH);
    ctx.stroke();

    if (values.length === 0) return;

    const ceiling = Math.max(
      1e-3,
      maxValue ?? Math.max(...values, 1) * 1.15
    );
    const n = values.length;
    const stepX = n > 1 ? plotW / Math.max(1, 59) : plotW;
    const startX = padX + Math.max(0, 60 - n) * stepX;

    ctx.beginPath();
    values.forEach((v, idx) => {
      const clamped = Math.max(0, Math.min(ceiling, v));
      const x = n > 1 ? startX + idx * stepX : padX + plotW;
      const y = padY + plotH - (clamped / ceiling) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.75;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();

    // Soft area fill
    const lastX = n > 1 ? startX + (n - 1) * stepX : padX + plotW;
    ctx.lineTo(lastX, padY + plotH);
    ctx.lineTo(n > 1 ? startX : padX, padY + plotH);
    ctx.closePath();
    ctx.globalAlpha = 0.12;
    ctx.fillStyle = color;
    ctx.fill();
    ctx.globalAlpha = 1;
  }, [values, color, height, maxValue, resizeTick]);

  const latest = values.length > 0 ? values[values.length - 1] : undefined;

  return (
    <div className="w-full">
      {label && (
        <div className="mb-1 flex items-baseline justify-between text-[11px]">
          <span className="text-[var(--text-secondary)]">{label}</span>
          <span className="font-mono font-medium text-[var(--text-primary)] tabular-nums">
            {latest !== undefined ? `${latest >= 100 ? latest.toFixed(0) : latest.toFixed(1)}${unit}` : '—'}
          </span>
        </div>
      )}
      <canvas
        ref={canvasRef}
        style={{ height: `${height}px` }}
        className="block w-full"
        aria-label={label ?? 'Telemetry chart'}
      />
    </div>
  );
}
