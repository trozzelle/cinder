import { Card } from '../../design-system/Card';
import { SparklineCanvas } from '../../design-system/SparklineCanvas';
import { useTelemetryStore } from '../../stores/telemetry';

export function LiveChartsGrid() {
  const decodeHistory = useTelemetryStore((s) => s.decodeHistory);
  const promptHistory = useTelemetryStore((s) => s.promptHistory);
  const umaHistory = useTelemetryStore((s) => s.umaHistory);
  const tempHistory = useTelemetryStore((s) => s.tempHistory);

  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <Card>
        <SparklineCanvas
          label="Decode Throughput"
          values={decodeHistory}
          color="#ea580c"
          unit=" tok/s"
        />
      </Card>
      <Card>
        <SparklineCanvas
          label="Prompt Throughput"
          values={promptHistory}
          color="#0f766e"
          unit=" tok/s"
        />
      </Card>
      <Card>
        <SparklineCanvas
          label="UMA Pressure"
          values={umaHistory}
          color="#2563eb"
          maxValue={100}
          unit="%"
        />
      </Card>
      <Card>
        <SparklineCanvas
          label="R9700 Temperature"
          values={tempHistory}
          color="#dc2626"
          maxValue={100}
          unit=" °C"
        />
      </Card>
    </div>
  );
}
