import { useEffect } from 'react';
import { AppShell } from './shell/AppShell';
import { useChatStore } from './stores/chat';
import { getTransport } from './stores/runtime';
import { useTelemetryStore } from './stores/telemetry';
import { useUiStore } from './stores/ui';
import { ChatWorkspace } from './workspaces/chat/ChatWorkspace';
import { ModelsWorkspace } from './workspaces/models/ModelsWorkspace';
import { MonitorWorkspace } from './workspaces/monitor/MonitorWorkspace';

export default function App() {
  const activeWorkspace = useUiStore((s) => s.activeWorkspace);
  const transport = getTransport();

  useEffect(() => {
    useUiStore.getState().hydratePreferences();
    void useChatStore.getState().initFromStorage();
    return useTelemetryStore.getState().startPolling(transport);
  }, [transport]);

  return (
    <AppShell transport={transport}>
      {activeWorkspace === 'chat' && <ChatWorkspace transport={transport} />}
      {activeWorkspace === 'monitor' && <MonitorWorkspace transport={transport} />}
      {activeWorkspace === 'models' && <ModelsWorkspace transport={transport} />}
    </AppShell>
  );
}
