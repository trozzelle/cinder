import type { CinderTransport } from '../../transport/types';
import { ChatInspector } from './ChatInspector';
import { Composer } from './Composer';
import { MessageStream } from './MessageStream';

export interface ChatWorkspaceProps {
  transport: CinderTransport;
}

export function ChatWorkspace({ transport }: ChatWorkspaceProps) {
  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <MessageStream transport={transport} />
        <Composer transport={transport} />
      </div>
      <ChatInspector />
    </div>
  );
}
