import { describe, expect, it } from 'vitest';
import { createBrowserStorageAdapter, DEFAULT_UI_PREFERENCES } from '../src/storage/browser';
import type { Thread } from '../src/storage/types';

function makeSampleThread(id: string): Thread {
  return {
    id,
    title: 'Test Thread',
    modelId: 'qwen3-32b-q4',
    createdAt: 1000,
    updatedAt: 2000,
    rootNodeIds: ['n1'],
    activeLeafId: 'n2',
    nodes: {
      n1: {
        id: 'n1',
        parentId: null,
        childrenIds: ['n2'],
        role: 'user',
        content: 'Hello Cinder',
        reasoningContent: '',
        toolCalls: [],
        createdAt: 1000,
      },
      n2: {
        id: 'n2',
        parentId: 'n1',
        childrenIds: [],
        role: 'assistant',
        content: 'Hi there!',
        reasoningContent: 'greeting',
        toolCalls: [],
        createdAt: 1500,
      },
    },
  };
}

describe('BrowserStorageAdapter', () => {
  it('persists, lists, updates, and deletes conversation trees cleanly', async () => {
    const storage = createBrowserStorageAdapter();
    const thread = makeSampleThread('t-1');
    await storage.saveThread(thread);

    const listed = await storage.listThreads();
    expect(listed.map((t) => t.id)).toEqual(['t-1']);

    const loaded = await storage.getThread('t-1');
    expect(loaded).toEqual(thread);

    const updated = { ...thread, title: 'Renamed Thread', updatedAt: 3000 };
    await storage.saveThread(updated);
    expect((await storage.getThread('t-1'))?.title).toBe('Renamed Thread');

    await storage.deleteThread('t-1');
    expect(await storage.getThread('t-1')).toBeNull();
    expect(await storage.listThreads()).toEqual([]);
  });

  it('persists and loads UI preferences round-trip', () => {
    const storage = createBrowserStorageAdapter();
    const prefs = {
      ...DEFAULT_UI_PREFERENCES,
      theme: 'dark' as const,
      inspectorOpen: true,
      pollIntervalMs: 2000,
    };
    storage.savePreferences(prefs);
    expect(storage.loadPreferences()).toEqual(prefs);
  });
});
