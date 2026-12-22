import { createBrowserStorageAdapter } from '../storage/browser';
import type { StorageAdapter } from '../storage/types';
import { HttpCinderTransport } from '../transport/http';
import type { CinderTransport } from '../transport/types';
import { useAuthStore } from '../stores/auth';

let currentStorage: StorageAdapter | null = null;
let currentTransport: CinderTransport | null = null;

export function getStorage(): StorageAdapter {
  if (!currentStorage) {
    currentStorage = createBrowserStorageAdapter();
  }
  return currentStorage;
}

export function setStorage(storage: StorageAdapter): void {
  currentStorage = storage;
}

export function getTransport(): CinderTransport {
  if (!currentTransport) {
    currentTransport = new HttpCinderTransport({
      getApiKey: () => useAuthStore.getState().apiKey,
    });
  }
  return currentTransport;
}

export function setTransport(transport: CinderTransport): void {
  currentTransport = transport;
}
