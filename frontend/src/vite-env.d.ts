/// <reference types="vite/client" />

export interface ElectronBackendConfig {
  backendUrl: string;
  wsUrl: string;
  ownedBackend: boolean;
}

export interface BackendHealthResult {
  healthy: boolean;
  backendUrl: string;
  ownedBackend: boolean;
  lastError: string | null;
}

declare global {
  interface Window {
    staincy?: {
      getConfig: () => Promise<ElectronBackendConfig>;
      checkBackend: () => Promise<BackendHealthResult>;
      startBackend: () => Promise<{ ok: boolean; error: string | null }>;
      windowMinimize: () => Promise<void>;
      windowClose: () => Promise<void>;
      toggleAlwaysOnTop: (value?: boolean) => Promise<boolean>;
      getAlwaysOnTop: () => Promise<boolean>;
    };
  }
}

export {};
