import { contextBridge, ipcRenderer } from "electron";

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

contextBridge.exposeInMainWorld("staincy", {
  getConfig: (): Promise<ElectronBackendConfig> => ipcRenderer.invoke("staincy:getConfig"),
  checkBackend: (): Promise<BackendHealthResult> => ipcRenderer.invoke("staincy:checkBackend"),
  startBackend: (): Promise<{ ok: boolean; error: string | null }> =>
    ipcRenderer.invoke("staincy:startBackend"),
  windowMinimize: (): Promise<void> => ipcRenderer.invoke("staincy:windowMinimize"),
  windowClose: (): Promise<void> => ipcRenderer.invoke("staincy:windowClose"),
  toggleAlwaysOnTop: (value?: boolean): Promise<boolean> =>
    ipcRenderer.invoke("staincy:toggleAlwaysOnTop", value),
  getAlwaysOnTop: (): Promise<boolean> => ipcRenderer.invoke("staincy:getAlwaysOnTop"),
});
