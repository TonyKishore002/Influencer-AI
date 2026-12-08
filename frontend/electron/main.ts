import { app, BrowserWindow, ipcMain, net, protocol, session } from "electron";
import { ChildProcess, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { pathToFileURL } from "node:url";

protocol.registerSchemesAsPrivileged([
  {
    scheme: "app",
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      corsEnabled: true,
    },
  },
]);

const DEFAULT_BACKEND_HOST = process.env.STAINCY_BACKEND_HOST || "127.0.0.1";
const DEFAULT_BACKEND_PORT = Number(process.env.STAINCY_BACKEND_PORT || "8765");
const DEFAULT_BACKEND_URL = (
  process.env.STAINCY_BACKEND_URL || `http://${DEFAULT_BACKEND_HOST}:${DEFAULT_BACKEND_PORT}`
).replace(/\/+$/, "");
const AUTO_START_BACKEND = process.env.STAINCY_AUTO_START_BACKEND !== "false";

let mainWindow: BrowserWindow | null = null;
let backendProcess: ChildProcess | null = null;
let ownedBackendProcess = false;
let backendLastError: string | null = null;

function resolveBackendDir(): string {
  // Works in both dev (frontend/dist-electron) and packaged layout
  const candidate = path.resolve(__dirname, "..", "..", "backend");
  if (fs.existsSync(candidate)) {
    return candidate;
  }
  return path.resolve(process.cwd(), "..", "backend");
}

function checkBackendHealth(urlString: string): Promise<boolean> {
  return new Promise((resolve) => {
    try {
      const target = new URL("/api/health", urlString);
      const req = http.get(
        {
          hostname: target.hostname,
          port: target.port,
          path: target.pathname,
          timeout: 1500,
        },
        (res) => {
          res.resume();
          resolve(res.statusCode === 200);
        }
      );
      req.on("error", () => resolve(false));
      req.on("timeout", () => {
        req.destroy();
        resolve(false);
      });
    } catch {
      resolve(false);
    }
  });
}

async function ensureBackendRunning(): Promise<{ ok: boolean; error: string | null }> {
  const alreadyHealthy = await checkBackendHealth(DEFAULT_BACKEND_URL);
  if (alreadyHealthy) {
    backendLastError = null;
    return { ok: true, error: null };
  }
  if (!AUTO_START_BACKEND) {
    backendLastError = `Backend unreachable at ${DEFAULT_BACKEND_URL} (auto-start disabled)`;
    return { ok: false, error: backendLastError };
  }
  if (backendProcess && !backendProcess.killed) {
    return { ok: false, error: backendLastError };
  }

  const backendDir = resolveBackendDir();
  if (!fs.existsSync(path.join(backendDir, "app", "main.py"))) {
    backendLastError = `Backend source not found at ${backendDir}`;
    return { ok: false, error: backendLastError };
  }

  const pythonCmd = process.env.STAINCY_PYTHON || "python";
  const parsedUrl = new URL(DEFAULT_BACKEND_URL);
  const host = parsedUrl.hostname || DEFAULT_BACKEND_HOST;
  const port = parsedUrl.port || String(DEFAULT_BACKEND_PORT);

  backendLastError = null;
  ownedBackendProcess = true;
  backendProcess = spawn(
    pythonCmd,
    ["-m", "uvicorn", "app.main:app", "--host", host, "--port", port],
    {
      cwd: backendDir,
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    }
  );

  backendProcess.stderr?.on("data", (chunk) => {
    const line = chunk.toString("utf-8").trim();
    if (line.toLowerCase().includes("error") || line.toLowerCase().includes("traceback")) {
      backendLastError = line.slice(-260);
    }
  });

  backendProcess.on("exit", (code) => {
    if (code !== 0 && code !== null) {
      backendLastError = `Backend exited with code ${code}`;
    }
    backendProcess = null;
    ownedBackendProcess = false;
  });

  for (let i = 0; i < 24; i += 1) {
    await new Promise((r) => setTimeout(r, 350));
    if (await checkBackendHealth(DEFAULT_BACKEND_URL)) {
      backendLastError = null;
      return { ok: true, error: null };
    }
  }

  backendLastError =
    backendLastError || `Backend did not respond on ${DEFAULT_BACKEND_URL} within timeout.`;
  return { ok: false, error: backendLastError };
}

function stopOwnedBackend(): void {
  if (ownedBackendProcess && backendProcess && !backendProcess.killed) {
    try {
      if (process.platform === "win32" && backendProcess.pid) {
        spawn("taskkill", ["/PID", String(backendProcess.pid), "/T", "/F"], {
          windowsHide: true,
          stdio: "ignore",
        });
      } else {
        backendProcess.kill();
      }
    } catch {
      // Ignore cleanup errors
    }
  }
  backendProcess = null;
  ownedBackendProcess = false;
}

function configurePermissions(): void {
  session.defaultSession.setPermissionRequestHandler(async (_webContents, permission, callback) => {
    if (permission === "media") {
      try {
        const res = await fetch(`${DEFAULT_BACKEND_URL}/api/settings`);
        if (res.ok) {
          const data = (await res.json()) as {
            permissions?: { microphone_enabled?: boolean };
          };
          callback(Boolean(data.permissions?.microphone_enabled ?? true));
          return;
        }
      } catch {
        // Fallback when backend offline
      }
      callback(true);
      return;
    }
    callback(false);
  });

  session.defaultSession.setPermissionCheckHandler((_webContents, permission) => {
    return permission === "media";
  });
}

function createWindow(): void {
  const isDev = Boolean(process.env.VITE_DEV_SERVER_URL);

  mainWindow = new BrowserWindow({
    width: 420,
    height: 650,
    minWidth: 360,
    minHeight: 520,
    resizable: true,
    frame: false,
    transparent: false,
    backgroundColor: "#0b0f17",
    title: "STAINCY",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
      allowRunningInsecureContent: false,
    },
  });

  mainWindow.webContents.on("did-finish-load", async () => {
    if (process.env.STAINCY_DEBUG_ELECTRON && mainWindow) {
      const info = await mainWindow.webContents
        .executeJavaScript("({rootLen: document.getElementById('root')?.innerHTML.length ?? -1, hasStaincy: Boolean(window.staincy)})")
        .catch((e) => String(e));
      console.error(`[electron] did-finish-load url=${mainWindow.webContents.getURL()} info=${JSON.stringify(info)}`);
      setTimeout(async () => {
        if (!mainWindow || mainWindow.isDestroyed()) return;
        const text = await mainWindow.webContents
          .executeJavaScript("document.body.innerText")
          .catch((e) => String(e));
        console.error(`[electron] bodyText=${JSON.stringify(text)}`);
      }, 2200);
    }
  });

  mainWindow.webContents.on("did-fail-load", (_evt, code, desc, url) => {
    console.error(`[electron] did-fail-load (${code}): ${desc} at ${url}`);
  });

  mainWindow.webContents.on("render-process-gone", (_evt, details) => {
    console.error(`[electron] render-process-gone: ${details.reason} (exitCode=${details.exitCode})`);
  });

  mainWindow.webContents.on("console-message", (evt: unknown) => {
    const e = evt as { level?: string | number; message?: string };
    const isErr = e.level === "error" || e.level === "warning" || (typeof e.level === "number" && e.level >= 2);
    if (isErr || process.env.STAINCY_DEBUG_ELECTRON) {
      console.error(`[renderer:${String(e.level)}] ${String(e.message ?? "")}`);
    }
  });

  const distIndex = path.join(__dirname, "..", "dist", "index.html");
  if (isDev && process.env.VITE_DEV_SERVER_URL) {
    void mainWindow.loadURL(process.env.VITE_DEV_SERVER_URL);
  } else if (!app.isPackaged && fs.existsSync(distIndex)) {
    void mainWindow.loadURL("app://staincy/index.html");
  } else {
    void mainWindow.loadURL("http://127.0.0.1:5173");
  }

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

function registerIpcHandlers(): void {
  ipcMain.handle("staincy:getConfig", () => {
    const wsUrl = DEFAULT_BACKEND_URL.replace(/^http/, "ws") + "/ws";
    return {
      backendUrl: DEFAULT_BACKEND_URL,
      wsUrl,
      ownedBackend: ownedBackendProcess,
    };
  });

  ipcMain.handle("staincy:checkBackend", async () => {
    const healthy = await checkBackendHealth(DEFAULT_BACKEND_URL);
    return {
      healthy,
      backendUrl: DEFAULT_BACKEND_URL,
      ownedBackend: ownedBackendProcess,
      lastError: backendLastError,
    };
  });

  ipcMain.handle("staincy:startBackend", async () => {
    return ensureBackendRunning();
  });

  ipcMain.handle("staincy:windowMinimize", () => {
    mainWindow?.minimize();
  });

  ipcMain.handle("staincy:windowClose", () => {
    mainWindow?.close();
  });

  ipcMain.handle("staincy:toggleAlwaysOnTop", (_evt, value?: boolean) => {
    if (!mainWindow) return false;
    const next = typeof value === "boolean" ? value : !mainWindow.isAlwaysOnTop();
    mainWindow.setAlwaysOnTop(next);
    return next;
  });

  ipcMain.handle("staincy:getAlwaysOnTop", () => {
    return mainWindow?.isAlwaysOnTop() ?? false;
  });
}

function registerAppProtocol(): void {
  const distDir = path.resolve(__dirname, "..", "dist");
  protocol.handle("app", (request) => {
    const reqUrl = new URL(request.url);
    let relPath = decodeURIComponent(reqUrl.pathname).replace(/^\/+/, "");
    if (!relPath) relPath = "index.html";
    const resolved = path.resolve(distDir, relPath);
    if (!resolved.startsWith(distDir) || !fs.existsSync(resolved) || fs.statSync(resolved).isDirectory()) {
      return net.fetch(pathToFileURL(path.join(distDir, "index.html")).toString());
    }
    return net.fetch(pathToFileURL(resolved).toString());
  });
}

app.whenReady().then(async () => {
  registerAppProtocol();
  configurePermissions();
  registerIpcHandlers();
  await ensureBackendRunning();
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("before-quit", () => {
  stopOwnedBackend();
});

app.on("window-all-closed", () => {
  stopOwnedBackend();
  if (process.platform !== "darwin") {
    app.quit();
  }
});
