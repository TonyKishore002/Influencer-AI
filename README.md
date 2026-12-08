# STAINCY — Core Life System (Phase 1)

STAINCY is a persistent, modular AI companion and intelligent agent built with a FastAPI + SQLite backend and a compact floating Electron + React + TypeScript + Tailwind CSS desktop interface (`420 × 650` px).

Phase 1 establishes STAINCY's core life system: structured persona identity, encrypted multi-provider online AI reasoning, controlled tool execution with human-in-the-loop approvals, 6-category SQLite persistent memory, resumable task lifecycle orchestration, multi-session conversations with context summarization, and push-to-talk local/cloud voice interaction.

---

## Architecture Overview

```text
d:\Projects\Influencer\
├── backend/
│   ├── config/
│   │   └── identity.yaml            # Editable structured persona & behavioral rules
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint, lifespan, REST + WebSocket (/ws)
│   │   ├── config/settings.py       # AppSettings (STAINCY_* env vars)
│   │   ├── core/                    # AppContainer wiring & domain exceptions
│   │   ├── database/                # SQLite WAL manager + versioned SQL migrations + FTS5
│   │   ├── security/                # SecretStore (Windows DPAPI / Fernet) & PathSandbox
│   │   ├── logging/                 # Rotating file + console logging with secret redaction
│   │   ├── identity/                # IdentityManager & modular system prompt composer
│   │   ├── ai/                      # Provider abstraction (Gemini, OpenAI, Anthropic, OpenRouter, Ollama)
│   │   ├── memory/                  # 6-category SQLite memory, hybrid FTS5+vector search, MemoryCurator
│   │   ├── conversations/           # Multi-session history, context windowing, summarization
│   │   ├── tasks/                   # Task lifecycle persistence, cancellation, restart recovery
│   │   ├── tools/                   # Explicit ToolRegistry & sandboxed Phase 1 tools
│   │   ├── orchestrator/            # AgentOrchestrator (classification, planning, tool loop, streaming)
│   │   ├── voice/                   # Voice state machine, faster-whisper STT, TTS adapters, audio capture
│   │   ├── websocket/               # Real-time WebSocket broadcaster
│   │   └── api/                     # Modular REST endpoints
│   └── tests/                       # Automated pytest suite (mocked external providers)
├── frontend/
│   ├── electron/
│   │   ├── main.ts                  # Secure Electron main process (420x650, backend lifecycle, permissions)
│   │   └── preload.ts               # Context-isolated IPC bridge (window.staincy)
│   └── src/                         # Compact React + Vite + Tailwind UI
├── scripts/
│   ├── start-backend.ps1
│   ├── start-desktop.ps1
│   └── start-staincy.ps1
└── start-staincy.bat
```

### Core Components

- **Structured Identity (`backend/config/identity.yaml`, `app/identity/`)**: Separates character identity, personality traits, behavioral rules (including respectful disagreement and anti-sycophancy), communication style, ethics, creator ambitions, boundaries, and contextual rules. Editable directly in YAML or via `PUT /api/identity` without modifying backend code.
- **AI Provider Abstraction (`app/ai/`)**:
  - Supports **Google Gemini** (Interactions API `/v1/interactions`), **OpenAI**, **Anthropic**, **OpenRouter**, custom **OpenAI-compatible** endpoints, and optional **Ollama** (disabled by default; STAINCY does not require Ollama).
  - Includes retries with exponential backoff, `Retry-After` rate-limit handling, timeouts, token usage accounting, optional provider fallback, and real live connection tests.
  - Never fabricates responses when unconfigured; surfaces clear status and actionable prompts.
- **Controlled Orchestrator & Tools (`app/orchestrator/`, `app/tools/`, `app/tasks/`)**:
  - Lifecycle: `RECEIVED -> ANALYZING -> PLANNING -> EXECUTING -> WAITING -> COMPLETED | FAILED | CANCELLED`.
  - Tools require explicit metadata, JSON schemas, permission levels, path sandboxing, and logging. Write actions (`workspace_write_note`) pause in `WAITING` until explicitly approved or denied by the user.
  - Interrupted tasks are persisted in SQLite and automatically marked recoverable across restarts.
- **Persistent 6-Category Memory (`app/memory/`)**:
  - Categories: `episodic`, `semantic`, `user_context`, `project`, `task`, `identity`.
  - Uses SQLite FTS5 BM25 + L2-normalized vector similarity (`BaseEmbeddingProvider` with zero-dependency offline `LocalHashedNgramEmbedder` and optional OpenAI/Gemini embedders).
  - `MemoryCurator` evaluates relevance before saving so trivial messages are not stored as permanent memories, and `retrieve_relevant_context` enforces relevance thresholds so unrelated memories are not injected.
- **Voice System (`app/voice/`)**:
  - State machine: `IDLE -> LISTENING -> TRANSCRIBING -> THINKING -> RESPONDING -> SPEAKING -> INTERRUPTED -> ERROR`.
  - Local CPU speech-to-text via `faster-whisper` (`tiny.en` / `base`), plus optional OpenAI STT adapter.
  - Configurable TTS (`browser_speech` via Chromium Web Speech API, `windows_sapi`, `piper`, `openai_tts`, `gemini_tts`), real device enumeration via `sounddevice`, Push-to-Talk microphone capture with real audio-reactive waveform energy, and instant Stop/Interrupt.

---

## Installation

### Prerequisites

- **Python** 3.11+ (tested on Python 3.12.9)
- **Node.js** 20+ and **npm** (tested on Node v24.14.0 / npm 11.9.0)
- **ffmpeg** on `PATH` (for decoding browser WebM/Opus microphone recordings in Whisper STT)

### 1. Backend Setup

```powershell
cd d:\Projects\Influencer\backend
python -m pip install -r requirements.txt
```

*(Optional)* Copy `backend\.env.example` to `backend\.env` to customize host/port or default settings.

### 2. Frontend / Electron Setup

```powershell
cd d:\Projects\Influencer\frontend
npm install
```

---

## Windows Startup Instructions

### Option A: One-Command / Double-Click Launch

Double-click `start-staincy.bat` in the project root, or run from PowerShell:

```powershell
cd d:\Projects\Influencer
.\scripts\start-staincy.ps1
```

This launches the FastAPI backend on `http://127.0.0.1:8765`, builds the desktop app, and opens the compact `420 × 650` STAINCY floating window. Closing the Electron window cleans up the spawned backend process.

### Option B: Start Backend and Desktop Separately

Terminal 1 (Backend):
```powershell
cd d:\Projects\Influencer
.\scripts\start-backend.ps1
```

Terminal 2 (Desktop UI):
```powershell
cd d:\Projects\Influencer
.\scripts\start-desktop.ps1
```

---

## Development Instructions

### Run Backend in Reload Mode

```powershell
cd d:\Projects\Influencer\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --reload
```

### Run Electron + Vite in Hot-Reload Dev Mode

```powershell
cd d:\Projects\Influencer\frontend
npm run dev:electron
```

### Run Automated Tests

Backend tests (mocks external AI APIs; requires **no API keys**):

```powershell
cd d:\Projects\Influencer\backend
python -m pytest -v
```

Frontend typecheck & build verification:

```powershell
cd d:\Projects\Influencer\frontend
npm run typecheck
npm run build
```

---

## Configuration Guide & Environment Variables

All backend settings use the `STAINCY_` prefix (loaded from environment or `backend/.env`):

| Variable | Default | Description |
|---|---|---|
| `STAINCY_HOST` | `127.0.0.1` | FastAPI bind host |
| `STAINCY_PORT` | `8765` | FastAPI bind port |
| `STAINCY_LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`) |
| `STAINCY_DEFAULT_PROVIDER` | `gemini` | Default active AI provider (`gemini`, `openai`, `anthropic`, `openrouter`, `ollama`) |
| `STAINCY_DEFAULT_MODEL` | `gemini-4-hydrogen` | Default reasoning model |
| `STAINCY_DEFAULT_STT_PROVIDER` | `faster_whisper` | Default speech-to-text engine |
| `STAINCY_DEFAULT_WHISPER_MODEL` | `tiny.en` | Local Whisper model (`tiny.en`, `base`, etc.) |
| `STAINCY_DEFAULT_TTS_PROVIDER` | `browser_speech` | Default text-to-speech engine |
| `STAINCY_REQUIRE_APPROVAL_FOR_WRITES` | `true` | Require UI approval before filesystem write tools execute |
| `STAINCY_MIC_PERMISSION_GRANTED` | `true` | Initial microphone access permission |
| `STAINCY_BACKEND_URL` | `http://127.0.0.1:8765` | Used by Electron main process to locate/attach to backend |
| `STAINCY_AUTO_START_BACKEND` | `true` | Have Electron automatically spawn backend if not already running |

### API Key Management

- **Recommended:** Open **Settings (gear icon) → AI** inside the STAINCY window and enter your API key. Keys are encrypted at rest in SQLite using **Windows DPAPI** (`CryptProtectData`) with a Fernet keyfile fallback, never stored in plaintext, and never returned unmasked to the UI or logs.
- **Optional Env Vars:** `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` are read as fallbacks when no encrypted key is saved in the vault.

---

## Troubleshooting

- **"AI provider not configured" banner in UI**: Open **Settings → AI**, choose a provider (`Google Gemini`, `OpenAI`, `Anthropic`, `OpenRouter`, or optional local `Ollama`), enter a valid API key, click **Save**, and click **Test Connection**.
- **Backend shows Offline / Disconnected**: Verify port `8765` is free and Python dependencies are installed (`python -m uvicorn app.main:app --host 127.0.0.1 --port 8765`). Click **Retry** in the UI or check `backend/data/logs/staincy.log`.
- **Microphone / Transcription issues**: Confirm **Settings → System → Microphone access** is enabled and Windows OS microphone privacy allows desktop apps. Ensure `ffmpeg` is installed if using Electron WebM microphone recordings.
- **Windows SAPI voices unavailable**: Use `browser_speech` (default in Electron, uses Chromium system voices) or configure `piper` / `openai_tts` / `gemini_tts` under **Settings → Voice**.
- **Database reset**: Stop STAINCY and remove `backend/data/staincy.db*` (note: this clears stored conversations, memories, and encrypted secrets).
