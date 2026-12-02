# Local GPT

A private, ChatGPT-style assistant that runs **entirely on your own machine**. It uses [Ollama](https://ollama.com) for the models, so your conversations never leave your computer (the only exception is when you let it search the web).

It is more than a chat box: the model can **search the web, read web pages, run Python code, ask you clarifying questions, and tell the time**, and the backend ships with **prompt-injection defences, rate limiting, caching, and optional monitoring**.

![Local GPT screenshot](docs/screenshot.png)

## Features

- **Fully local** – any Ollama model (Qwen3, Llama, gpt-oss, …) with a model picker in the UI
- **Streaming chat** with collapsible "Thinking…" sections for reasoning models
- **Tools the model can call**
  | Tool | What it does |
  |---|---|
  | `web_search` | DuckDuckGo search |
  | `fetch_url` | Reads a public web page (private/local addresses are blocked) |
  | `run_python` | Runs code, **only after you approve it** (the code is shown first) |
  | `ask_user` | Asks you a clarifying question mid-answer |
  | `current_datetime`, `date_difference` | Accurate date/time in your time zone |
- **Smart reasoning mode** – `auto` thinks only on hard questions, so easy ones are fast
- **Response cache** – repeated or rephrased first questions are answered instantly (semantic matching via `nomic-embed-text`)
- **Security built in** – prompt-injection detection, optional PII redaction, secret redaction, SSRF protection, request limits, rate limiting with temporary bans, optional API-key auth
- **Observability (optional)** – Prometheus metrics and a Langfuse dashboard
- **One config file** – `backend/config.yaml`, changes apply to the next message without a restart

## Requirements

| Tool | Version | Why |
|---|---|---|
| [Ollama](https://ollama.com/download) | latest | runs the models |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | latest | Python package manager (installs Python for you) |
| Python | 3.10+ | backend |
| [Node.js](https://nodejs.org) | 18+ | builds the web UI |
| Docker | optional | only for the Langfuse dashboard |

A machine with **16 GB RAM** runs 8B-parameter models comfortably; 8 GB works with smaller ones (e.g. `qwen3:4b`).

## Installation

### 1. Get the code

```bash
git clone https://github.com/imadate/local-gpt.git
cd local-gpt
```

### 2. Install Ollama and pull a model

```bash
ollama serve                    # skip if the Ollama app is already running
ollama pull qwen3:8b            # the default chat model
ollama pull nomic-embed-text    # optional: enables the "rephrased question" cache
```

You can use any other model too, and it will show up in the dropdown automatically. If you pick a different default, set `default_model` in `backend/config.yaml`.

### 3. Install the backend

```bash
cd backend
uv sync
```

### 4. Build the web UI

```bash
cd ../frontend
npm install
npm run build
```

### 5. Run it

```bash
cd ../backend
uv run uvicorn --app-dir src local_gpt.server:app --host 127.0.0.1 --port 8787
```

Open **http://127.0.0.1:8787** and start chatting.

> The server serves the built UI from `frontend/dist`, so it is a single process on a single port.

## Development mode

Run the backend with auto-reload and the UI with hot reload:

```bash
# terminal 1
cd backend && ./run.sh            # API on http://127.0.0.1:8787

# terminal 2
cd frontend && npm run dev        # UI on http://localhost:5173 (proxies /api to the backend)
```

Change the port with `LOCAL_GPT_PORT=9000 ./run.sh` (and update the proxy in `frontend/vite.config.js`).

## Using the app

- **Pick a model** from the dropdown next to the message box.
- **Ask anything.** For current events or facts the model doesn't know, it will search the web on its own.
- **Code execution:** when the model wants to run Python, you get a prompt showing the exact code. Approve or reject it.
- **Stop** a response at any time with the ■ button.
- Thinking models show their reasoning in a collapsible section.

## Configuration

Everything lives in [`backend/config.yaml`](backend/config.yaml) (every option is commented). The most useful settings:

| Setting | What it does |
|---|---|
| `default_model` | Model pre-selected in the UI |
| `base_url` | Where Ollama runs (default `http://localhost:11434`) |
| `default_timezone` | Time zone used for "what time is it?" |
| `defaults.reasoning` | `on`, `off`, or `auto` thinking |
| `defaults.tools` | Which tools the model may use (remove one to disable it) |
| `defaults.num_ctx` | Context window size (bigger = more memory) |
| `models:` | Per-model overrides (temperature, tools, hide a model with `enabled: false`) |
| `cache` | Turn the response cache on/off, TTL, similarity threshold |
| `security.*` | Limits, auth, rate limits, injection detection, PII, tool approval |

System prompts are in [`backend/prompts.yaml`](backend/prompts.yaml).

> **Note:** `langfuse.enabled` is `true` in the shipped config. If you are not running Langfuse (see below), set it to `false`.

## Sharing it with other people

By default the server only listens on `127.0.0.1` (your machine). If you expose it to a network:

1. **Turn on API keys** in `config.yaml`:
   ```yaml
   security:
     auth:
       api_keys: { alice: "a-long-random-string" }
   ```
   Clients send `Authorization: Bearer <key>`. In the web UI, store the key in the browser with
   `localStorage.setItem("local-gpt:key", "<key>")`.
2. Bind to your network interface (`--host 0.0.0.0`) **behind HTTPS** (e.g. a reverse proxy such as Caddy or nginx). Never expose it without auth.
3. Keep `security.tools.require_approval: [run_python]` on, or remove `run_python` from `tools` entirely.
4. Optionally enable PII redaction (`security.pii`) and use Redis for rate limits (`storage_uri: redis://localhost:6379`).

## Optional: monitoring

**Langfuse dashboard** (latency, tokens, every tool call and step of each chat):

```bash
cd backend/monitoring/langfuse
docker compose up -d              # → http://localhost:3300
```

Then set `langfuse.enabled: true` in `config.yaml`. Before using this anywhere other than your own laptop, **change the default login and secrets** in `docker-compose.yml`. Set `capture_content: false` to log metrics without any message text.

**Prometheus metrics** are exposed at `GET /metrics` (example scrape config in `backend/monitoring/prometheus.yml`).

## Optional: stronger security models

- `security.pii` uses Presidio and downloads a ~400 MB language model on first use (`python -m spacy download en_core_web_lg`).
- `security.classifier.backend: ollama` uses a small local LLM as a second opinion on attacks. It is more accurate but slower and needs extra memory (see comments in `config.yaml`).

## Testing

```bash
cd backend
uv run pytest
```

## Project structure

```
local-gpt/
├── backend/
│   ├── config.yaml          # all settings
│   ├── prompts.yaml         # system prompts
│   ├── run.sh               # dev server with auto-reload
│   ├── monitoring/          # Langfuse (Docker) + Prometheus config
│   ├── src/local_gpt/
│   │   ├── server.py        # FastAPI app (/api/chat, /api/models, /metrics, serves the UI)
│   │   ├── agent.py         # LangGraph agent loop
│   │   ├── cache.py         # response cache
│   │   ├── tools/           # web_search, fetch_url, run_python, ask_user, clock
│   │   └── security/        # injection detection, PII, SSRF, rate limits, output redaction
│   └── tests/
└── frontend/                # React + Vite UI
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Model list is empty / "connection refused" | Make sure Ollama is running (`ollama serve`) and `base_url` is correct |
| Blank page at `/` | You haven't built the UI – run `npm run build` in `frontend/` |
| Slow first reply | The model is loading into memory; it is kept warm for 30 min (`keep_alive`) |
| Out-of-memory / very slow | Use a smaller model (`qwen3:4b`) or lower `num_ctx` |
| Errors about Langfuse | Set `langfuse.enabled: false`, or start the Docker stack |
| Paraphrased questions don't hit the cache | Run `ollama pull nomic-embed-text` |
| `Address already in use` | Pick another port with `LOCAL_GPT_PORT` / `--port` |
| Got temporarily banned | Repeated blocked requests trigger a 10-minute ban; wait it out or adjust `security.rate_limit` |

## Contributing

Issues and pull requests are welcome. Please run `uv run pytest` in `backend/` before submitting.

## License

Add a license before publishing (e.g. [MIT](https://choosealicense.com/licenses/mit/)). Without one, others have no legal right to reuse your code.
