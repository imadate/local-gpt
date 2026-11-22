#!/bin/sh
# Start the backend with auto-reload. Uses --app-dir instead of the editable-install .pth file,
# because macOS keeps re-setting the "hidden" flag on .venv files and Python ignores hidden .pth files.
cd "$(dirname "$0")" || exit 1
exec uv run uvicorn --app-dir src local_gpt.server:app --host 127.0.0.1 --port "${LOCAL_GPT_PORT:-8787}" --reload
