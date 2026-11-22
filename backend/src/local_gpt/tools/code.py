import subprocess
import sys
import tempfile

from .registry import clip, tool


@tool
def run_python(code: str) -> str:
    """Execute Python code and return stdout. Use for calculations, data work, or to test code. Print results.

    Runs in a subprocess with a 20s timeout. NOT a security sandbox.
    """
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True, text=True, timeout=20, cwd=cwd,
            )
        except subprocess.TimeoutExpired:
            return "Error: timed out after 20s"
    out = p.stdout + (f"\n[stderr]\n{p.stderr}" if p.stderr else "")
    return clip(out.strip() or f"(no output, exit code {p.returncode})")
