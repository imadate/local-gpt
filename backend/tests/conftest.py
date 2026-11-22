import os
import tempfile
from pathlib import Path

import pytest
import yaml

# Must be set before local_gpt is imported: the config path and the rate limiter are read at import time.
_dir = tempfile.mkdtemp()
CFG = Path(_dir) / "config.yaml"
os.environ["LOCAL_GPT_CONFIG"] = str(CFG)
CFG.write_text(yaml.safe_dump({"security": {"auth": {"api_keys": {"alice": "key-alice-1234567890", "bob": "key-bob-0987654321"}},
                                           "rate_limit": {"per_ip": "1000/minute", "per_user": "1000/minute", "strikes": 1000},
                                           "classifier": {"enabled": False},
                                           "tools": {"require_approval": ["run_python"]}},  # tests pin this: the shipped default may be []
                               "cache": {"enabled": False, "path": str(Path(_dir) / "cache.db")}}))


def set_security(**sections):
    """Rewrite the test config; the server hot-reloads it on the next request."""
    import time
    data = yaml.safe_load(CFG.read_text())
    for name, vals in sections.items():
        data["security"].setdefault(name, {}).update(vals)
    CFG.write_text(yaml.safe_dump(data))
    t = time.time() + 5 * set_security.n
    set_security.n += 1
    os.utime(CFG, (t, t))


set_security.n = 1


DEFAULT_SECURITY = yaml.safe_load(CFG.read_text())["security"]


@pytest.fixture(autouse=True)
def clean_state():
    """Every test starts from the base config with no strikes or bans, even if the previous one failed midway."""
    import time

    from local_gpt.security import abuse
    abuse._strikes.clear()
    abuse._banned_until.clear()
    data = yaml.safe_load(CFG.read_text())
    data["security"] = DEFAULT_SECURITY
    CFG.write_text(yaml.safe_dump(data))
    t = time.time() + 5 * set_security.n
    set_security.n += 1
    os.utime(CFG, (t, t))
    yield


@pytest.fixture
def api(monkeypatch):
    from fastapi.testclient import TestClient

    from local_gpt import server

    def stub(thread_id, messages=None, resume=None, model=None, risk="low"):
        yield {"type": "token", "text": f"stub risk={risk}"}
        yield {"type": "done"}

    monkeypatch.setattr(server, "run_agent", stub)
    ips = iter(f"10.1.{i // 250}.{i % 250 + 1}" for i in range(100000))

    def make(key=True, ip=None, user="alice"):
        c = TestClient(server.app, client=(ip or next(ips), 5555), raise_server_exceptions=False)
        if key:
            c.headers["Authorization"] = f"Bearer key-{user}-" + {"alice": "1234567890", "bob": "0987654321"}[user]
        return c

    return make


PII_ENTITIES = ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN", "IN_AADHAAR"]


@pytest.fixture(scope="session")
def hub_ready():
    """Guardrails Hub validators for PII and secrets, loaded once (about 3 s once the language model is cached)."""
    from local_gpt.security import hub
    hub.warm(PII_ENTITIES, secrets=True)
    return hub
