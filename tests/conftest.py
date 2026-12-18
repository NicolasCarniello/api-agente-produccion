import os
import shutil
import socket
import subprocess
import time

import pytest

# Tests offline: LLM mock, sin trazas. El checkpointer se elige por test.
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("OBSERVABILITY", "none")
os.environ.setdefault("CHECKPOINTER", "memory")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def redis_url():
    """Usa REDIS_URL si ya hay un Redis; si no, levanta un redis-server temporal."""
    if os.getenv("TEST_REDIS_URL"):
        yield os.environ["TEST_REDIS_URL"]
        return
    if not shutil.which("redis-server"):
        pytest.skip("No hay redis-server ni TEST_REDIS_URL")
    port = _free_port()
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
                            stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    yield f"redis://127.0.0.1:{port}/0"
    proc.terminate()
