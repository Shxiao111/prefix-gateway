import threading
import time
from contextlib import contextmanager

import pytest
import uvicorn


@contextmanager
def _running(app):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive(), "server failed to start"
            time.sleep(0.01)
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join()


@pytest.fixture
def running():
    """Serve an ASGI app on a real local socket: `with running(app) as url`."""
    return _running
