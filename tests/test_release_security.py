"""Release regression cases independent of actual model availability."""

import asyncio

import pytest

from digitlab.web.api import LocalGuard
from tools.provision_models import provision


def test_peer_guard() -> None:
    async def scenario():
        messages = []

        async def app(scope, receive, send):
            raise AssertionError("Non-loopback peer must not reach application")

        async def receive():
            raise AssertionError("Rejected peer must not read a body")

        async def send(message):
            messages.append(message)

        scope = {
            "type": "http",
            "client": ("192.0.2.1", 1234),
            "headers": [(b"host", b"127.0.0.1:8765")],
            "path": "/api/v1/health",
            "method": "GET",
        }
        await LocalGuard(app, 8765)(scope, receive, send)
        assert messages[0]["status"] == 403

    asyncio.run(scenario())


def test_provision_refuses_unverified_archive(tmp_path) -> None:
    archive = tmp_path / "bad.zip"
    archive.write_bytes(b"untrusted")
    target = tmp_path / "models"
    with pytest.raises(ValueError, match="archive hash or size"):
        provision(archive, target)
    assert not target.exists()


def test_provision_refuses_overwrite(tmp_path) -> None:
    target = tmp_path / "existing"
    target.mkdir()
    with pytest.raises(ValueError, match="must not exist"):
        provision(tmp_path / "anything.zip", target)
