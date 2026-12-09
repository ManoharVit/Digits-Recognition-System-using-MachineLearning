"""In-process ASGI coverage of the local HTTP boundary and response paths."""

import asyncio
import json
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from digitlab.web import api
from digitlab.web.service import SPECS, Engine


class FixedModel:
    def scores(self, images):
        scores = np.zeros((1, 10), dtype=np.float32)
        scores[0, 7] = 0.95
        return scores


def image_bytes(blank=False):
    image = Image.new("L", (64, 64), 255)
    if not blank:
        ImageDraw.Draw(image).line([(14, 15), (48, 15), (25, 48)], width=6, fill=0)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


async def call(app, path, method="GET", data=b"", headers=(), client=("127.0.0.1", 1234)):
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8765"), *headers],
        "client": client,
        "server": ("127.0.0.1", 8765),
    }
    messages = []
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": data, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    status = messages[0]["status"]
    response = b"".join(msg.get("body", b"") for msg in messages[1:])
    return status, response


def test_api_routes_and_guard(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(api, "load_engine", lambda *args: Engine(SPECS["int8"], FixedModel()))
    app = api.create_app(tmp_path)
    path = api.PREDICT
    headers = [
        (b"x-digitlab-request", b"1"),
        (b"content-type", b"multipart/form-data; boundary=testing"),
    ]

    def form(data, mime=b"image/png", field=b"image"):
        return (
            b"--testing\r\nContent-Disposition: form-data; name=\""
            + field
            + b"\"; filename=\"digit.png\"\r\nContent-Type: "
            + mime
            + b"\r\n\r\n"
            + data
            + b"\r\n--testing--\r\n"
        )

    async def scenario():
        async with app.router.lifespan_context(app):
            for url in (
                "/",
                "/app.js",
                "/style.css",
                "/api/v1/health",
                "/api/v1/ready",
                "/api/v1/model",
            ):
                status, _ = await call(app, url)
                assert status == 200, url
            status, response = await call(app, path, "POST", form(image_bytes()), headers)
            assert status == 200 and json.loads(response)["digit"] == 7
            for body, extra, expected in (
                (form(image_bytes(True)), headers, 422),
                (form(b"GIF89a"), headers, 415),
                (form(b"\x89PNG\r\n\x1a\nbroken"), headers, 400),
                (form(image_bytes(), b"image/gif"), headers, 415),
                (form(image_bytes(), field=b"other"), headers, 400),
                (
                    b"bad",
                    [(b"x-digitlab-request", b"1"), (b"content-type", b"multipart/form-data")],
                    400,
                ),
                (form(image_bytes()), [], 403),
                (form(image_bytes()), [*headers, (b"origin", b"https://invalid.example")], 403),
                (form(image_bytes()), [*headers, (b"content-length", b"abc")], 400),
                (form(image_bytes()), [*headers, (b"content-length", b"999999999")], 413),
                (form(image_bytes()), [*headers, (b"content-length", b"1")], 400),
            ):
                actual, _ = await call(app, path, "POST", body, extra)
                assert actual == expected
            assert (await call(app, "/api/v1/health", client=("203.0.113.2", 1)))[0] == 403

    asyncio.run(scenario())


def test_missing_model_routes(tmp_path) -> None:
    app = api.create_app(tmp_path)

    async def scenario():
        async with app.router.lifespan_context(app):
            assert (await call(app, "/api/v1/health"))[0] == 200
            assert (await call(app, "/api/v1/ready"))[0] == 503
            assert (await call(app, "/api/v1/model"))[0] == 503

    asyncio.run(scenario())
