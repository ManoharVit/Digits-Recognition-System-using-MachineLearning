"""Local ASGI application: bounded admission, upload and same-origin controls."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from ipaddress import ip_address
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import FileResponse, JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from digitlab.preprocessing.decoder import (
    MAX_ENCODED_BYTES,
    ImageInputError,
    ImageSizeError,
    UnsupportedImageError,
)
from digitlab.web.service import Engine, Prediction, UnusableDigit, load_engine

MAX_BODY = MAX_ENCODED_BYTES + 64 * 1024
PREDICT = "/api/v1/predict"
STATIC = Path(__file__).with_name("static")
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; "
    "img-src 'self' blob: data:; connect-src 'self'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class MemoryMultipart(MultiPartParser):
    spool_max_size = MAX_BODY
    max_file_size = MAX_BODY


class LocalGuard:
    def __init__(self, app: ASGIApp, port: int) -> None:
        self.app = app
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.active = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def secured(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["content-security-policy"] = CSP
                headers["x-content-type-options"] = "nosniff"
                headers["x-frame-options"] = "DENY"
                headers["referrer-policy"] = "no-referrer"
                headers["cache-control"] = "no-store"
            await send(message)

        async def reject(code: int, detail: str) -> None:
            await JSONResponse({"detail": detail}, status_code=code)(scope, receive, secured)

        peer = scope.get("client")
        try:
            local_peer = peer is not None and ip_address(peer[0]).is_loopback
        except ValueError:
            local_peer = False
        if not local_peer:
            await reject(403, "Local peer required")
            return
        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        if len(hosts) != 1 or hosts[0] not in self.hosts:
            await reject(403, "Local host required")
            return
        if scope["path"] != PREDICT or scope["method"] != "POST":
            await self.app(scope, receive, secured)
            return
        origins = headers.getlist("origin")
        if (origins and origins != [f"http://{hosts[0]}"]) or headers.getlist(
            "x-digitlab-request"
        ) != ["1"]:
            await reject(403, "Same-origin request required")
            return
        if headers.get("content-type", "").split(";", 1)[0].strip() != "multipart/form-data":
            await reject(415, "Multipart image required")
            return
        lengths = headers.getlist("content-length")
        if lengths:
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
                await reject(400, "Invalid content length")
                return
            if len(lengths[0]) > 10 or int(lengths[0]) > MAX_BODY:
                await reject(413, "Request too large")
                return
        if self.active:
            await reject(503, "Prediction busy; retry shortly")
            return
        self.active = True
        try:
            body = bytearray()
            try:
                async with asyncio.timeout(10):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > MAX_BODY:
                            await reject(413, "Request too large")
                            return
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await reject(408, "Upload timed out")
                return
            if lengths and len(body) != int(lengths[0]):
                await reject(400, "Incomplete request")
                return
            sent = False

            async def replay() -> Message:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, replay, secured)
        finally:
            self.active = False


def create_app(directory: Path, variant: str = "int8", port: int = 8765) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.engine = load_engine(directory, variant)
        except (OSError, ValueError, RuntimeError, ImportError):
            app.state.engine = None
            logging.getLogger("digitlab").warning("Pinned inference model unavailable")
        yield
        app.state.engine = None

    app = FastAPI(
        title="DigitLab",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
        lifespan=lifespan,
    )
    app.add_middleware(LocalGuard, port=port)

    def engine() -> Engine:
        current = cast(Engine | None, app.state.engine)
        if current is None:
            raise HTTPException(503, "Verified model unavailable")
        return current

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/app.js")
    async def script() -> FileResponse:
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/style.css")
    async def style() -> FileResponse:
        return FileResponse(STATIC / "style.css", media_type="text/css")

    @app.get("/api/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/ready")
    async def ready() -> dict[str, str]:
        engine()
        return {"status": "ready"}

    @app.get("/api/v1/model")
    async def model_info() -> dict[str, Any]:
        return engine().info()

    @app.post(PREDICT, response_model=Prediction)
    async def predict(request: Request) -> Prediction:
        current = engine()
        try:
            parser = MemoryMultipart(
                request.headers,
                request.stream(),
                max_files=1,
                max_fields=0,
                max_part_size=MAX_ENCODED_BYTES,
            )
            form = await parser.parse()
        except (MultiPartException, ValueError, RuntimeError) as exc:
            raise HTTPException(400, "Malformed multipart image") from exc
        try:
            items = form.multi_items()
            if len(items) != 1 or items[0][0] != "image" or not isinstance(items[0][1], UploadFile):
                raise HTTPException(400, "Exactly one image file required")
            upload = items[0][1]
            if upload.content_type not in ("image/png", "image/jpeg"):
                raise HTTPException(415, "Only PNG and JPEG images are supported")
            data = await upload.read(MAX_ENCODED_BYTES + 1)
            if len(data) > MAX_ENCODED_BYTES:
                raise HTTPException(413, "Image too large")
        finally:
            await form.close()
        try:
            return await run_in_threadpool(current.predict, data)
        except ImageSizeError as exc:
            raise HTTPException(413, "Image too large") from exc
        except UnsupportedImageError as exc:
            raise HTTPException(415, "Unsupported image") from exc
        except UnusableDigit as exc:
            raise HTTPException(422, "Draw or upload a clear single digit") from exc
        except ImageInputError as exc:
            raise HTTPException(400, "Image could not be decoded") from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(503, "Inference unavailable") from exc

    return app
