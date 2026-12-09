"""Live loopback API and Chromium verification using the pinned Phase 5 export."""

import argparse
import base64
import http.client
import importlib
import importlib.util
import json
import socket
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import numpy as np
from PIL import Image

from digitlab.data.loader import load_mnist
from digitlab.data.splits import stratified_split
from digitlab.preprocessing.decoder import MAX_ENCODED_BYTES
from digitlab.web.api import MAX_BODY, PREDICT
from digitlab.web.service import SPECS, Engine, load_engine
from tools.run_baseline import metadata

BOUNDARY = "digitlab-ci-boundary"
HEADER = {"X-DigitLab-Request": "1"}
MULTIPART = f"multipart/form-data; boundary={BOUNDARY}"


def request(
    port: int,
    path: str,
    method: str = "GET",
    body: Any = None,
    headers: dict[str, str] | None = None,
    chunked: bool = False,
) -> tuple[int, dict[str, str], Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        conn.request(method, path, body=body, headers=headers or {}, encode_chunked=chunked)
        response = conn.getresponse()
        payload = response.read()
        return response.status, dict(response.getheaders()), json.loads(payload)
    finally:
        conn.close()


def multipart(data: bytes, mime: str = "image/png", name: str = "image") -> bytes:
    prefix = (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"; '
        f'filename="fixture.png"\r\nContent-Type: {mime}\r\n\r\n'
    ).encode()
    return prefix + data + f"\r\n--{BOUNDARY}--\r\n".encode()


def predict(
    port: int,
    data: bytes,
    mime: str = "image/png",
    extra: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], Any]:
    headers = {**HEADER, "Content-Type": MULTIPART, **(extra or {})}
    return request(port, PREDICT, "POST", multipart(data, mime), headers)


def png(image: Image.Image, kind: str = "PNG") -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=kind)
    return buffer.getvalue()


@contextmanager
def server(directory: Path, log: Path, variant: str = "int8") -> Iterator[int]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    with log.open("w") as stream:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "digitlab.web",
                "--model-dir",
                str(directory),
                "--model",
                variant,
                "--port",
                str(port),
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(200):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited during startup")
                try:
                    if request(port, "/api/v1/health")[0] == 200:
                        break
                except OSError:
                    sleep(0.1)
            else:
                raise RuntimeError("Server startup timeout")
            yield port
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def parity(result: Any, engine: Engine, data: bytes) -> None:
    direct = engine.predict(data).model_dump()
    for name in (
        "status",
        "digit",
        "score",
        "class_scores",
        "preview",
        "model_id",
        "model_version",
        "preprocessing_version",
    ):
        assert result[name] == direct[name], name
    assert len(result["class_scores"]) == 10
    assert len(result["preview"]) == 28 and all(len(row) == 28 for row in result["preview"])


def api_checks(port: int, engine: Engine, image: bytes, jpeg: bytes) -> dict[str, Any]:
    outcomes: dict[str, int] = {}

    def expect(name: str, response: tuple[int, dict[str, str], Any], status: int) -> Any:
        actual, headers, result = response
        assert actual == status, (name, actual, status, result)
        assert headers.get("cache-control") == "no-store"
        assert "frame-ancestors 'none'" in headers.get("content-security-policy", "")
        outcomes[name] = actual
        return result

    expect("health", request(port, "/api/v1/health"), 200)
    expect("ready", request(port, "/api/v1/ready"), 200)
    info = expect("model", request(port, "/api/v1/model"), 200)
    assert info["sha256"] == SPECS["int8"].sha256 and info["scores_calibrated"] is False
    result = expect("png", predict(port, image), 200)
    parity(result, engine, image)
    other = expect("jpeg", predict(port, jpeg, "image/jpeg"), 200)
    parity(other, engine, jpeg)
    expect("blank", predict(port, png(Image.new("L", (80, 80), 255))), 422)
    expect("corrupt", predict(port, b"\x89PNG\r\n\x1a\ncorrupt"), 400)
    expect("unsupported_magic", predict(port, b"GIF89a"), 415)
    expect("unsupported_mime", predict(port, image, "image/gif"), 415)
    expect("decoded_limit", predict(port, png(Image.new("L", (2001, 2000)))), 413)
    expect("encoded_limit", predict(port, b"x" * (MAX_ENCODED_BYTES + 1)), 413)
    expect(
        "body_limit_chunked",
        request(
            port,
            PREDICT,
            "POST",
            iter([b"x" * MAX_BODY, b"y"]),
            {**HEADER, "Content-Type": MULTIPART},
            chunked=True,
        ),
        413,
    )
    expect("host_rebinding", predict(port, image, extra={"Host": "evil.example"}), 403)
    expect("foreign_origin", predict(port, image, extra={"Origin": "https://evil.example"}), 403)
    expect("null_origin", predict(port, image, extra={"Origin": "null"}), 403)
    expect(
        "missing_custom_header",
        request(port, PREDICT, "POST", multipart(image), {"Content-Type": MULTIPART}),
        403,
    )
    expect("same_origin", predict(port, image, extra={"Origin": f"http://127.0.0.1:{port}"}), 200)
    expect(
        "wrong_field",
        request(
            port,
            PREDICT,
            "POST",
            multipart(image, name="other"),
            {**HEADER, "Content-Type": MULTIPART},
        ),
        400,
    )
    expect(
        "duplicate_file",
        request(
            port,
            PREDICT,
            "POST",
            multipart(image).rsplit(f"--{BOUNDARY}--".encode(), 1)[0] + multipart(image),
            {**HEADER, "Content-Type": MULTIPART},
        ),
        400,
    )
    expect("docs_disabled", request(port, "/docs"), 404)
    expect(
        "cross_origin_preflight",
        request(
            port,
            PREDICT,
            "OPTIONS",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
        ),
        405,
    )
    # Hold a partial body until the total receive deadline expires.
    with socket.create_connection(("127.0.0.1", port), timeout=15) as held:
        held.sendall(
            (
                f"POST {PREDICT} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Content-Type: {MULTIPART}\r\nX-DigitLab-Request: 1\r\n"
                "Content-Length: 1000\r\n\r\nx"
            ).encode()
        )
        raw_response = b""
        while b"\r\n" not in raw_response:
            chunk = held.recv(4096)
            if not chunk:
                break
            raw_response += chunk
        assert raw_response.startswith(b"HTTP/1.1 408"), raw_response[:80]
        outcomes["upload_timeout"] = 408
    expect(
        "missing_boundary",
        request(
            port, PREDICT, "POST", b"invalid", {**HEADER, "Content-Type": "multipart/form-data"}
        ),
        400,
    )
    # Hold a partial body to verify bounded admission and recovery after disconnect.
    with socket.create_connection(("127.0.0.1", port), timeout=5) as held:
        held.sendall(
            (
                f"POST {PREDICT} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Content-Type: {MULTIPART}\r\nX-DigitLab-Request: 1\r\n"
                "Content-Length: 1000\r\n\r\nx"
            ).encode()
        )
        sleep(0.1)
        expect("busy", predict(port, image), 503)
    for _ in range(50):
        response = predict(port, image)
        if response[0] == 200:
            break
        sleep(0.02)
    expect("recovered_after_disconnect", response, 200)
    return {"statuses": outcomes, "png_digit": result["digit"], "jpeg_digit": other["digit"]}


def browser_checks(
    port: int, engine: Engine, image: bytes, jpeg: bytes, out: Path
) -> dict[str, Any]:
    playwright = importlib.import_module("playwright.sync_api")
    url = f"http://127.0.0.1:{port}"
    rows: dict[str, Any] = {}
    errors: list[str] = []
    external: list[str] = []
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1100, "height": 900})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "request",
            lambda req: (
                external.append(req.url)
                if not req.url.startswith((url + "/", "blob:", "data:"))
                else None
            ),
        )
        page.goto(url)
        page.wait_for_function("!document.getElementById('predict').disabled")
        canvas = page.locator("#drawing")
        box = canvas.bounding_box()
        assert box is not None
        x, y = box["x"], box["y"]
        # Two strokes for a 7, then undo and re-add the diagonal.
        page.mouse.move(x + 60, y + 55)
        page.mouse.down()
        page.mouse.move(x + 210, y + 55, steps=8)
        page.mouse.up()
        top = canvas.evaluate("(c) => c.toDataURL()")
        page.mouse.move(x + 210, y + 55)
        page.mouse.down()
        page.mouse.move(x + 100, y + 225, steps=10)
        page.mouse.up()
        page.locator("#undo").focus()
        page.keyboard.press("Enter")
        assert canvas.evaluate("(c) => c.toDataURL()") == top
        page.mouse.move(x + 210, y + 55)
        page.mouse.down()
        page.mouse.move(x + 100, y + 225, steps=10)
        page.mouse.up()

        def submit(p: Any) -> Any:
            with p.expect_response(lambda r: r.url.endswith(PREDICT)) as event:
                p.locator("#predict").click()
            response = event.value
            assert response.status == 200, response.text()
            result = response.json()
            p.wait_for_function("document.getElementById('message').textContent !== 'Predicting…'")
            assert p.locator("#digit").inner_text() == (
                "?" if result["digit"] is None else str(result["digit"])
            )
            assert p.locator("#scores meter").count() == 10
            assert result["model_id"] == SPECS["int8"].model_id
            return result

        drawn = base64.b64decode(canvas.evaluate("(c) => c.toDataURL()").split(",", 1)[1])
        result = submit(page)
        parity(result, engine, drawn)
        rows["mouse_drawing"] = {"intended": 7, "observed": result["digit"], "parity": True}
        page.screenshot(path=str(out / "desktop.png"), full_page=True)
        page.locator("#clear").click()
        assert page.locator("#undo").is_disabled()
        with page.expect_response(lambda r: r.url.endswith(PREDICT)) as event:
            page.locator("#predict").click()
        assert event.value.status == 422
        page.wait_for_function(
            "document.getElementById('message').textContent.includes('clear single digit')"
        )
        page.locator("#upload-mode").click()
        for kind, mime, data in (("png", "image/png", image), ("jpeg", "image/jpeg", jpeg)):
            page.locator("#image-file").set_input_files(
                {"name": f"fixture.{kind}", "mimeType": mime, "buffer": data}
            )
            result = submit(page)
            parity(result, engine, data)
            rows[f"upload_{kind}"] = {"intended": 7, "observed": result["digit"], "parity": True}
        page.screenshot(path=str(out / "upload.png"), full_page=True)
        touch = browser.new_context(
            viewport={"width": 390, "height": 844},
            is_mobile=True,
            has_touch=True,
            device_scale_factor=1,
        )
        mobile = touch.new_page()
        mobile.on("pageerror", lambda error: errors.append(str(error)))
        mobile.goto(url)
        mobile.wait_for_function("!document.getElementById('predict').disabled")
        box = mobile.locator("#drawing").bounding_box()
        assert box is not None
        cdp = touch.new_cdp_session(mobile)
        points = [(0.23, 0.2), (0.75, 0.2), (0.35, 0.8)]
        for i, (a, b) in enumerate(points):
            cdp.send(
                "Input.dispatchTouchEvent",
                {
                    "type": "touchStart" if i == 0 else "touchMove",
                    "touchPoints": [
                        {"x": box["x"] + a * box["width"], "y": box["y"] + b * box["height"]}
                    ],
                },
            )
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        data = base64.b64decode(
            mobile.locator("#drawing").evaluate("(c) => c.toDataURL()").split(",", 1)[1]
        )
        result = submit(mobile)
        parity(result, engine, data)
        rows["touch_drawing"] = {"intended": 7, "observed": result["digit"], "parity": True}
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        mobile.screenshot(path=str(out / "mobile.png"), full_page=True)
        rows["chromium_version"] = browser.version
        touch.close()
        browser.close()
    assert not errors, errors
    assert not external, external
    rows.update(undo=True, clear_blank_rejection=True, responsive=True, external_requests=external)
    return rows


def benchmark(port: int, data: bytes) -> dict[str, Any]:
    for _ in range(20):
        assert predict(port, data)[0] == 200
    times = []
    for _ in range(5):
        for _ in range(200):
            start = perf_counter()
            assert predict(port, data)[0] == 200
            times.append((perf_counter() - start) * 1000)
    result: dict[str, Any] = {
        "warmups": 20,
        "calls": len(times),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "latency_ms": times,
    }
    assert result["p95_ms"] < 250
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    assert not importlib.util.find_spec("tensorflow") and not importlib.util.find_spec("keras")
    data = load_mnist(args.archive)
    split = stratified_split(data.train_labels)
    index = int(next(i for i in split.validation if data.train_labels[i] == 7))
    external = Image.fromarray(255 - data.train_images[index]).resize((280, 280))
    image, jpeg = png(external), png(external, "JPEG")
    engine = load_engine(args.models)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        fixture = root / "fixture.png"
        fixture.write_bytes(image)
        with server(args.models, out / "server.log") as port:
            api = api_checks(port, engine, image, jpeg)
            cli = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "digitlab.web",
                        "--model-dir",
                        str(args.models),
                        "--predict",
                        str(fixture),
                    ],
                    text=True,
                )
            )
            parity(cli, engine, image)
            browser = browser_checks(port, engine, image, jpeg, out)
            timings = benchmark(port, image)
        fallback = load_engine(args.models, "fp32")
        with server(args.models, out / "fallback.log", "fp32") as port:
            status, _, result = predict(port, image)
            assert status == 200
            parity(result, fallback, image)
        with server(root, out / "missing.log") as port:
            assert request(port, "/api/v1/health")[0] == 200
            assert request(port, "/api/v1/ready")[0] == 503
            assert predict(port, image)[0] == 503
        (root / SPECS["int8"].filename).write_bytes(b"x" * SPECS["int8"].size)
        with server(root, out / "tampered.log") as port:
            assert request(port, "/api/v1/ready")[0] == 503
            assert predict(port, image)[0] == 503
    report = {
        "experiment": "interactive_application",
        "environment": metadata(),
        "model_sha256": SPECS["int8"].sha256,
        "dataset_sha256": data.sha256,
        "fixture_validation_index": index,
        "api": api,
        "browser": browser,
        "http_benchmark": timings,
        "cli_parity": True,
        "fp32_fallback_parity": True,
        "missing_unready": True,
        "tampered_unready": True,
        "tensorflow_present": False,
        "keras_present": False,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = {
        **report,
        "http_benchmark": {k: v for k, v in timings.items() if k != "latency_ms"},
    }
    print("WEB_APP_RESULT " + json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
