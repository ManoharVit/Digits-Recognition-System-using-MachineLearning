"""Verify numerical and interactive behavior of a static Pages preview."""

import argparse
import importlib
import json
import socket
import subprocess
import sys
from pathlib import Path
from time import sleep
from typing import Any


def check(site: Path, evidence: Path) -> dict[str, Any]:
    reference = json.loads((evidence / "reference.json").read_text())
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # Serve a project subpath, matching the GitHub Pages URL layout.
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "http.server",
            str(port),
            "--bind",
            "127.0.0.1",
            "--directory",
            str(site.parent),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/{site.name}/"
    playwright = importlib.import_module("playwright.sync_api")
    results: dict[str, Any] = {}
    errors: list[str] = []
    external: list[str] = []
    try:
        sleep(0.5)
        with playwright.sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1200, "height": 900})
            page.on("pageerror", lambda e: errors.append(str(e)))

            def track(req: Any) -> None:
                if not req.url.startswith((url, "data:", "blob:")):
                    external.append(req.url)

            page.on("request", track)
            page.goto(url)
            page.wait_for_function("!document.getElementById('predict').disabled")
            parity = page.evaluate(
                """async (reference) => {
                  const {checkedWeights,scores,argmax} = await import('./cnn.js');
                  const w=checkedWeights(await (await fetch('weights.json')).json());
                  let match=0,maxError=0,correct=0;
                  const start=performance.now();
                  reference.pixels.forEach((p,i)=>{
                    const actual=scores(p,w), expected=reference.scores[i];
                    if(argmax(actual)===argmax(expected))match++;
                    if(argmax(actual)===reference.labels[i])correct++;
                    actual.forEach((v,j)=>maxError=Math.max(maxError,Math.abs(v-expected[j])));
                  });
                  return {count:reference.pixels.length,agreement:match/reference.pixels.length,
                    max_absolute_score_error:maxError,correct,elapsed_ms:performance.now()-start};
                }""",
                reference,
            )
            assert parity["count"] == 100 and parity["agreement"] >= 0.99
            assert parity["max_absolute_score_error"] <= 0.001
            results["canonical_parity"] = parity

            def submit(p: Any) -> str:
                p.locator("#predict").click()
                p.wait_for_function(
                    "document.getElementById('message').textContent.startsWith('Prediction complete')"
                    " || document.getElementById('message').textContent.startsWith('Uncertain result')"
                )
                assert p.locator("#scores meter").count() == 10
                return str(p.locator("#digit").inner_text())

            box = page.locator("#drawing").bounding_box()
            assert box is not None
            x, y = box["x"], box["y"]
            page.mouse.move(x + 60, y + 55)
            page.mouse.down()
            page.mouse.move(x + 210, y + 55, steps=8)
            page.mouse.move(x + 100, y + 225, steps=10)
            page.mouse.up()
            assert submit(page) == "7"
            results["mouse"] = 7
            page.screenshot(path=str(site / "desktop.png"), full_page=True)
            page.locator("#undo").click()
            assert page.locator("#undo").is_disabled()
            page.locator("#clear").click()
            page.locator("#predict").click()
            page.wait_for_function(
                "document.getElementById('message').textContent.includes('clear single digit')"
            )
            results["undo_clear_blank"] = True
            page.locator("#upload-mode").click()
            for ext in ("png", "jpg"):
                page.locator("#image-file").set_input_files(str(evidence / f"fixture.{ext}"))
                assert submit(page) == "7"
                results[f"upload_{ext}"] = 7
            page.locator("#image-file").set_input_files(
                {"name": "bad.png", "mimeType": "image/png", "buffer": b"not a png"}
            )
            page.locator("#predict").click()
            page.wait_for_function(
                "document.getElementById('message').textContent.includes('Invalid or oversized')"
            )
            results["invalid_upload_rejected"] = True
            mobile_context = browser.new_context(
                viewport={"width": 390, "height": 844},
                is_mobile=True,
                has_touch=True,
                device_scale_factor=1,
            )
            mobile = mobile_context.new_page()
            mobile.on("request", track)
            mobile.on("pageerror", lambda e: errors.append(str(e)))
            mobile.goto(url)
            mobile.wait_for_function("!document.getElementById('predict').disabled")
            box = mobile.locator("#drawing").bounding_box()
            assert box is not None
            cdp = mobile_context.new_cdp_session(mobile)
            for i, (a, b) in enumerate(((0.23, 0.2), (0.75, 0.2), (0.35, 0.8))):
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
            assert submit(mobile) == "7"
            assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            results["touch"] = 7
            results["responsive"] = True
            mobile.screenshot(path=str(site / "mobile.png"), full_page=True)
            results["chromium"] = browser.version
            mobile_context.close()
            browser.close()
        assert not external and not errors, (external, errors)
        results.update(external_requests=external, page_errors=errors, upload_to_server=False)
        (site / "browser-evidence.json").write_text(json.dumps(results, indent=2) + "\n")
        return results
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    print("PORTFOLIO_BROWSER_RESULT " + json.dumps(check(args.site, args.evidence)))


if __name__ == "__main__":
    main()
