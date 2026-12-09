"""Build the technical report and publication figures from committed measurements."""

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NAVY = "#182638"
TEAL = "#17665d"


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((ROOT / "reports" / name / "results.json").read_text())
    return data


def figures(out: Path) -> list[tuple[str, float]]:
    opt, lite = load("optimization"), load("lightweight")
    exp = {r["experiment"]: r for r in opt["results"]}
    runtime = next(r for r in lite["results"] if r["experiment"] == "lite_runtime")
    rows = [
        ("Linear SVC", exp["svm"]["svc"]["test"]["accuracy"]),
        ("Library KNN", exp["full_knn"]["library"]["test"]["accuracy"]),
        ("PCA-128 KNN", exp["pca"]["selected"]["test"]["accuracy"]),
        ("HOG + LinearSVC", exp["svm"]["hog"]["selected"]["test"]["accuracy"]),
        ("CNN FP32", runtime["models"]["fp32"]["test"]["accuracy"]),
        ("CNN INT8-300", runtime["models"]["int8_300"]["test"]["accuracy"]),
    ]
    plt = importlib.import_module("matplotlib.pyplot")
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    ax.barh([n for n, _ in rows], [100 * v for _, v in rows], color=TEAL)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Official MNIST test accuracy (%)")
    for i, (_, value) in enumerate(rows):
        ax.text(value * 100 + 0.7, i, f"{value:.2%}", va="center", color=NAVY, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(out / f"accuracy.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    boxes = [
        (1.0, 2.2, "Draw / upload"),
        (3.6, 2.2, "Canonicalize\n28 x 28"),
        (6.2, 2.2, "Conv 32 / pool\nConv 64 / pool"),
        (8.8, 2.2, "Dense 10\nsoftmax"),
        (3.6, 0.7, "Local Python\nLiteRT INT8"),
        (6.2, 0.7, "Static browser\nFP32 weights"),
        (8.8, 0.7, "Digit, scores\npreview / timing"),
    ]
    for x, y, title in boxes:
        ax.text(
            x,
            y,
            title,
            ha="center",
            va="center",
            fontsize=10,
            color=NAVY,
            bbox={"boxstyle": "round,pad=0.6", "fc": "#eef5f3", "ec": TEAL},
        )
    for x in (1.0, 3.6, 6.2):
        ax.annotate("", (x + 1.75, 2.2), (x + 0.9, 2.2), arrowprops={"arrowstyle": "->"})
    ax.annotate("", (3.6, 1.22), (3.6, 1.68), arrowprops={"arrowstyle": "->"})
    ax.annotate("", (6.2, 1.22), (6.2, 1.68), arrowprops={"arrowstyle": "->"})
    ax.annotate("", (7.85, 0.7), (7.15, 0.7), arrowprops={"arrowstyle": "->"})
    ax.annotate("", (5.25, 0.7), (4.55, 0.7), arrowprops={"arrowstyle": "->"})
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(out / f"architecture.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return rows


def report(out: Path, rows: list[tuple[str, float]]) -> None:
    docx = importlib.import_module("docx")
    shared = importlib.import_module("docx.shared")
    doc = docx.Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = shared.Inches(0.72)
    sec.left_margin = sec.right_margin = shared.Inches(0.78)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = shared.Pt(10.5)
    normal.paragraph_format.space_after = shared.Pt(7)
    for style in ("Title", "Heading 1", "Heading 2"):
        doc.styles[style].font.name = "Calibri"
        doc.styles[style].font.color.rgb = shared.RGBColor.from_string("17665D")
    sec.header.paragraphs[0].text = "DIGITLAB  /  TECHNICAL PROJECT REPORT"
    sec.footer.paragraphs[0].text = "Repository 01   |   v0.1.0 research reference"
    rc = load("release")
    lite = load("lightweight")
    doc.add_heading("DigitLab", 0)
    doc.add_paragraph("Handwritten digit recognition and algorithm optimization")
    doc.add_paragraph("Technical project report | Published reference v0.1.0")
    doc.add_heading("Executive summary", 1)
    doc.add_paragraph(
        "DigitLab modernizes an academic digit recognition project into a reproducible "
        "research framework and offline-capable local application. Classical experiments "
        "compare exact KNN selection, PCA and linear SVM variants; a compact CNN is "
        "converted to FP32, FP16 and INT8 representations."
    )
    table = doc.add_table(rows=1, cols=2)
    table.style = "Light Shading Accent 1"
    table.rows[0].cells[0].text = "Verified result"
    table.rows[0].cells[1].text = "Value"
    for label, value in (
        ("Selected INT8 test accuracy", f"{lite['selected_model']['test_accuracy']:.2%}"),
        ("INT8 model bytes", str(lite["selected_model"]["bytes"])),
        ("Release candidate regression tests", str(rc["regression"]["passed"])),
        ("Statement coverage", f"{rc['regression']['coverage']['percent']:.2f}%"),
        ("Local HTTP P95", f"{rc['application']['http_benchmark']['p95_ms']:.3f} ms"),
    ):
        cells = table.add_row().cells
        cells[0].text, cells[1].text = label, value
    doc.add_heading("Scope and methodology", 1)
    doc.add_paragraph(
        "MNIST: 48,000 fit, 6,000 validation, 6,000 reserved calibration; "
        "10,000 official test images. Data hashes and split seeds are pinned. "
        "Selection uses validation, and historical test-informed KNN selection is disclosed. "
        "Different experiments ran on different CI processors."
    )
    doc.add_picture(str(out / "architecture.png"), width=shared.Inches(6.6))
    doc.add_paragraph("Figure 1. Deployment paths share the original CNN architecture.")
    doc.add_page_break()
    doc.add_heading("Algorithm and model results", 1)
    doc.add_picture(str(out / "accuracy.png"), width=shared.Inches(6.6))
    doc.add_paragraph("Figure 2. Recorded official MNIST test accuracy, not browser accuracy.")
    doc.add_heading("DSA and deployment trade-offs", 2)
    doc.add_paragraph(
        "The blocked exact KNN was 103.76x faster than naive on the paired subset, "
        "but slower than scikit-learn on the full fit. Top-K prefix reuse was 6.02x "
        "faster. Raw LinearSVC failed its accuracy gate; HOG + LinearSVC improved "
        "accuracy to 98.73%. INT8 reduced the FP32 model file by 71.16%, "
        "with a 0.02 percentage-point test accuracy loss. INT8 was slower than FP32 "
        "on the recorded reference CPU."
    )
    doc.add_heading("Engineering and validation", 2)
    doc.add_paragraph(
        "The original files are preserved byte-for-byte. Locked Python 3.11 profiles, "
        "strict typing, formatting, tests, checksummed model assets, and bounded "
        "loopback API controls support reproducibility. RC1 audit found zero known "
        "vulnerabilities in 72 audited Python packages after a targeted Pillow update; "
        "this is a point-in-time result, not a security certification."
    )
    doc.add_page_break()
    doc.add_heading("Browser demonstration", 1)
    evidence_path = out / "browser-evidence.json"
    if evidence_path.exists():
        evidence = json.loads(evidence_path.read_text())
        p = evidence["canonical_parity"]
        doc.add_paragraph(
            f"Actual browser verification: {p['count']} reserved canonical examples, "
            f"{p['agreement']:.2%} native FP32 prediction agreement, "
            f"maximum absolute score error {p['max_absolute_score_error']:.7g}. "
            "Mouse, emulated touch, PNG and JPEG functional checks passed. "
            "No external requests were recorded in these tests."
        )
    else:
        doc.add_paragraph("Browser verification is pending; no online test result is claimed.")
    screenshot = out / "desktop.png"
    if screenshot.exists():
        doc.add_picture(str(screenshot), width=shared.Inches(5.4))
        doc.add_paragraph("Figure 3. Actual browser verification screenshot.")
    doc.add_heading("Limitations and provenance", 1)
    doc.add_paragraph(
        "Scores are uncalibrated. Single-digit input only; no reliable OOD or "
        "multiple-digit detection, independent handwriting evaluation, physical-device "
        "or comprehensive accessibility/security certification. Browser Canvas resampling "
        "is not pixel-identical to Pillow Lanczos. MIT software; separate model notice "
        "and MNIST CC BY-SA 3.0 attribution. No raw dataset is distributed."
    )
    doc.add_paragraph(
        "Evidence: reports/optimization/results.json (run 48365211898); "
        "reports/lightweight/results.json (48368904007); reports/release/results.json "
        "(48376983789). Repository: github.com/ManoharVit/"
        "Digits-Recognition-System-using-MachineLearning. "
        "Dataset terms: https://keras.io/api/datasets/mnist/."
    )
    doc.save(str(out / "report.docx"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = figures(args.output)
    if not args.figures_only:
        report(args.output, rows)


if __name__ == "__main__":
    main()
