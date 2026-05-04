from __future__ import annotations

import base64
import io
import zipfile
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request

from daqc import ProcessingParams, process_image
from daqc.pipeline import load_image, rgb_to_png_bytes


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024


METHOD_INFO = {
    "Original": {
        "key": "original",
        "number": "01",
        "title": "Original",
        "badge": "Reference",
        "short": "Uploaded image used as the ground truth.",
        "detail": "All losses and quality metrics compare the processed outputs against this image.",
    },
    "Colour Quantized": {
        "key": "quantized",
        "number": "02",
        "title": "Colour Quantized",
        "badge": "Baseline A",
        "short": "Palette reduction only, without dithering.",
        "detail": "RGB MiniBatch K-means reduces the image to the requested palette size.",
    },
    "Normal Dithering": {
        "key": "dithered",
        "number": "03",
        "title": "Normal Dithering",
        "badge": "Baseline B",
        "short": "Standard Floyd-Steinberg dithering.",
        "detail": "Uses the same RGB palette as baseline A, then diffuses quantization error to nearby pixels.",
    },
    "Our DAQC Output": {
        "key": "daqc",
        "number": "04",
        "title": "Our DAQC Output",
        "badge": "Proposed",
        "short": "Dithering-aware colour quantization.",
        "detail": "Uses Lab-space palette learning, dither-aware palette refinement, edge-aware error diffusion, blue-noise perturbation, and residual compensation.",
    },
}


@app.get("/")
def index() -> str:
    return render_template("index.html", methods=METHOD_INFO)


@app.get("/health")
def health() -> Any:
    return jsonify({"ok": True})


@app.post("/api/process")
def process_api() -> Any:
    uploaded = request.files.get("image")
    if uploaded is None or uploaded.filename == "":
        return jsonify({"error": "Please upload an image first."}), 400

    try:
        params = ProcessingParams(
            colours=_form_int("colours", 32, 4, 128),
            max_side=_form_int("max_side", 640, 256, 1024),
            palette_rounds=_form_int("palette_rounds", 2, 0, 4),
            diffusion_strength=_form_float("diffusion_strength", 0.9, 0.55, 1.0),
            edge_guard=_form_float("edge_guard", 0.36, 0.0, 0.75),
            blue_noise=_form_float("blue_noise", 0.55, 0.0, 1.6),
            residual_compensation=_form_float("residual_compensation", 0.34, 0.0, 0.8),
            seed=_form_int("seed", 19, 0, 9999),
        )
        rgb = load_image(io.BytesIO(uploaded.read()), max_side=params.max_side)
        outputs = process_image(rgb, params)
    except Exception as exc:  # pragma: no cover - returned to UI.
        return jsonify({"error": f"Processing failed: {exc}"}), 500

    method_payload = [_method_payload(name, outputs[name]) for name in METHOD_INFO]
    table = [item for item in method_payload if item["metrics"] is not None]
    baseline_rows = [item for item in table if item["name"] != "Our DAQC Output"]
    daqc_row = next(item for item in table if item["name"] == "Our DAQC Output")
    dither_row = next(item for item in table if item["name"] == "Normal Dithering")
    best_baseline = min(baseline_rows, key=lambda item: item["metrics"]["perceptual_loss"])

    zip_base64 = _zip_outputs_base64(outputs)
    return jsonify(
        {
            "params": params.__dict__,
            "size": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
            "methods": method_payload,
            "summary": {
                "daqc_loss": daqc_row["metrics"]["perceptual_loss"],
                "daqc_ssim": daqc_row["metrics"]["ssim"],
                "best_baseline_name": best_baseline["title"],
                "best_baseline_loss": best_baseline["metrics"]["perceptual_loss"],
                "gain_vs_best": _percentage_gain(best_baseline["metrics"]["perceptual_loss"], daqc_row["metrics"]["perceptual_loss"]),
                "gain_vs_dither": _percentage_gain(dither_row["metrics"]["perceptual_loss"], daqc_row["metrics"]["perceptual_loss"]),
            },
            "zip": {
                "filename": "dithering_aware_quantization_outputs.zip",
                "base64": zip_base64,
            },
        }
    )


def _form_int(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(request.form.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _form_float(name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(request.form.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _method_payload(name: str, result: dict) -> dict:
    info = METHOD_INFO[name]
    png_bytes = rgb_to_png_bytes(result["image"])
    return {
        "name": name,
        "key": info["key"],
        "number": info["number"],
        "title": info["title"],
        "badge": info["badge"],
        "short": info["short"],
        "detail": info["detail"],
        "filename": _safe_filename(name),
        "image_base64": base64.b64encode(png_bytes).decode("ascii"),
        "palette": _palette_hex(result["palette"]),
        "unique_colours": int(result["unique_colours"]),
        "metrics": _clean_metrics(result["metrics"]),
    }


def _clean_metrics(metrics: dict | None) -> dict | None:
    if metrics is None:
        return None
    return {key: float(value) for key, value in metrics.items()}


def _palette_hex(palette: np.ndarray | None) -> list[str]:
    if palette is None:
        return []
    rgb8 = np.clip(palette * 255.0, 0, 255).astype(np.uint8)
    return ["#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b)) for r, g, b in rgb8]


def _zip_outputs_base64(outputs: dict) -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, result in outputs.items():
            if name == "Original":
                continue
            archive.writestr(_safe_filename(name), rgb_to_png_bytes(result["image"]))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _safe_filename(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_") + ".png"


def _percentage_gain(baseline: float, proposed: float) -> float:
    return 100.0 * (baseline - proposed) / max(baseline, 1e-6)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
