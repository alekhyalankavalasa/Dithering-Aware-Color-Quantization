from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from skimage import color, filters, metrics

try:
    from numba import njit
except ImportError:  # pragma: no cover - the pure Python fallback is correct but slower.
    def njit(*_args, **_kwargs):
        def decorator(function):
            return function

        return decorator


LAB_DISTANCE_WEIGHTS = np.array([1.15, 1.0, 1.0], dtype=np.float32)
RGB_DISTANCE_WEIGHTS = np.array([0.9, 1.0, 0.85], dtype=np.float32)


@dataclass(frozen=True)
class ProcessingParams:
    colours: int = 32
    max_side: int = 640
    palette_rounds: int = 2
    diffusion_strength: float = 0.9
    edge_guard: float = 0.36
    blue_noise: float = 0.55
    residual_compensation: float = 0.34
    seed: int = 19


def load_image(file_bytes: bytes, max_side: int) -> np.ndarray:
    image = Image.open(file_bytes).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    import io

    clipped = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(clipped, mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def process_image(rgb: np.ndarray, params: ProcessingParams) -> Dict[str, dict]:
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    lab = _rgb_to_lab(rgb)
    edge = _edge_map(rgb)

    baseline_rgb_palette = _fit_rgb_palette(rgb, params.colours, params.seed)
    quant_rgb, quant_labels = _quantize_rgb(rgb, baseline_rgb_palette)
    fs_rgb, fs_labels = _floyd_steinberg_rgb(rgb, baseline_rgb_palette)

    proposed_lab_palette = _fit_lab_palette(lab, edge, params.colours, params.seed)
    proposed_lab_palette = _refine_palette_for_diffusion(
        lab=lab,
        edge=edge,
        palette=proposed_lab_palette,
        rounds=params.palette_rounds,
        params=params,
    )
    first_pass_lab, first_labels = _perceptual_error_diffusion(lab, proposed_lab_palette, edge, params, pass_offset=0)
    corrected_lab = _low_frequency_precondition(lab, first_pass_lab, edge, params.residual_compensation)
    proposed_lab, proposed_labels = _perceptual_error_diffusion(
        corrected_lab,
        proposed_lab_palette,
        edge,
        params,
        pass_offset=37,
    )
    proposed_rgb = _lab_to_rgb(proposed_lab)
    proposed_palette_rgb = _lab_palette_to_rgb(proposed_lab_palette)

    outputs = {
        "Original": {
            "image": rgb,
            "palette": None,
            "labels": None,
            "description": "Reference",
        },
        "Colour Quantized": {
            "image": quant_rgb,
            "palette": baseline_rgb_palette,
            "labels": quant_labels,
            "description": "RGB MiniBatch K-means, no dithering",
        },
        "Normal Dithering": {
            "image": fs_rgb,
            "palette": baseline_rgb_palette,
            "labels": fs_labels,
            "description": "Standard Floyd-Steinberg on the same RGB palette",
        },
        "Our DAQC Output": {
            "image": proposed_rgb,
            "palette": proposed_palette_rgb,
            "labels": proposed_labels,
            "description": "Dither-aware palette refinement + perceptual edge-aware diffusion",
        },
    }

    for name, result in outputs.items():
        result["metrics"] = _quality_metrics(rgb, result["image"]) if name != "Original" else None
        if result["palette"] is not None:
            result["palette_strip"] = _palette_strip(result["palette"])
            result["unique_colours"] = int(np.unique((result["image"] * 255).astype(np.uint8).reshape(-1, 3), axis=0).shape[0])
        else:
            result["palette_strip"] = None
            result["unique_colours"] = int(np.unique((rgb * 255).astype(np.uint8).reshape(-1, 3), axis=0).shape[0])

    return outputs


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    return color.rgb2lab(np.clip(rgb, 0.0, 1.0)).astype(np.float32)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(color.lab2rgb(_clip_lab(lab)).astype(np.float32), 0.0, 1.0)


def _lab_palette_to_rgb(palette_lab: np.ndarray) -> np.ndarray:
    return _lab_to_rgb(palette_lab.reshape(1, -1, 3)).reshape(-1, 3)


def _rgb_palette_to_lab(palette_rgb: np.ndarray) -> np.ndarray:
    return _rgb_to_lab(palette_rgb.reshape(1, -1, 3)).reshape(-1, 3)


def _clip_lab(lab: np.ndarray) -> np.ndarray:
    clipped = np.asarray(lab, dtype=np.float32).copy()
    clipped[..., 0] = np.clip(clipped[..., 0], 0.0, 100.0)
    clipped[..., 1] = np.clip(clipped[..., 1], -128.0, 127.0)
    clipped[..., 2] = np.clip(clipped[..., 2], -128.0, 127.0)
    return clipped


def _edge_map(rgb: np.ndarray) -> np.ndarray:
    gray = color.rgb2gray(rgb)
    sobel = filters.sobel(gray).astype(np.float32)
    if float(sobel.max()) <= 1e-7:
        return np.zeros_like(sobel, dtype=np.float32)
    edge = sobel / (np.percentile(sobel, 97.5) + 1e-6)
    edge = np.clip(edge, 0.0, 1.0)
    return cv2.GaussianBlur(edge, ksize=(0, 0), sigmaX=0.85).astype(np.float32)


def _blue_noise(shape: Tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, shape).astype(np.float32)
    low = cv2.GaussianBlur(white, ksize=(0, 0), sigmaX=1.15)
    blue = white - low
    blue = blue - float(blue.mean())
    std = float(blue.std())
    if std > 1e-6:
        blue = blue / std
    return blue.astype(np.float32)


def _weighted_sample_indices(weights: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    flat_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    total = float(flat_weights.sum())
    n = flat_weights.size
    if n <= max_samples:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    if total <= 1e-12:
        return rng.choice(n, size=max_samples, replace=False)
    probability = flat_weights / total
    return rng.choice(n, size=max_samples, replace=False, p=probability)


def _fit_rgb_palette(rgb: np.ndarray, colours: int, seed: int) -> np.ndarray:
    flat = rgb.reshape(-1, 3)
    k = max(2, min(int(colours), flat.shape[0]))
    indices = _weighted_sample_indices(np.ones(flat.shape[0], dtype=np.float32), min(90000, flat.shape[0]), seed)
    sample = flat[indices]
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        n_init=4,
        batch_size=4096,
        max_iter=140,
        reassignment_ratio=0.01,
    )
    model.fit(sample)
    return np.clip(model.cluster_centers_.astype(np.float32), 0.0, 1.0)


def _fit_lab_palette(lab: np.ndarray, edge: np.ndarray, colours: int, seed: int) -> np.ndarray:
    flat = lab.reshape(-1, 3)
    chroma = np.linalg.norm(flat[:, 1:3], axis=1)
    chroma = chroma / (np.percentile(chroma, 98.0) + 1e-6)
    weights = 1.0 + 1.7 * edge.reshape(-1) + 0.35 * np.clip(chroma, 0.0, 1.5)
    k = max(2, min(int(colours), flat.shape[0]))
    indices = _weighted_sample_indices(weights, min(100000, flat.shape[0]), seed + 11)
    sample = flat[indices]
    sample_weights = weights[indices]
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed + 11,
        n_init=4,
        batch_size=4096,
        max_iter=160,
        reassignment_ratio=0.01,
    )
    model.fit(sample, sample_weight=sample_weights)
    palette = model.cluster_centers_.astype(np.float32)
    return _gamut_map_palette(palette)


def _gamut_map_palette(palette_lab: np.ndarray) -> np.ndarray:
    rgb = _lab_palette_to_rgb(palette_lab)
    lab = _rgb_palette_to_lab(rgb)
    order = np.argsort(lab[:, 0])
    return lab[order].astype(np.float32)


def _quantize_rgb(rgb: np.ndarray, palette: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    flat = rgb.reshape(-1, 3)
    labels = _nearest_palette_batch(flat, palette, RGB_DISTANCE_WEIGHTS)
    output = palette[labels].reshape(rgb.shape)
    return output.astype(np.float32), labels.reshape(rgb.shape[:2])


def _nearest_palette_batch(values: np.ndarray, palette: np.ndarray, weights: np.ndarray, chunk: int = 70000) -> np.ndarray:
    labels = np.empty(values.shape[0], dtype=np.int32)
    weighted_palette = palette.astype(np.float32)
    for start in range(0, values.shape[0], chunk):
        stop = min(start + chunk, values.shape[0])
        diff = values[start:stop, None, :] - weighted_palette[None, :, :]
        dist = np.sum(diff * diff * weights.reshape(1, 1, 3), axis=2)
        labels[start:stop] = np.argmin(dist, axis=1)
    return labels


def _nearest_palette_index(value: np.ndarray, palette: np.ndarray, weights: np.ndarray) -> int:
    diff = palette - value.reshape(1, 3)
    dist = np.sum(diff * diff * weights.reshape(1, 3), axis=1)
    return int(np.argmin(dist))


@njit(cache=True)
def _clip_scalar(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


@njit(cache=True)
def _nearest_palette_index_kernel(v0: float, v1: float, v2: float, palette: np.ndarray, weights: np.ndarray) -> int:
    best = 0
    d0 = palette[0, 0] - v0
    d1 = palette[0, 1] - v1
    d2 = palette[0, 2] - v2
    best_distance = d0 * d0 * weights[0] + d1 * d1 * weights[1] + d2 * d2 * weights[2]
    for index in range(1, palette.shape[0]):
        d0 = palette[index, 0] - v0
        d1 = palette[index, 1] - v1
        d2 = palette[index, 2] - v2
        distance = d0 * d0 * weights[0] + d1 * d1 * weights[1] + d2 * d2 * weights[2]
        if distance < best_distance:
            best_distance = distance
            best = index
    return best


@njit(cache=True)
def _floyd_steinberg_rgb_kernel(rgb: np.ndarray, palette: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    height = rgb.shape[0]
    width = rgb.shape[1]
    work = rgb.copy()
    output = np.empty_like(work)
    labels = np.empty((height, width), dtype=np.int32)

    for y in range(height):
        if y % 2 == 0:
            x = 0
            stop = width
            step = 1
        else:
            x = width - 1
            stop = -1
            step = -1

        while x != stop:
            old0 = _clip_scalar(work[y, x, 0], -0.25, 1.25)
            old1 = _clip_scalar(work[y, x, 1], -0.25, 1.25)
            old2 = _clip_scalar(work[y, x, 2], -0.25, 1.25)
            idx = _nearest_palette_index_kernel(
                _clip_scalar(old0, 0.0, 1.0),
                _clip_scalar(old1, 0.0, 1.0),
                _clip_scalar(old2, 0.0, 1.0),
                palette,
                weights,
            )
            new0 = palette[idx, 0]
            new1 = palette[idx, 1]
            new2 = palette[idx, 2]
            output[y, x, 0] = new0
            output[y, x, 1] = new1
            output[y, x, 2] = new2
            labels[y, x] = idx

            err0 = _clip_scalar(old0 - new0, -0.35, 0.35)
            err1 = _clip_scalar(old1 - new1, -0.35, 0.35)
            err2 = _clip_scalar(old2 - new2, -0.35, 0.35)

            if step == 1:
                if x + 1 < width:
                    _add_rgb_error(work, y, x + 1, err0, err1, err2, 7.0 / 16.0)
                if y + 1 < height:
                    if x - 1 >= 0:
                        _add_rgb_error(work, y + 1, x - 1, err0, err1, err2, 3.0 / 16.0)
                    _add_rgb_error(work, y + 1, x, err0, err1, err2, 5.0 / 16.0)
                    if x + 1 < width:
                        _add_rgb_error(work, y + 1, x + 1, err0, err1, err2, 1.0 / 16.0)
            else:
                if x - 1 >= 0:
                    _add_rgb_error(work, y, x - 1, err0, err1, err2, 7.0 / 16.0)
                if y + 1 < height:
                    if x + 1 < width:
                        _add_rgb_error(work, y + 1, x + 1, err0, err1, err2, 3.0 / 16.0)
                    _add_rgb_error(work, y + 1, x, err0, err1, err2, 5.0 / 16.0)
                    if x - 1 >= 0:
                        _add_rgb_error(work, y + 1, x - 1, err0, err1, err2, 1.0 / 16.0)

            x += step
    return output, labels


@njit(cache=True)
def _add_rgb_error(work: np.ndarray, y: int, x: int, err0: float, err1: float, err2: float, coefficient: float) -> None:
    work[y, x, 0] = _clip_scalar(work[y, x, 0] + err0 * coefficient, -0.25, 1.25)
    work[y, x, 1] = _clip_scalar(work[y, x, 1] + err1 * coefficient, -0.25, 1.25)
    work[y, x, 2] = _clip_scalar(work[y, x, 2] + err2 * coefficient, -0.25, 1.25)


@njit(cache=True)
def _perceptual_error_diffusion_kernel(
    lab: np.ndarray,
    palette: np.ndarray,
    edge: np.ndarray,
    blue: np.ndarray,
    weights: np.ndarray,
    diffusion_strength: float,
    edge_guard: float,
    blue_noise: float,
) -> Tuple[np.ndarray, np.ndarray]:
    height = lab.shape[0]
    width = lab.shape[1]
    work = lab.copy()
    output = np.empty_like(work)
    labels = np.empty((height, width), dtype=np.int32)

    for y in range(height):
        if y % 2 == 0:
            x = 0
            stop = width
            step = 1
        else:
            x = width - 1
            stop = -1
            step = -1

        while x != stop:
            edge_value = edge[y, x]
            blue_scale = blue_noise * (0.18 + 0.82 * (1.0 - edge_value))
            jitter = blue[y, x] * blue_scale

            target0 = _clip_scalar(work[y, x, 0] + 0.9 * jitter, 0.0, 100.0)
            target1 = _clip_scalar(work[y, x, 1] + 0.34 * jitter, -128.0, 127.0)
            target2 = _clip_scalar(work[y, x, 2] - 0.26 * jitter, -128.0, 127.0)
            idx = _nearest_palette_index_kernel(target0, target1, target2, palette, weights)

            new0 = palette[idx, 0]
            new1 = palette[idx, 1]
            new2 = palette[idx, 2]
            output[y, x, 0] = new0
            output[y, x, 1] = new1
            output[y, x, 2] = new2
            labels[y, x] = idx

            old0 = _clip_scalar(work[y, x, 0], 0.0, 100.0)
            old1 = _clip_scalar(work[y, x, 1], -128.0, 127.0)
            old2 = _clip_scalar(work[y, x, 2], -128.0, 127.0)
            err0 = old0 - new0
            err1 = old1 - new1
            err2 = old2 - new2
            cap = 24.0 - 9.0 * edge_value
            norm = (err0 * err0 + err1 * err1 + err2 * err2) ** 0.5
            if norm > cap:
                scale = cap / (norm + 1e-6)
                err0 *= scale
                err1 *= scale
                err2 *= scale

            local_strength = diffusion_strength * (1.0 - edge_guard * edge_value)
            if step == 1:
                if x + 1 < width:
                    _add_lab_error(work, y, x + 1, err0, err1, err2, (7.0 / 16.0) * local_strength)
                if y + 1 < height:
                    if x - 1 >= 0:
                        _add_lab_error(work, y + 1, x - 1, err0, err1, err2, (3.0 / 16.0) * local_strength)
                    _add_lab_error(work, y + 1, x, err0, err1, err2, (5.0 / 16.0) * local_strength)
                    if x + 1 < width:
                        _add_lab_error(work, y + 1, x + 1, err0, err1, err2, (1.0 / 16.0) * local_strength)
            else:
                if x - 1 >= 0:
                    _add_lab_error(work, y, x - 1, err0, err1, err2, (7.0 / 16.0) * local_strength)
                if y + 1 < height:
                    if x + 1 < width:
                        _add_lab_error(work, y + 1, x + 1, err0, err1, err2, (3.0 / 16.0) * local_strength)
                    _add_lab_error(work, y + 1, x, err0, err1, err2, (5.0 / 16.0) * local_strength)
                    if x - 1 >= 0:
                        _add_lab_error(work, y + 1, x - 1, err0, err1, err2, (1.0 / 16.0) * local_strength)

            x += step
    return output, labels


@njit(cache=True)
def _add_lab_error(work: np.ndarray, y: int, x: int, err0: float, err1: float, err2: float, coefficient: float) -> None:
    work[y, x, 0] = _clip_scalar(work[y, x, 0] + err0 * coefficient, 0.0, 100.0)
    work[y, x, 1] = _clip_scalar(work[y, x, 1] + err1 * coefficient, -128.0, 127.0)
    work[y, x, 2] = _clip_scalar(work[y, x, 2] + err2 * coefficient, -128.0, 127.0)


def _floyd_steinberg_rgb(rgb: np.ndarray, palette: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return _floyd_steinberg_rgb_kernel(
        rgb.astype(np.float32),
        palette.astype(np.float32),
        RGB_DISTANCE_WEIGHTS.astype(np.float32),
    )


def _refine_palette_for_diffusion(
    lab: np.ndarray,
    edge: np.ndarray,
    palette: np.ndarray,
    rounds: int,
    params: ProcessingParams,
) -> np.ndarray:
    if rounds <= 0:
        return _gamut_map_palette(palette)

    refined = palette.astype(np.float32).copy()
    base_weights = (1.0 + 1.55 * edge).astype(np.float32)
    for round_index in range(rounds):
        temp_params = ProcessingParams(
            colours=params.colours,
            max_side=params.max_side,
            palette_rounds=0,
            diffusion_strength=max(0.72, params.diffusion_strength - 0.05),
            edge_guard=params.edge_guard,
            blue_noise=0.0,
            residual_compensation=0.0,
            seed=params.seed + round_index * 13,
        )
        dithered, labels = _perceptual_error_diffusion(lab, refined, edge, temp_params, pass_offset=round_index)
        residual = lab - dithered
        residual_energy = cv2.GaussianBlur(np.linalg.norm(residual, axis=2).astype(np.float32), ksize=(0, 0), sigmaX=2.1)
        residual_energy = residual_energy / (np.percentile(residual_energy, 96.0) + 1e-6)
        weights = base_weights * (1.0 + 0.42 * np.clip(residual_energy, 0.0, 2.0))

        sums = np.zeros_like(refined, dtype=np.float64)
        counts = np.zeros(refined.shape[0], dtype=np.float64)
        flat_lab = lab.reshape(-1, 3)
        flat_labels = labels.reshape(-1)
        flat_weights = weights.reshape(-1)
        np.add.at(sums, flat_labels, flat_lab * flat_weights[:, None])
        np.add.at(counts, flat_labels, flat_weights)

        candidate = refined.copy()
        valid = counts > 1e-6
        candidate[valid] = (sums[valid] / counts[valid, None]).astype(np.float32)
        blend = 0.46 if round_index == 0 else 0.34
        refined = _gamut_map_palette((1.0 - blend) * refined + blend * candidate)
    return refined


def _perceptual_error_diffusion(
    lab: np.ndarray,
    palette: np.ndarray,
    edge: np.ndarray,
    params: ProcessingParams,
    pass_offset: int,
) -> Tuple[np.ndarray, np.ndarray]:
    height, width, _ = lab.shape
    blue = _blue_noise((height, width), params.seed + pass_offset)
    return _perceptual_error_diffusion_kernel(
        lab.astype(np.float32),
        palette.astype(np.float32),
        edge.astype(np.float32),
        blue.astype(np.float32),
        LAB_DISTANCE_WEIGHTS.astype(np.float32),
        float(params.diffusion_strength),
        float(params.edge_guard),
        float(params.blue_noise),
    )


def _low_frequency_precondition(
    reference_lab: np.ndarray,
    first_pass_lab: np.ndarray,
    edge: np.ndarray,
    strength: float,
) -> np.ndarray:
    if strength <= 1e-6:
        return reference_lab.copy()
    ref_low = cv2.GaussianBlur(reference_lab.astype(np.float32), ksize=(0, 0), sigmaX=3.4)
    out_low = cv2.GaussianBlur(first_pass_lab.astype(np.float32), ksize=(0, 0), sigmaX=3.4)
    residual = ref_low - out_low
    mask = 0.44 + 0.56 * (1.0 - edge)
    corrected = reference_lab + residual * mask[..., None] * float(strength)
    return _clip_lab(corrected)


def _quality_metrics(reference_rgb: np.ndarray, output_rgb: np.ndarray) -> Dict[str, float]:
    reference_rgb = np.clip(reference_rgb.astype(np.float32), 0.0, 1.0)
    output_rgb = np.clip(output_rgb.astype(np.float32), 0.0, 1.0)
    mse = float(np.mean((reference_rgb - output_rgb) ** 2))
    rmse = float(np.sqrt(mse) * 255.0)
    psnr = float(99.0 if mse <= 1e-12 else 20.0 * np.log10(1.0 / np.sqrt(mse)))
    win_size = _ssim_window(reference_rgb.shape[0], reference_rgb.shape[1])
    ssim = float(
        metrics.structural_similarity(
            reference_rgb,
            output_rgb,
            channel_axis=-1,
            data_range=1.0,
            win_size=win_size,
        )
    )

    reference_lab = _rgb_to_lab(reference_rgb)
    output_lab = _rgb_to_lab(output_rgb)
    delta_e = color.deltaE_ciede2000(reference_lab, output_lab)
    mean_delta_e = float(np.mean(delta_e))
    p95_delta_e = float(np.percentile(delta_e, 95))

    ref_low = cv2.GaussianBlur(reference_lab.astype(np.float32), ksize=(0, 0), sigmaX=1.45)
    out_low = cv2.GaussianBlur(output_lab.astype(np.float32), ksize=(0, 0), sigmaX=1.45)
    low_delta_e = float(np.mean(color.deltaE_ciede2000(ref_low, out_low)))

    # Dithered images intentionally trade pixelwise similarity for high-frequency
    # texture. This score emphasizes the low-frequency colour reconstruction that
    # the eye blends back together, while still penalizing excessive raw colour error.
    perceptual_loss = float(0.78 * low_delta_e + 0.20 * mean_delta_e + 0.02 * (100.0 * (1.0 - ssim)))
    return {
        "perceptual_loss": perceptual_loss,
        "mse": mse,
        "rmse_255": rmse,
        "psnr": psnr,
        "ssim": ssim,
        "mean_delta_e00": mean_delta_e,
        "p95_delta_e00": p95_delta_e,
        "lowfreq_delta_e00": low_delta_e,
    }


def _ssim_window(height: int, width: int) -> int:
    smallest = min(height, width)
    if smallest >= 7:
        return 7
    if smallest % 2 == 1:
        return smallest
    return max(3, smallest - 1)


def _palette_strip(palette_rgb: np.ndarray, swatch_width: int = 18, swatch_height: int = 24) -> np.ndarray:
    palette = np.clip(palette_rgb, 0.0, 1.0)
    order = np.argsort(_rgb_palette_to_lab(palette)[:, 0])
    ordered = palette[order]
    strip = np.repeat(ordered[np.newaxis, :, :], swatch_height, axis=0)
    strip = np.repeat(strip, swatch_width, axis=1)
    return strip.astype(np.float32)
