"""estimación del detalle aparente y ajuste de resolución de los recortes"""

import math

import cv2
import numpy as np
from PIL import Image


def sharpness(rgb):
    """compara la curvatura de los bordes con su contraste local"""
    if min(rgb.shape[:2]) < 8:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gray = cv2.GaussianBlur(gray, (3, 3), 0.5)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8
    gradient = dx * dx + dy * dy
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=1)
    interior = np.zeros(gray.shape, dtype=bool)
    interior[2:-2, 2:-2] = True
    threshold = max(float(np.quantile(gradient[interior], 0.8)), 1e-6)
    edges = interior & (gradient > threshold)
    if edges.sum() < 16:
        return None
    score = float(np.sqrt(np.mean(laplacian[edges] ** 2) / np.mean(gradient[edges])))
    return score if score > 1e-6 else None


def pixel_grid(rgb, confidence=0.55):
    """detecta bloques repetidos claros y evita asumir una cuadrícula en texturas naturales"""
    best = (0.0, 1)
    for axis in (0, 1):
        differences = np.abs(np.diff(rgb.astype(np.float32), axis=axis)).mean(axis=2)
        profile = differences.mean(axis=1 - axis)
        if not len(profile) or profile.mean() < 0.2:
            continue
        for period in range(2, 7):
            if len(profile) < period * 8:
                continue
            phases = np.array([profile[index::period].mean() for index in range(period)])
            peak = float(phases.max())
            rest = float((phases.sum() - peak) / (period - 1))
            score = (peak - rest) / (peak + rest + 1e-6)
            if score > best[0]:
                best = (score, period)
    return {"pixels": best[1] if best[0] >= confidence else 1, "confidence": best[0]}


def reference_detail(image, annotations):
    """mide los parásitos originales antes del borrado para evitar el suavizado de lama"""
    measurements = []
    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        bounds = (max(0, math.floor(x)), max(0, math.floor(y)),
                  min(image.width, math.ceil(x + width)), min(image.height, math.ceil(y + height)))
        crop = np.asarray(image.crop(bounds).convert("RGB"))
        score = sharpness(crop)
        if score is not None:
            measurements.append({"annotation_id": annotation["id"], "sharpness": score, **pixel_grid(crop)})
    if not measurements:
        return None
    return {
        "sharpness": float(np.median([record["sharpness"] for record in measurements])),
        "pixel_size": int(round(float(np.median([record["pixels"] for record in measurements])))),
        "measurements": measurements, "source": "original_objects_before_inpainting",
    }


def resample_rgb(rgb, factor, sigma=0, nearest=False):
    size = (max(1, round(rgb.shape[1] * factor)), max(1, round(rgb.shape[0] * factor)))
    result = rgb.copy()
    if size != (rgb.shape[1], rgb.shape[0]):
        result = cv2.resize(result, size, interpolation=cv2.INTER_AREA)
        result = cv2.resize(result, (rgb.shape[1], rgb.shape[0]),
                            interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
    if sigma > 0:
        result = cv2.GaussianBlur(result, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return result, size


def match_detail(cutout, settings):
    """reduce el detalle solo cuando el recorte supera la referencia del destino"""
    reference = settings.get("reference")
    rgb = np.asarray(cutout.convert("RGB"))
    source_score = sharpness(rgb)
    metadata = {"enabled": True, "mode": "match_reference", "applied": False,
                "source_sharpness": source_score, "reference": reference}
    if reference is None or source_score is None:
        return cutout, {**metadata, "reason": "no_reliable_detail_reference"}
    target_score = reference["sharpness"]
    nearest = reference["pixel_size"] > 1
    if not nearest and source_score <= target_score * (1 + settings["tolerance"]):
        return cutout, {**metadata, "reason": "donor_already_soft_enough", "downscale_factor": 1.0, "blur_sigma": 0}
    native_factor = max(settings["min_downscale_factor"], 1 / reference["pixel_size"])
    factors = {factor for factor in (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
               if settings["min_downscale_factor"] <= factor <= native_factor}
    factors.add(native_factor)
    candidates = []
    for factor in sorted(factors, reverse=True):
        for sigma in (0, 0.6):
            generated, reduced_size = resample_rgb(rgb, factor, sigma, nearest=nearest)
            score = sharpness(generated)
            if score is not None:
                error = abs(math.log(max(score, 1e-6) / target_score))
                candidates.append((error, -factor, sigma, generated, reduced_size, score))
    if not candidates:
        return cutout, {**metadata, "reason": "no_reliable_candidate"}
    _, negative_factor, sigma, generated, size, score = min(candidates, key=lambda candidate: candidate[:3])
    factor = -negative_factor
    result = Image.fromarray(generated).convert("RGBA")
    alpha = np.asarray(cutout.getchannel("A"))
    feather = min(settings["max_feather_sigma"], max(sigma, (1 / factor - 1) * 0.2))
    if feather > 0:
        softened = cv2.GaussianBlur(alpha, (0, 0), sigmaX=feather, sigmaY=feather)
        alpha = np.where(alpha > 0, np.maximum(softened, 1), 0).astype(np.uint8)
    result.putalpha(Image.fromarray(alpha))
    return result, {
        **metadata, "applied": factor < 1 or sigma > 0, "downscale_factor": factor,
        "reduced_size": list(size), "blur_sigma": sigma, "result_sharpness": score,
        "upsampling": "nearest" if nearest else "linear", "feather_sigma": feather,
    }
