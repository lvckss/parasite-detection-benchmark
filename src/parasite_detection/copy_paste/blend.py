"""ajuste local de color y fusión de poisson de los recortes"""

import math

import cv2
import numpy as np
from PIL import Image

from .quality import match_detail


def background_statistics(image, box, allowed, settings):
    """estima el color del entorno sin incluir la caja ni objetos anotados"""
    x, y, width, height = box
    left, top = max(0, math.floor(x)), max(0, math.floor(y))
    right, bottom = min(image.width, math.ceil(x + width)), min(image.height, math.ceil(y + height))
    margin = max(4, math.ceil(max(width, height) * settings["context_fraction"]))
    x1, y1 = max(0, left - margin), max(0, top - margin)
    x2, y2 = min(image.width, right + margin), min(image.height, bottom + margin)
    usable = allowed.copy()
    usable[top:bottom, left:right] = False
    rgb = np.asarray(image)
    pixels = rgb[y1:y2, x1:x2][usable[y1:y2, x1:x2]]
    reference = "local_background"
    if len(pixels) < settings["min_context_pixels"]:
        pixels = rgb[usable]
        reference = "image_background"
    if not len(pixels):
        return None
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab = lab.reshape(-1, 3)
    return {
        "mean_lab": lab.mean(axis=0).tolist(),
        "std_lab": lab.std(axis=0).tolist(),
        "pixels": len(pixels),
        "reference": reference,
    }


def match_color(cutout, source, target, settings):
    """transfiere las estadísticas del fondo en lab conservando el alfa"""
    if not settings.get("enabled", False):
        return cutout, {"enabled": False, "applied": False}
    if source is None or target is None:
        return cutout, {"enabled": True, "applied": False, "reason": "no_background_reference"}
    mean_source = np.asarray(source["mean_lab"], dtype=np.float32)
    mean_target = np.asarray(target["mean_lab"], dtype=np.float32)
    std_source = np.maximum(source["std_lab"], 1)
    std_target = np.maximum(target["std_lab"], 1)
    gain = np.clip(std_target / std_source, *settings["std_scale_limits"])
    strength = np.array([settings["luminance_strength"], settings["strength"], settings["strength"]], dtype=np.float32)
    rgb = np.asarray(cutout.convert("RGB")).astype(np.float32) / 255
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    adjusted = (lab - mean_source) * gain + mean_target
    lab += strength * (adjusted - lab)
    lab[:, :, 0] = np.clip(lab[:, :, 0], 0, 100)
    lab[:, :, 1:] = np.clip(lab[:, :, 1:], -127, 127)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    result = Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    result.putalpha(cutout.getchannel("A"))
    return result, {
        "enabled": True, "applied": True,
        "source": source, "target": target, "gain_lab": gain.tolist(),
        "luminance_strength": settings["luminance_strength"], "color_strength": settings["strength"],
    }


def quality_profile(settings, image_key):
    """permite degradar solo los destinos que se hayan configurado"""
    profile = dict(settings.get("quality", {}))
    overrides = profile.pop("destinations", {})
    profile.update(overrides.get(image_key, {}))
    return profile


def degrade_quality(cutout, settings):
    """simula menor detalle nativo sin cambiar la geometría ni el alfa"""
    if not settings.get("enabled", False):
        return cutout, {"enabled": False, "applied": False}
    if settings.get("mode") == "match_reference":
        return match_detail(cutout, settings)
    factor, sigma = settings["downscale_factor"], settings["blur_sigma"]
    rgb = np.array(cutout.convert("RGB"), copy=True)
    reduced_size = (max(1, round(cutout.width * factor)), max(1, round(cutout.height * factor)))
    if reduced_size != cutout.size:
        rgb = cv2.resize(rgb, reduced_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(rgb, cutout.size, interpolation=cv2.INTER_LINEAR)
    if sigma > 0:
        rgb = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
    result = Image.fromarray(rgb).convert("RGBA")
    result.putalpha(cutout.getchannel("A"))
    return result, {
        "enabled": True, "applied": reduced_size != cutout.size or sigma > 0,
        "downscale_factor": factor, "reduced_size": list(reduced_size), "blur_sigma": sigma,
    }


def paste_cutout(image, cutout, position, settings, source_statistics=None, target_statistics=None):
    """ajusta la apariencia sin cambiar píxeles fuera de la máscara"""
    matched, color_metadata = match_color(cutout, source_statistics, target_statistics, settings.get("color_match", {}))
    matched, quality_metadata = degrade_quality(matched, settings.get("quality", {}))
    result = image.copy()
    result.paste(matched.convert("RGB"), position, matched.getchannel("A"))
    poisson = settings.get("poisson", {})
    poisson_metadata = {"enabled": poisson.get("enabled", False), "applied": False}
    if not poisson.get("enabled", False) or poisson["strength"] == 0:
        return result, {"color_match": color_metadata, "quality": quality_metadata, "poisson": poisson_metadata}

    source_rgb = np.asarray(matched.convert("RGB"))
    mask = np.asarray(matched.getchannel("A"))
    # el margen evita que opencv elimine el contorno de una máscara ajustada
    source_bgr = cv2.cvtColor(np.pad(source_rgb, ((2, 2), (2, 2), (0, 0)), mode="edge"), cv2.COLOR_RGB2BGR)
    padded_mask = np.pad(mask, 2)
    destination_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    x, y = position
    center = (x + matched.width // 2, y + matched.height // 2)
    mode = {"normal": cv2.NORMAL_CLONE, "mixed": cv2.MIXED_CLONE}[poisson["mode"]]
    try:
        cloned = cv2.seamlessClone(source_bgr, destination_bgr, padded_mask, center, mode)
    except cv2.error as error:
        raise RuntimeError("No se pudo aplicar la fusión de Poisson al recorte") from error
    cloned = cv2.cvtColor(cloned, cv2.COLOR_BGR2RGB)
    result_rgb = np.array(result, copy=True)
    patch = result_rgb[y:y + matched.height, x:x + matched.width]
    cloned_patch = cloned[y:y + matched.height, x:x + matched.width]
    mixed = patch.astype(np.float32) + poisson["strength"] * (cloned_patch.astype(np.float32) - patch)
    # restauramos el exterior y los huecos del alfa para proteger otros objetos
    patch[mask > 0] = np.rint(np.clip(mixed[mask > 0], 0, 255)).astype(np.uint8)
    poisson_metadata.update(applied=True, mode=poisson["mode"], strength=poisson["strength"])
    return Image.fromarray(result_rgb), {"color_match": color_metadata, "quality": quality_metadata, "poisson": poisson_metadata}
