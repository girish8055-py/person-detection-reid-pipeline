"""
vlm_verifier.py

After YOLO detection + keyframe extraction, sends entry/middle/exit frames
to the local VLM (LLaVA via Ollama) to independently verify whether each
tracked object is a person or vehicle.  This corrects YOLO misclassifications
(e.g. person labeled as vehicle) before the final result is built.

The VLM receives clean padded crops of the target (verify_crop_*.jpg, thin red
box, no class text), taken from the frames where YOLO detected it. Context
keyframes are only used when no crop is available.
"""

import base64
import io
import json
import logging
import os
from typing import List, Optional

from PIL import Image
import requests

logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
REJECT_EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vlm_reject_examples")
_REJECT_EXAMPLES_CACHE: Optional[List[str]] = None


def _load_reject_examples() -> List[str]:
    """Load and cache base64-encoded false-positive example images once."""
    global _REJECT_EXAMPLES_CACHE
    if _REJECT_EXAMPLES_CACHE is not None:
        return _REJECT_EXAMPLES_CACHE

    examples: List[str] = []
    if os.path.isdir(REJECT_EXAMPLES_DIR):
        for fname in sorted(os.listdir(REJECT_EXAMPLES_DIR)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                enc = _encode_image(os.path.join(REJECT_EXAMPLES_DIR, fname))
                if enc:
                    examples.append(enc)
    _REJECT_EXAMPLES_CACHE = examples
    return examples


def _encode_image(image_path: str, max_dim: int = 512) -> Optional[str]:
    """Read an image file, resize to stay within VLM context budget, and return base64 encoding."""
    if not image_path or not os.path.exists(image_path):
        return None
    try:
        with Image.open(image_path) as img:
            img.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as exc:
        logger.error("Failed to encode image %s: %s", image_path, exc)
        return None


def verify_object_class(
    keyframe_paths: List[str],
    target_id: str,
    fallback_class: str = "person",
    allowed_classes: Optional[List[str]] = None,
) -> str:
    """
    Ask the VLM to look at one or more keyframes of a tracked object and
    decide its class, strictly constrained to the model's supported classes.
    """
    # Prefer close-up target crop if available, supplemented by representative keyframe
    candidate_images = []
    if keyframe_paths:
        target_dir = os.path.dirname(keyframe_paths[0])
        for pref in ["verify_crop_1.jpg", "verify_crop_2.jpg"]:
            cand = os.path.join(target_dir, pref)
            if os.path.exists(cand) and cand not in candidate_images:
                candidate_images.append(cand)

    # A crop is never mixed with a full frame, where a small target is only a few pixels.
    if not candidate_images:
        candidate_images = list(keyframe_paths[:2])

    images_b64: List[str] = []
    for kp in candidate_images[:2]:
        enc = _encode_image(kp, max_dim=512)
        if enc:
            images_b64.append(enc)

    if not images_b64:
        logger.warning(
            "[VLM VERIFY] Target %s: no usable keyframes, keeping '%s'",
            target_id,
            fallback_class,
        )
        return fallback_class

    clean_fallback = str(fallback_class).lower().strip() if fallback_class else "person"

    # Permitted classes sent to the VLM:
    # allowed_classes = ["drone", "person", "vehicle", "background", "noise"]
    if allowed_classes:
        valid_set = set(str(c).lower().strip() for c in allowed_classes)
    else:
        valid_set = {"drone", "person", "vehicle"}

    if clean_fallback:
        valid_set.add(clean_fallback)

    valid_set.update({"background", "noise"})

    valid_list_str = ", ".join([f'"{c}"' for c in sorted(valid_set)])

    reject_examples = _load_reject_examples()
    all_images = reject_examples + images_b64
    example_note = ""
    if reject_examples:
        example_note = (
            f"NOTE: The first {len(reject_examples)} image(s) are EXAMPLES of FALSE DETECTIONS ('background') "
            "that you MUST reject. Classify ONLY the remaining target keyframe image(s).\n\n"
        )

    # VLM Prompt Directive:
    prompt = (
        "You are an aerial surveillance image classifier, verifier, and false-positive filter.\n"
        f"{example_note}"
        "Look closely at the keyframe image(s) below showing a detected subject from an aerial video.\n\n"
        "YOUR CRITICAL MISSION:\n"
        "Verify the visual classification of the object inside the thin RED box.\n"
        f"You MUST classify the object into EXACTLY ONE of the supported classes: [{valid_list_str}].\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "  - The target is the object inside the thin RED box; judge only that object. It may be small or blurry.\n"
        "  - Examine the visual shape and features of the target object in the frame.\n"
        "  - Base your classification strictly on the true physical shape of the subject.\n"
        "  - DRONE PARTS (IMPORTANT): If the box contains a close-up of a propeller, rotor, motor, arm, wire, or landing gear attached to the edge/corner of the frame (part of the host drone carrying the camera, NOT a separate flying drone in the distance), classify it as 'background' so it is dropped.\n"
        "  - SHADOWS & GROUND (IMPORTANT): If the box only contains grass, dirt, soil, rocks, or a SHADOW on the ground (even a drone-shaped shadow), classify it as 'background'.\n"
        "  - VEHICLES VS PEOPLE: Only classify as 'vehicle' if a car, van, truck, SUV, bus, or tractor itself is centered INSIDE the thin RED box. If a human/person is inside the red box and a vehicle is only nearby in the background, classify as 'person'.\n"
        "  - If the image shows only empty ground, grass, rocks, tree branches, shadows, road markings, or noise without any person, vehicle, or separate drone, classify as 'background'.\n"
        f"  - Do NOT invent outside classes. Your response MUST be one of: [{valid_list_str}].\n\n"
        "Respond with ONLY a JSON object:\n"
        '{"classification": "<one_of_the_supported_classes>"}'
    )

    payload = {
        "model": "qwen2.5vl:7b",
        # "model": "qwen2.5vl:3b",
        "prompt": prompt,
        "images": all_images,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=90)
        resp.raise_for_status()
        raw = resp.json().get("response", "{}")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {}

        cls = str(parsed.get("classification", "")).lower().strip()

        if cls in valid_set:
            if cls != clean_fallback:
                logger.info(
                    "[VLM VERIFY] Target %s: class corrected '%s' -> '%s'",
                    target_id,
                    clean_fallback,
                    cls,
                )
                print(
                    f"[VLM VERIFY] Target {target_id}: "
                    f"class corrected '{clean_fallback}' -> '{cls}'"
                )
            else:
                logger.info(
                    "[VLM VERIFY] Target %s: class confirmed '%s'",
                    target_id,
                    cls,
                )
            return cls

        logger.warning(
            "[VLM VERIFY] Target %s: VLM returned unrecognised class %r (allowed: %s), keeping '%s'",
            target_id,
            cls,
            valid_list_str,
            clean_fallback,
        )
        return clean_fallback

    except Exception as exc:
        logger.error(
            "[VLM VERIFY] Target %s: VLM call failed (%s), keeping '%s'",
            target_id,
            exc,
            fallback_class,
        )
        print(
            f"[VLM VERIFY] Target {target_id}: VLM unavailable "
            f"({exc}), keeping '{fallback_class}'"
        )
        return fallback_class


def ensure_ollama_model(model_name: str = "qwen2.5vl:7b", ollama_host: str = "http://localhost:11434") -> bool:
    """
    Check if the requested VLM model exists in Ollama.
    If missing, automatically pull/download it once via Ollama API.
    Once downloaded, skips subsequent pulls so it does not download again and again.
    """
    clean_host = ollama_host.rstrip("/api/generate").rstrip("/api/").rstrip("/")
    tags_url = f"{clean_host}/api/tags"
    pull_url = f"{clean_host}/api/pull"

    try:
        res = requests.get(tags_url, timeout=10)
        if res.status_code == 200:
            models_data = res.json().get("models", [])
            installed_names = [m.get("name", "") for m in models_data]

            # Exact tag match: another size (e.g. qwen2.5vl:3b) does not satisfy a 7b request.
            if model_name in installed_names:
                logger.info("[VLM INIT] Model '%s' is already installed in Ollama. Ready.", model_name)
                print(f"[VLM INIT] Model '{model_name}' is already installed in Ollama. Ready.")
                return True

        logger.info("[VLM INIT] Model '%s' not found in Ollama. Automatically pulling/downloading now...", model_name)
        print(f"[VLM INIT] Model '{model_name}' not found. Downloading via Ollama API (this happens only once)...")

        pull_res = requests.post(pull_url, json={"name": model_name, "stream": False}, timeout=1800)
        if pull_res.status_code == 200:
            logger.info("[VLM INIT] Successfully downloaded model '%s' in Ollama.", model_name)
            print(f"[VLM INIT] Successfully downloaded model '{model_name}' in Ollama.")
            return True
        else:
            logger.warning("[VLM INIT] Pull request returned status %s: %s", pull_res.status_code, pull_res.text)
    except Exception as exc:
        logger.warning("[VLM INIT] Failed to verify or pull Ollama model '%s': %s", model_name, exc)
        print(f"[VLM INIT] Note: Could not auto-check/pull model '{model_name}': {exc}")
    return False

