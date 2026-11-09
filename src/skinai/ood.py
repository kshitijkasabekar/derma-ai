"""Out-of-distribution / non-skin image checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from skinai.constants import IMAGE_SIZE
from skinai.data import REPO_ROOT


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Higher energy => more OOD-like. E(x) = -T * logsumexp(logits / T)."""
    t = max(float(temperature), 1e-6)
    z = logits / t
    m = z.max(axis=1, keepdims=True)
    logsumexp = m.squeeze(axis=1) + np.log(np.exp(z - m).sum(axis=1))
    return (-t * logsumexp).astype(np.float64)


def max_softmax_score(probs: np.ndarray) -> np.ndarray:
    """Lower max-softmax => more OOD-like."""
    return probs.max(axis=1).astype(np.float64)


def fit_energy_threshold(
    energy_id: np.ndarray,
    energy_ood: np.ndarray,
    *,
    target_id_keep_rate: float = 0.95,
) -> dict[str, Any]:
    """Choose energy threshold so ~target_id_keep_rate of ID samples are kept.

    Reject when energy > threshold.
    """
    thr = float(np.quantile(energy_id, target_id_keep_rate))
    id_reject = float((energy_id > thr).mean())
    ood_reject = float((energy_ood > thr).mean())
    return {
        "method": "energy",
        "threshold": thr,
        "target_id_keep_rate": target_id_keep_rate,
        "id_reject_rate": id_reject,
        "ood_detect_rate": ood_reject,
        "n_id": int(len(energy_id)),
        "n_ood": int(len(energy_ood)),
    }


def generate_non_skin_set(
    out_dir: Path | None = None,
    n_per_family: int = 8,
    seed: int = 42,
) -> Path:
    """Create a small synthetic non-skin image set for OOD evaluation.

    Source: programmatically generated (not scraped). Families:
    - gaussian noise
    - solid / gradient colors
    - geometric shapes on blank canvas
    - text-like bars (document-ish)
    Documented in out_dir/SOURCE.md
    """
    out_dir = Path(out_dir) if out_dir else REPO_ROOT / "data" / "ood_non_skin"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = IMAGE_SIZE
    saved: list[str] = []

    # Noise
    for i in range(n_per_family):
        arr = (rng.random((h, w, 3)) * 255).astype(np.uint8)
        path = out_dir / f"noise_{i:02d}.png"
        Image.fromarray(arr).save(path)
        saved.append(path.name)

    # Solid + gradient
    for i in range(n_per_family):
        color = tuple(int(x) for x in rng.integers(0, 256, size=3))
        img = Image.new("RGB", (w, h), color=color)
        path = out_dir / f"solid_{i:02d}.png"
        img.save(path)
        saved.append(path.name)

        grad = np.zeros((h, w, 3), dtype=np.uint8)
        ramp = np.linspace(0, 255, w, dtype=np.uint8)
        for c in range(3):
            grad[:, :, c] = ramp if c == i % 3 else (255 - ramp)
        path = out_dir / f"gradient_{i:02d}.png"
        Image.fromarray(grad).save(path)
        saved.append(path.name)

    # Geometric
    for i in range(n_per_family):
        img = Image.new("RGB", (w, h), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        for _ in range(5):
            xa, ya = int(rng.integers(0, w)), int(rng.integers(0, h))
            xb, yb = int(rng.integers(0, w)), int(rng.integers(0, h))
            x0, x1 = sorted((xa, xb))
            y0, y1 = sorted((ya, yb))
            if x1 == x0:
                x1 = min(w - 1, x0 + 1)
            if y1 == y0:
                y1 = min(h - 1, y0 + 1)
            fill = tuple(int(x) for x in rng.integers(0, 256, size=3))
            if i % 2 == 0:
                draw.rectangle([x0, y0, x1, y1], fill=fill)
            else:
                draw.ellipse([x0, y0, x1, y1], fill=fill)
        path = out_dir / f"shapes_{i:02d}.png"
        img.save(path)
        saved.append(path.name)

    # Document-like stripes
    for i in range(n_per_family):
        img = Image.new("RGB", (w, h), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        for y in range(20, h - 20, 14):
            draw.rectangle([20, y, w - 20, y + 6], fill=(30, 30, 30))
        path = out_dir / f"textbars_{i:02d}.png"
        img.save(path)
        saved.append(path.name)

    (out_dir / "SOURCE.md").write_text(
        "\n".join(
            [
                "# Non-skin OOD evaluation set",
                "",
                "- **Source:** synthetically generated in-repo (not downloaded from the web).",
                "- **Generator:** `skinai.ood.generate_non_skin_set`",
                f"- **Seed:** `{seed}`",
                f"- **Image size:** `{IMAGE_SIZE}`",
                "- **Families:** gaussian noise, solid colors, gradients, geometric shapes, text-like bars.",
                "- **Purpose:** reject clearly non-dermatology inputs before classification / LLM advice.",
                "",
                f"Files ({len(saved)}):",
                *[f"- `{n}`" for n in saved],
                "",
            ]
        ),
        encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({"files": saved, "seed": seed, "image_size": list(IMAGE_SIZE)}, indent=2),
        encoding="utf-8",
    )
    return out_dir


def load_ood_images(ood_dir: Path) -> np.ndarray:
    from skinai.data import preprocess_image

    paths = sorted(
        [
            p
            for p in Path(ood_dir).iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
    )
    if not paths:
        raise FileNotFoundError(f"No OOD images in {ood_dir}")
    return np.stack([preprocess_image(p) for p in paths], axis=0)


def save_ood_config(cfg: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_ood_config(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
