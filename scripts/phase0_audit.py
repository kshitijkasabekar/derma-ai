from __future__ import annotations
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "unbiased_dataset"
REPORTS_DIR = REPO_ROOT / "reports"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

SEED = 42
# phash Hamming distance <= this counts as a near-duplicate
PHASH_THRESHOLD = 5
# Official split fractions of unique (deduplicated) images
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15  # of remaining after test holdout => ~0.1275 of all
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

CLASS_DIRS = [
    "Acne and Rosacea Photos",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    "Eczema Photos",
    "Nail Fungus and other Nail Disease",
]


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    relative_path: str
    original_split: str
    label: str
    file_md5: str
    phash: str


def list_images(root: Path) -> list[tuple[Path, str, str]]:
    rows: list[tuple[Path, str, str]] = []
    for split_name in ("train", "test"):
        split_dir = root / split_name
        if not split_dir.is_dir():
            continue
        for class_name in CLASS_DIRS:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                continue
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                    rows.append((path, split_name, class_name))
    return rows


def md5_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_phash(path: Path) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        return str(imagehash.phash(img))


def build_records(rows: list[tuple[Path, str, str]]) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for path, split_name, label in tqdm(rows, desc="Hashing images"):
        rel = str(path.relative_to(REPO_ROOT)).replace("\\", "/")
        records.append(
            ImageRecord(
                path=path,
                relative_path=rel,
                original_split=split_name,
                label=label,
                file_md5=md5_file(path),
                phash=compute_phash(path),
            )
        )
    return records


def find_exact_md5_leaks(records: list[ImageRecord]) -> list[dict]:
    by_md5: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        by_md5[r.file_md5].append(r)

    pairs: list[dict] = []
    for md5, group in by_md5.items():
        trains = [r for r in group if r.original_split == "train"]
        tests = [r for r in group if r.original_split == "test"]
        if not trains or not tests:
            continue
        for t in trains:
            for v in tests:
                pairs.append(
                    {
                        "leak_type": "exact_md5",
                        "distance": 0,
                        "md5": md5,
                        "phash_a": t.phash,
                        "phash_b": v.phash,
                        "path_a": t.relative_path,
                        "path_b": v.relative_path,
                        "label_a": t.label,
                        "label_b": v.label,
                        "split_a": t.original_split,
                        "split_b": v.original_split,
                    }
                )
    return pairs


def find_near_phash_leaks(
    records: list[ImageRecord], threshold: int = PHASH_THRESHOLD
) -> list[dict]:
    """Compare phashes across original train vs test only.

    Exact MD5 cross-split pairs are excluded here (counted separately).
    """
    trains = [r for r in records if r.original_split == "train"]
    tests = [r for r in records if r.original_split == "test"]
    train_hashes = [(r, imagehash.hex_to_hash(r.phash)) for r in trains]

    pairs: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for v in tqdm(tests, desc="Near-duplicate scan"):
        vh = imagehash.hex_to_hash(v.phash)
        for t, th in train_hashes:
            if t.file_md5 == v.file_md5:
                continue  # exact counted elsewhere
            dist = th - vh
            if dist <= threshold:
                key = tuple(sorted((t.relative_path, v.relative_path)))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append(
                    {
                        "leak_type": "near_phash",
                        "distance": int(dist),
                        "md5": "",
                        "phash_a": t.phash,
                        "phash_b": v.phash,
                        "path_a": t.relative_path,
                        "path_b": v.relative_path,
                        "label_a": t.label,
                        "label_b": v.label,
                        "split_a": t.original_split,
                        "split_b": v.original_split,
                    }
                )
    return pairs


def union_find_dedup(records: list[ImageRecord], threshold: int) -> dict[str, str]:
    """Map each relative_path -> canonical representative path within near-dup clusters."""
    parent: dict[str, str] = {r.relative_path: r.relative_path for r in records}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Prefer lexicographically smaller path as canonical for stability
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Exact MD5 unions
    by_md5: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        by_md5[r.file_md5].append(r)
    for group in by_md5.values():
        if len(group) < 2:
            continue
        base = group[0].relative_path
        for other in group[1:]:
            union(base, other.relative_path)

    # Near phash unions (all pairs within threshold, same label only to avoid
    # merging different diagnoses that happen to look similar).
    by_label: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        by_label[r.label].append(r)

    for label, group in by_label.items():
        hashes = [(r, imagehash.hex_to_hash(r.phash)) for r in group]
        for i in range(len(hashes)):
            ri, hi = hashes[i]
            for j in range(i + 1, len(hashes)):
                rj, hj = hashes[j]
                if hi - hj <= threshold:
                    union(ri.relative_path, rj.relative_path)

    return {r.relative_path: find(r.relative_path) for r in records}


def make_official_splits(
    records: list[ImageRecord], canon_map: dict[str, str]
) -> pd.DataFrame:
    """One row per unique image cluster; stratified train/val/test."""
    # Pick one representative file per cluster (canonical path)
    by_canon: dict[str, ImageRecord] = {}
    for r in records:
        c = canon_map[r.relative_path]
        # Prefer keeping a path that matches the canonical key
        if r.relative_path == c:
            by_canon[c] = r
        elif c not in by_canon:
            by_canon[c] = r

    unique = list(by_canon.values())
    paths = [r.relative_path for r in unique]
    labels = [r.label for r in unique]

    # First hold out test
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        paths,
        labels,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=labels,
    )
    # Then split remaining into train / val
    val_fraction_of_remaining = VAL_FRACTION / (1.0 - TEST_FRACTION)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=val_fraction_of_remaining,
        random_state=SEED,
        stratify=train_val_labels,
    )

    split_lookup = {}
    for p, y in zip(train_paths, train_labels):
        split_lookup[p] = ("train", y)
    for p, y in zip(val_paths, val_labels):
        split_lookup[p] = ("val", y)
    for p, y in zip(test_paths, test_labels):
        split_lookup[p] = ("test", y)

    # Expand: all original files in a cluster inherit the split of the canonical file
    # but we only KEEP the canonical representative in the official manifests to avoid
    # near-duplicate inflation. Document discarded dups separately.
    rows = []
    for r in unique:
        split_name, label = split_lookup[r.relative_path]
        rows.append(
            {
                "path": r.relative_path,
                "label": label,
                "split": split_name,
                "original_split": r.original_split,
                "file_md5": r.file_md5,
                "phash": r.phash,
            }
        )
    df = pd.DataFrame(rows).sort_values(["split", "label", "path"]).reset_index(drop=True)
    return df


def class_distribution(records: list[ImageRecord]) -> dict:
    out: dict[str, dict[str, int]] = {}
    for split_name in ("train", "test"):
        subset = [r for r in records if r.original_split == split_name]
        out[split_name] = dict(Counter(r.label for r in subset))
        out[f"{split_name}_total"] = len(subset)
    out["grand_total"] = len(records)
    return out


def write_audit_md(
    stats: dict,
    exact_pairs: list[dict],
    near_pairs: list[dict],
    official_df: pd.DataFrame,
    discarded_count: int,
) -> None:
    lines: list[str] = []
    lines.append("# SkinAI Phase 0 Audit")
    lines.append("")
    lines.append(f"- Generated (UTC): `{stats['generated_utc']}`")
    lines.append(f"- Seed: `{SEED}`")
    lines.append(f"- Perceptual-hash threshold (Hamming): `{PHASH_THRESHOLD}`")
    lines.append(f"- Data root: `{DATA_ROOT.relative_to(REPO_ROOT).as_posix()}`")
    lines.append("")
    lines.append("## Inconsistencies found")
    lines.append("")
    lines.append(
        "1. **Validation vs test naming:** The on-disk folder is "
        "`unbiased_dataset/test`, but every notebook assigns it to "
        "`validation_dir` / `validation_generator`. After training, the same "
        "generator is evaluated and printed as **Test Accuracy**. The README "
        "reports this number as **validation** accuracy (~73.5%). There is no "
        "true held-out test set in the original workflow."
    )
    lines.append(
        "2. **\"Fine-tuned\" vs frozen backbone:** README/apps describe a "
        "fine-tuned VGG16, but notebooks set `layer.trainable = False` for the "
        "entire ImageNet backbone. Only the custom dense head is trained."
    )
    lines.append(
        "3. **How the original split was created:** Unknown from this repo. "
        "Images live under pre-made `train/` and `test/` folders (Kaggle path "
        "`/kaggle/input/unbiased/unbiased_dataset/...`). No split script, seed, "
        "or stratification documentation is present."
    )
    lines.append(
        "4. **Nadam notebook is not Nadam:** `notebooks/vgg16_nadam.ipynb` "
        "compiles with `optimizer='adam'`, plots titled \"Adam\", saves "
        "`vgg16_adam.h5`, and its saved outputs are identical to "
        "`vgg16-adam.ipynb` (Test Accuracy 0.7350)."
    )
    lines.append(
        "5. **Class-name mismatch:** On-disk nail class is "
        "`Nail Fungus and other Nail Disease`; UI code uses "
        "`Nail Fungus and other nail disorders`."
    )
    lines.append(
        "6. **Gemini model mismatch:** `skin.py` uses `gemini-1.5-pro`; "
        "`app.py` uses `gemini-pro-vision`."
    )
    lines.append(
        "7. **OpenAI path is broken:** `OPEN.PY` calls "
        "`openai.Completion.create` with `model=\"gpt-3.5-turbo\"` (a chat "
        "model) and never sends the uploaded image to OpenAI."
    )
    lines.append(
        "8. **LLM can dilute classifier authority:** Advice prompts say "
        "`You have been diagnosed with {prediction}` and send the raw image "
        "to Gemini, inviting the LLM to re-interpret the image rather than "
        "only explaining the classifier output."
    )
    lines.append(
        "9. **Hardcoded absolute Kaggle paths** in notebooks; local apps use "
        "relative `vgg16_adam.h5` only."
    )
    lines.append(
        "10. **Reported metrics are not independent test metrics.** Adam "
        "\"Test Accuracy: 0.7350\" was measured on the same folder used as "
        "`validation_data` during the 80-epoch fit."
    )
    lines.append("")
    lines.append("## Original dataset class distribution")
    lines.append("")
    lines.append("| Split | Class | Count |")
    lines.append("| --- | --- | ---: |")
    dist = stats["original_distribution"]
    for split_name in ("train", "test"):
        for label, count in sorted(dist[split_name].items()):
            lines.append(f"| {split_name} | {label} | {count} |")
        lines.append(f"| {split_name} | **TOTAL** | **{dist[f'{split_name}_total']}** |")
    lines.append(f"| all | **GRAND TOTAL** | **{dist['grand_total']}** |")
    lines.append("")
    lines.append("## Notebook-reported accuracies (from saved outputs)")
    lines.append("")
    lines.append(
        "These are **not** held-out test accuracies; they evaluate the "
        "`unbiased_dataset/test` folder that was also used as validation "
        "during training."
    )
    lines.append("")
    lines.append("| Notebook | Optimizer in code | Printed \"Test Accuracy\" |")
    lines.append("| --- | --- | ---: |")
    lines.append("| `vgg16-adam.ipynb` | adam | 0.7350 |")
    lines.append("| `vgg16-sgd.ipynb` | sgd | 0.6974 |")
    lines.append("| `vgg16-adagrad.ipynb` | adagrad | 0.7145 |")
    lines.append("| `vgg16-adadelta.ipynb` | adadelta | 0.6487 |")
    lines.append("| `vgg16_nadam.ipynb` | adam (bug) | 0.7350 (same as Adam) |")
    lines.append("")
    lines.append("## Data leakage")
    lines.append("")
    lines.append(
        f"- Exact MD5 duplicates across original `train` and `test`: "
        f"**{stats['exact_md5_leak_pairs']}** pairs "
        f"({stats['exact_md5_unique_train_files']} unique train files, "
        f"{stats['exact_md5_unique_test_files']} unique test files involved)."
    )
    lines.append(
        f"- Near-duplicate pairs (phash Hamming ≤ {PHASH_THRESHOLD}, "
        f"excluding exact MD5 pairs): **{stats['near_phash_leak_pairs']}** pairs "
        f"({stats['near_phash_unique_train_files']} unique train files, "
        f"{stats['near_phash_unique_test_files']} unique test files involved)."
    )
    lines.append(
        f"- Combined unique files participating in any cross-split leak: "
        f"**{stats['any_leak_unique_files']}**."
    )
    lines.append(
        f"- Within-corpus duplicate/near-dup clusters collapsed for the "
        f"official split: **{stats['clusters']}** unique images kept from "
        f"**{stats['original_distribution']['grand_total']}** files "
        f"({discarded_count} discarded as duplicates of a canonical file)."
    )
    lines.append("")
    lines.append(
        "Pair-level detail is saved at `reports/audit_leakage_pairs.csv`."
    )
    lines.append("")
    lines.append("## Official leakage-free split")
    lines.append("")
    lines.append(
        "Built by (1) clustering exact MD5 and same-label near-duplicates "
        f"(phash ≤ {PHASH_THRESHOLD}), (2) keeping one canonical file per "
        "cluster, (3) stratified split with "
        f"`test={TEST_FRACTION:.0%}`, `val={VAL_FRACTION:.0%}` of the unique "
        f"pool, `seed={SEED}`."
    )
    lines.append("")
    lines.append("| Split | Class | Count |")
    lines.append("| --- | --- | ---: |")
    for split_name in ("train", "val", "test"):
        sub = official_df[official_df["split"] == split_name]
        for label, count in sub["label"].value_counts().sort_index().items():
            lines.append(f"| {split_name} | {label} | {count} |")
        lines.append(f"| {split_name} | **TOTAL** | **{len(sub)}** |")
    lines.append(f"| all | **TOTAL** | **{len(official_df)}** |")
    lines.append("")
    lines.append("Manifests:")
    lines.append("")
    lines.append("- `data/splits/train.csv`")
    lines.append("- `data/splits/val.csv`")
    lines.append("- `data/splits/test.csv`")
    lines.append("- `data/splits/all.csv`")
    lines.append("")
    lines.append("## Notes / TODOs")
    lines.append("")
    lines.append(
        "- Original split provenance (patient-level? random file split?) "
        "cannot be recovered from this repository."
    )
    lines.append(
        "- Only `vgg16_adam.h5` is present locally; other optimizer weights "
        "were not found at repo root."
    )
    lines.append(
        "- No GPU detected in the current environment at audit time; later "
        "training phases may need a smoke-test CPU config."
    )
    lines.append("")

    (REPORTS_DIR / "audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    random.seed(SEED)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_ROOT.is_dir():
        raise SystemExit(f"Dataset not found: {DATA_ROOT}")

    rows = list_images(DATA_ROOT)
    print(f"Found {len(rows)} images under {DATA_ROOT}")
    records = build_records(rows)

    exact_pairs = find_exact_md5_leaks(records)
    print(f"Exact MD5 cross-split pairs: {len(exact_pairs)}")
    near_pairs = find_near_phash_leaks(records, threshold=PHASH_THRESHOLD)
    print(f"Near phash cross-split pairs: {len(near_pairs)}")

    leak_df = pd.DataFrame(exact_pairs + near_pairs)
    leak_path = REPORTS_DIR / "audit_leakage_pairs.csv"
    leak_df.to_csv(leak_path, index=False)

    canon_map = union_find_dedup(records, threshold=PHASH_THRESHOLD)
    clusters = len(set(canon_map.values()))
    discarded = len(records) - clusters
    official_df = make_official_splits(records, canon_map)

    for split_name in ("train", "val", "test"):
        sub = official_df[official_df["split"] == split_name][
            ["path", "label", "split"]
        ]
        sub.to_csv(SPLITS_DIR / f"{split_name}.csv", index=False)
    official_df.to_csv(SPLITS_DIR / "all.csv", index=False)

    def unique_paths(pairs: list[dict], key_prefix: str) -> tuple[int, int, int]:
        train_files = {p["path_a"] for p in pairs if p["split_a"] == "train"} | {
            p["path_b"] for p in pairs if p["split_b"] == "train"
        }
        test_files = {p["path_a"] for p in pairs if p["split_a"] == "test"} | {
            p["path_b"] for p in pairs if p["split_b"] == "test"
        }
        return len(train_files), len(test_files), len(train_files | test_files)

    et, ev, ea = unique_paths(exact_pairs, "exact")
    nt, nv, na = unique_paths(near_pairs, "near")
    any_files = set()
    for p in exact_pairs + near_pairs:
        any_files.add(p["path_a"])
        any_files.add(p["path_b"])

    stats = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "phash_threshold": PHASH_THRESHOLD,
        "test_fraction": TEST_FRACTION,
        "val_fraction": VAL_FRACTION,
        "original_distribution": class_distribution(records),
        "exact_md5_leak_pairs": len(exact_pairs),
        "exact_md5_unique_train_files": et,
        "exact_md5_unique_test_files": ev,
        "near_phash_leak_pairs": len(near_pairs),
        "near_phash_unique_train_files": nt,
        "near_phash_unique_test_files": nv,
        "any_leak_unique_files": len(any_files),
        "clusters": clusters,
        "discarded_duplicates": discarded,
        "official_split_counts": official_df["split"].value_counts().to_dict(),
        "official_split_by_class": (
            official_df.groupby(["split", "label"]).size().astype(int).to_dict()
        ),
    }
    # JSON-serialize tuple keys
    stats["official_split_by_class"] = {
        f"{split}|{label}": int(count)
        for (split, label), count in official_df.groupby(["split", "label"]).size().items()
    }

    (REPORTS_DIR / "audit_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    write_audit_md(stats, exact_pairs, near_pairs, official_df, discarded)

    print("Wrote reports/audit.md")
    print("Wrote reports/audit_stats.json")
    print("Wrote reports/audit_leakage_pairs.csv")
    print("Wrote data/splits/*.csv")
    print("Official counts:", stats["official_split_counts"])


if __name__ == "__main__":
    main()
