"""Evaluate damage inference, zone prioritisation and building counts against xBD ground truth.

Runs one or more inference modes over a folder of xBD pairs and compares every
predicted mask with the expert labels. Reported per mode:

* Official xView2 metrics: localization F1, per-class damage F1, damage F1
  (harmonic mean of the four classes) and the overall score 0.3*loc + 0.7*dmg.
  Pixel counts are pooled over all pairs, as in the xView2 challenge.
* Confusion matrix of ground-truth class against predicted class.
* Priority ranking: the 4x4 zone scores computed from the predicted mask
  against the same scores computed from the ground-truth mask (Spearman
  correlation, top-1 hit, top-3 overlap).
* Building counts: connected components in the predicted mask against the
  number of labelled building polygons.
* Runtime per pair (inference and scoring separately).

95% confidence intervals come from a bootstrap over pairs.

Data layout (the xBD download already looks like this):

    <data-dir>/images/<id>_pre_disaster.png
    <data-dir>/images/<id>_post_disaster.png
    <data-dir>/labels/<id>_post_disaster.json         (needed for building counts)
    <data-dir>/targets/<id>_post_disaster_target.png  (optional, else rasterised from labels)

Examples, run from the repo root with the backend's Python environment:

    python scripts/evaluate.py --data-dir data/demo --modes stub docker
    python scripts/evaluate.py --data-dir data/test --modes stub docker \\
        --per-disaster 25 --seed 42 --workers 3 --out results/eval_test

Results of every pair are cached under <out>/pairs/, so an interrupted run
continues where it stopped when started again with the same --out.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.config import settings  # noqa: E402
from app.services.inference import (  # noqa: E402
    _make_stub_mask,
    _run_docker_baseline,
    _run_pytorch_inference,
)
from app.services.scoring import building_counts_for_region, score_mask  # noqa: E402

MODE_NAMES = {"stub": "Stub heuristic", "docker": "Pretrained xView2", "pytorch": "Fine-tuned PyTorch"}
CLASSES = ("background", "no-damage", "minor", "major", "destroyed")
DAMAGE_CLASSES = (1, 2, 3, 4)
# Ground-truth row for buildings xBD marks "un-classified": they count as
# buildings for localization but are left out of damage scoring.
UNCLASSIFIED = 5
SUBTYPE_TO_CLASS = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
    "un-classified": UNCLASSIFIED,
}
TOP_K = 3
BOOTSTRAP_SAMPLES = 2000


# --------------------------------------------------------------------------- data


def disaster_of(pair_id: str) -> str:
    return pair_id.rsplit("_", 1)[0]


def discover_pairs(data_dir: Path) -> list[str]:
    images = data_dir / "images"
    pairs = []
    for post in sorted(images.glob("*_post_disaster.png")):
        pid = post.name[: -len("_post_disaster.png")]
        has_pre = (images / f"{pid}_pre_disaster.png").exists()
        has_truth = label_path(data_dir, pid).exists() or target_path(data_dir, pid).exists()
        if has_pre and has_truth:
            pairs.append(pid)
    return pairs


def sample_pairs(pairs: list[str], per_disaster: int | None, limit: int | None, seed: int) -> list[str]:
    rng = random.Random(seed)
    if per_disaster:
        groups: dict[str, list[str]] = defaultdict(list)
        for pid in pairs:
            groups[disaster_of(pid)].append(pid)
        chosen = []
        for name in sorted(groups):
            members = groups[name]
            chosen += rng.sample(members, min(per_disaster, len(members)))
        pairs = sorted(chosen)
    if limit and len(pairs) > limit:
        pairs = sorted(rng.sample(pairs, limit))
    return pairs


def label_path(data_dir: Path, pid: str) -> Path:
    return data_dir / "labels" / f"{pid}_post_disaster.json"


def target_path(data_dir: Path, pid: str) -> Path:
    return data_dir / "targets" / f"{pid}_post_disaster_target.png"


_RING = re.compile(r"\(\(([^()]+)\)")


def rasterise_labels(label_file: Path, size: tuple[int, int]) -> np.ndarray:
    """Draw the post-disaster building polygons as a class mask (holes ignored)."""
    data = json.loads(label_file.read_text(encoding="utf-8"))
    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for feature in data["features"]["xy"]:
        props = feature.get("properties", {})
        if props.get("feature_type", "building") != "building":
            continue
        value = SUBTYPE_TO_CLASS.get(props.get("subtype", "no-damage"), UNCLASSIFIED)
        match = _RING.search(feature["wkt"])
        if not match:
            continue
        points = [tuple(float(v) for v in p.split()[:2]) for p in match.group(1).split(",")]
        if len(points) >= 3:
            draw.polygon(points, fill=value)
    return np.array(canvas, dtype=np.uint8)


def load_truth(data_dir: Path, pid: str, size: tuple[int, int]) -> np.ndarray:
    target = target_path(data_dir, pid)
    if target.exists():
        return np.array(Image.open(target).convert("L"), dtype=np.uint8)
    return rasterise_labels(label_path(data_dir, pid), size)


def labelled_buildings(data_dir: Path, pid: str) -> dict[str, int] | None:
    path = label_path(data_dir, pid)
    if not path.exists():
        return None
    counts = {"none": 0, "minor": 0, "major": 0, "destroyed": 0, "unclassified": 0}
    names = {1: "none", 2: "minor", 3: "major", 4: "destroyed", UNCLASSIFIED: "unclassified"}
    for feature in json.loads(path.read_text(encoding="utf-8"))["features"]["xy"]:
        props = feature.get("properties", {})
        if props.get("feature_type", "building") == "building":
            counts[names[SUBTYPE_TO_CLASS.get(props.get("subtype"), UNCLASSIFIED)]] += 1
    return counts


# --------------------------------------------------------------------- inference


def run_mode(mode: str, pre: Path, post: Path, work: Path) -> Path:
    if mode == "stub":
        return _make_stub_mask(pre, post, work)[0]
    if mode == "docker":
        return _run_docker_baseline(pre, post, work)
    if mode == "pytorch":
        return _run_pytorch_inference(pre, post, work)[0]
    raise ValueError(f"unknown mode {mode}")


# ----------------------------------------------------------------------- metrics


def confusion(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Rows: truth 0-4 plus 5 (un-classified building). Columns: prediction 0-4."""
    pred = np.clip(pred.astype(np.int64), 0, 4)
    truth = truth.astype(np.int64)
    truth = np.where(truth > 4, UNCLASSIFIED, truth)
    return np.bincount(truth.ravel() * 5 + pred.ravel(), minlength=30).reshape(6, 5)


def f1_from(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def xview2_scores(m: np.ndarray) -> dict:
    """xView2 challenge metrics from a pooled confusion matrix."""
    building_rows = m[1:6]
    loc_tp = building_rows[:, 1:].sum()
    loc_fn = building_rows[:, 0].sum()
    loc_fp = m[0, 1:].sum()
    loc_p, loc_r, loc_f1 = f1_from(loc_tp, loc_fp, loc_fn)

    # Damage is scored only on pixels that are buildings in the ground truth;
    # predicting background there is a miss for the true class.
    dmg = m[1:5]
    per_class = {}
    for c in DAMAGE_CLASSES:
        tp = dmg[c - 1, c]
        fp = dmg[:, c].sum() - tp
        fn = dmg[c - 1].sum() - tp
        p, r, f = f1_from(tp, fp, fn)
        per_class[CLASSES[c]] = {"precision": p, "recall": r, "f1": f, "support_px": int(dmg[c - 1].sum())}
    f1s = [v["f1"] for v in per_class.values()]
    dmg_f1 = len(f1s) / sum(1.0 / (f + 1e-6) for f in f1s)
    # Not part of the challenge score: damaged (minor, major or destroyed) against
    # everything else over the whole image, ignoring which damage grade was given.
    bin_tp = m[2:5, 2:5].sum()
    bin_fp = m[[0, 1, 5], 2:5].sum()
    bin_fn = m[2:5, 0:2].sum()
    bin_p, bin_r, bin_f1 = f1_from(bin_tp, bin_fp, bin_fn)
    return {
        "localization": {"precision": loc_p, "recall": loc_r, "f1": loc_f1},
        "binary_damage": {"precision": bin_p, "recall": bin_r, "f1": bin_f1},
        "damage_f1": dmg_f1,
        "damage_per_class": per_class,
        "overall": 0.3 * loc_f1 + 0.7 * dmg_f1,
    }


def zone_vector(mask_path: Path) -> tuple[np.ndarray, int]:
    """Priority score of every grid cell in row-major order (0 where no buildings)."""
    rows, cols = settings.grid_rows, settings.grid_cols
    result = score_mask(mask_path, rows, cols)
    w, h = result.image_size
    cell_w, cell_h = max(1, w // cols), max(1, h // rows)
    scores = np.zeros(rows * cols)
    for zone in result.zones:
        x0, y0 = zone.bbox[0], zone.bbox[1]
        scores[min(y0 // cell_h, rows - 1) * cols + min(x0 // cell_w, cols - 1)] = zone.priority_score
    return scores, result.summary.total_buildings


def ranking_agreement(pred: np.ndarray, truth: np.ndarray) -> dict:
    """How well the predicted zone priorities reproduce the ground-truth priorities."""
    out: dict = {"spearman": None, "top1_hit": None, f"top{TOP_K}_overlap": None}
    if np.ptp(truth) > 0 and np.ptp(pred) > 0:
        out["spearman"] = float(spearmanr(pred, truth).statistic)
    elif np.ptp(truth) > 0:
        out["spearman"] = 0.0
    damaged = np.flatnonzero(truth > 0)
    if damaged.size == 0:
        return out  # nothing to prioritise in this image
    best = set(np.flatnonzero(truth == truth.max()))
    out["top1_hit"] = float(int(np.argmax(pred)) in best) if pred.max() > 0 else 0.0
    k = min(TOP_K, damaged.size)
    true_top = set(np.argsort(-truth, kind="stable")[:k])
    pred_top = set(np.argsort(-pred, kind="stable")[:k]) if pred.max() > 0 else set()
    out[f"top{TOP_K}_overlap"] = len(true_top & pred_top) / k
    return out


def component_counts(mask: np.ndarray) -> dict[str, int]:
    return building_counts_for_region(mask).model_dump()


# ---------------------------------------------------------------------- per pair


def evaluate_pair(data_dir: Path, pid: str, mode: str, out: Path) -> dict:
    cache = out / "pairs" / mode / f"{pid}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    images = data_dir / "images"
    pre, post = images / f"{pid}_pre_disaster.png", images / f"{pid}_post_disaster.png"
    mask_dir = out / "masks" / mode
    mask_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / re.sub(r"[^A-Za-z0-9_-]", "_", pid)
        started = time.perf_counter()
        produced = run_mode(mode, pre, post, work)
        infer_s = time.perf_counter() - started
        mask_path = mask_dir / f"{pid}.png"
        shutil.copyfile(produced, mask_path)

    pred = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
    truth = load_truth(data_dir, pid, (pred.shape[1], pred.shape[0]))
    if truth.shape != pred.shape:
        pred = np.array(Image.fromarray(pred).resize(truth.shape[::-1], Image.NEAREST))

    started = time.perf_counter()
    pred_zones, _ = zone_vector(mask_path)
    score_s = time.perf_counter() - started

    with tempfile.TemporaryDirectory() as tmp:
        truth_png = Path(tmp) / "truth.png"
        # Zone scoring treats un-classified buildings as undamaged.
        Image.fromarray(np.where(truth > 4, 1, truth).astype(np.uint8)).save(truth_png)
        truth_zones, _ = zone_vector(truth_png)

    result = {
        "pair_id": pid,
        "disaster": disaster_of(pid),
        "mode": mode,
        "inference_seconds": infer_s,
        "scoring_seconds": score_s,
        "confusion": confusion(pred, truth).tolist(),
        "pred_zone_scores": pred_zones.tolist(),
        "truth_zone_scores": truth_zones.tolist(),
        "ranking": ranking_agreement(pred_zones, truth_zones),
        "pred_components": component_counts(pred),
        "truth_components": component_counts(np.where(truth > 4, 1, truth)),
        "labelled_buildings": labelled_buildings(data_dir, pid),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result), encoding="utf-8")
    return result


def total(counts: dict | None) -> int | None:
    return None if counts is None else sum(counts.values())


# ----------------------------------------------------------------- aggregation


def bootstrap(values: list[float], fn, rng: np.random.Generator) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    stats = [fn([values[i] for i in row]) for row in idx]
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def mean_ci(values: list[float | None], rng: np.random.Generator) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "ci95": [None, None], "n": 0}
    lo, hi = bootstrap(vals, lambda s: float(np.mean(s)), rng)
    return {"mean": float(np.mean(vals)), "ci95": [lo, hi], "n": len(vals)}


def aggregate(rows: list[dict], rng: np.random.Generator) -> dict:
    mats = [np.array(r["confusion"]) for r in rows]
    pooled = sum(mats)
    scores = xview2_scores(pooled)
    for key, pick in (
        ("localization_f1", lambda s: s["localization"]["f1"]),
        ("damage_f1", lambda s: s["damage_f1"]),
        ("binary_damage_f1", lambda s: s["binary_damage"]["f1"]),
        ("overall", lambda s: s["overall"]),
    ):
        scores.setdefault("ci95", {})[key] = list(
            bootstrap(mats, lambda sample, pick=pick: pick(xview2_scores(sum(sample))), rng)
        )

    count_errors = []
    count_rel = []
    method_errors = []
    for r in rows:
        truth_n = total(r["labelled_buildings"])
        if truth_n is None:
            truth_n = total(r["truth_components"])
        pred_n = total(r["pred_components"])
        count_errors.append(pred_n - truth_n)
        count_rel.append(abs(pred_n - truth_n) / truth_n if truth_n else None)
        if r["labelled_buildings"] is not None:
            method_errors.append(total(r["truth_components"]) - total(r["labelled_buildings"]))

    return {
        "pairs": len(rows),
        "xview2": scores,
        "confusion": pooled.tolist(),
        "ranking": {
            "spearman": mean_ci([r["ranking"]["spearman"] for r in rows], rng),
            "top1_hit": mean_ci([r["ranking"]["top1_hit"] for r in rows], rng),
            f"top{TOP_K}_overlap": mean_ci([r["ranking"][f"top{TOP_K}_overlap"] for r in rows], rng),
        },
        "building_count": {
            "mean_abs_error": mean_ci([abs(e) for e in count_errors], rng),
            "mean_signed_error": mean_ci(count_errors, rng),
            "mean_abs_pct_error": mean_ci(count_rel, rng),
            # Error of the counting method itself: components of a perfect mask
            # against the labelled polygons. Touching buildings merge into one.
            "method_error_on_truth_mask": mean_ci(method_errors, rng),
        },
        "runtime_seconds": {
            "inference": mean_ci([r["inference_seconds"] for r in rows], rng),
            "inference_median": float(np.median([r["inference_seconds"] for r in rows])),
            "inference_p95": float(np.percentile([r["inference_seconds"] for r in rows], 95)),
            "scoring": mean_ci([r["scoring_seconds"] for r in rows], rng),
        },
    }


# ------------------------------------------------------------------------ output


def write_csv(rows: list[dict], path: Path) -> None:
    fields = [
        "mode", "pair_id", "disaster", "loc_f1", "binary_damage_f1", "damage_f1", "overall",
        "spearman", "top1_hit", f"top{TOP_K}_overlap",
        "labelled_buildings", "truth_mask_components", "predicted_components",
        "inference_seconds", "scoring_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            s = xview2_scores(np.array(r["confusion"]))
            writer.writerow({
                "mode": r["mode"], "pair_id": r["pair_id"], "disaster": r["disaster"],
                "loc_f1": round(s["localization"]["f1"], 4),
                "binary_damage_f1": round(s["binary_damage"]["f1"], 4),
                "damage_f1": round(s["damage_f1"], 4),
                "overall": round(s["overall"], 4),
                "spearman": r["ranking"]["spearman"],
                "top1_hit": r["ranking"]["top1_hit"],
                f"top{TOP_K}_overlap": r["ranking"][f"top{TOP_K}_overlap"],
                "labelled_buildings": total(r["labelled_buildings"]),
                "truth_mask_components": total(r["truth_components"]),
                "predicted_components": total(r["pred_components"]),
                "inference_seconds": round(r["inference_seconds"], 3),
                "scoring_seconds": round(r["scoring_seconds"], 4),
            })


def write_charts(by_mode: dict[str, list[dict]], summary: dict, out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping charts")
        return
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
    charts = out / "charts"
    charts.mkdir(exist_ok=True)

    for mode in by_mode:
        m = np.array(summary["modes"][mode]["overall"]["confusion"])[1:5].astype(float)
        norm = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.2, 4))
        ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks(range(5), ["background", "no damage", "minor", "major", "destroyed"], rotation=30, ha="right")
        ax.set_yticks(range(4), ["no damage", "minor", "major", "destroyed"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Ground-truth class")
        for i in range(4):
            for j in range(5):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
        fig.tight_layout()
        fig.savefig(charts / f"confusion_{mode}.png", dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    markers = ["o", "s", "^", "D"]
    top = 1
    for i, (mode, rows) in enumerate(by_mode.items()):
        xs = [total(r["labelled_buildings"]) or total(r["truth_components"]) for r in rows]
        ys = [total(r["pred_components"]) for r in rows]
        top = max(top, *xs, *ys)
        ax.scatter(xs, ys, marker=markers[i % 4], facecolors="none" if i else "black",
                   edgecolors="black", label=MODE_NAMES.get(mode, mode))
    ax.plot([1, top], [1, top], color="gray", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Labelled buildings")
    ax.set_ylabel("Buildings counted from predicted mask")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(charts / "building_counts.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO / "data" / "demo")
    parser.add_argument("--modes", nargs="+", default=["stub"], choices=["stub", "docker", "pytorch"])
    parser.add_argument("--per-disaster", type=int, help="random pairs per disaster (stratified sample)")
    parser.add_argument("--limit", type=int, help="cap on the total number of pairs")
    parser.add_argument("--pairs-file", type=Path, help="text file with one pair id per line")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1, help="pairs evaluated in parallel")
    parser.add_argument("--out", type=Path, default=settings.output_dir / "eval")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.pairs_file:
        pairs = [ln.strip() for ln in args.pairs_file.read_text().splitlines() if ln.strip()]
    else:
        pairs = sample_pairs(discover_pairs(data_dir), args.per_disaster, args.limit, args.seed)
    if not pairs:
        sys.exit(f"No pairs with ground truth found under {data_dir}")
    (out / "pairs.txt").write_text("\n".join(pairs) + "\n", encoding="utf-8")
    print(f"{len(pairs)} pairs from {len({disaster_of(p) for p in pairs})} disasters, modes: {args.modes}")

    by_mode: dict[str, list[dict]] = {}
    failures: list[dict] = []
    for mode in args.modes:
        results: dict[str, dict] = {}
        # Pairs are independent, so they can run side by side. Inference time per
        # pair rises when several run at once; compare timings only between runs
        # with the same --workers.
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(evaluate_pair, data_dir, pid, mode, out): pid for pid in pairs}
            for done, future in enumerate(as_completed(futures), 1):
                pid = futures[future]
                try:
                    row = future.result()
                except Exception as exc:  # keep going: one bad pair must not sink a long run
                    failures.append({"mode": mode, "pair_id": pid, "error": str(exc)[:500]})
                    print(f"[{mode} {done}/{len(pairs)}] {pid}: FAILED {exc}", flush=True)
                    continue
                results[pid] = row
                print(f"[{mode} {done}/{len(pairs)}] {pid}: {row['inference_seconds']:.1f}s", flush=True)
        by_mode[mode] = [results[pid] for pid in pairs if pid in results]

    rng = np.random.default_rng(args.seed)
    summary: dict = {
        "data_dir": str(data_dir),
        "seed": args.seed,
        "grid": [settings.grid_rows, settings.grid_cols],
        "failures": failures,
        "modes": {},
    }
    for mode, rows in by_mode.items():
        if not rows:
            continue
        per_disaster = defaultdict(list)
        for r in rows:
            per_disaster[r["disaster"]].append(r)
        summary["modes"][mode] = {
            "overall": aggregate(rows, rng),
            "per_disaster": {d: aggregate(rs, rng) for d, rs in sorted(per_disaster.items())},
        }

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv([r for rows in by_mode.values() for r in rows], out / "per_pair.csv")
    write_charts({m: r for m, r in by_mode.items() if r}, summary, out)

    for mode, res in summary["modes"].items():
        s = res["overall"]
        x = s["xview2"]
        print(f"\n== {mode} ({s['pairs']} pairs)")
        print(f"localization F1 {x['localization']['f1']:.3f}  damaged-vs-not F1 {x['binary_damage']['f1']:.3f}  damage F1 {x['damage_f1']:.3f}  overall {x['overall']:.3f}")
        print("per class F1: " + ", ".join(f"{k} {v['f1']:.3f}" for k, v in x["damage_per_class"].items()))
        rk = s["ranking"]
        print(f"zone ranking: spearman {rk['spearman']['mean']}  top-1 {rk['top1_hit']['mean']}  "
              f"top-{TOP_K} {rk[f'top{TOP_K}_overlap']['mean']}")
        print(f"building count MAE {s['building_count']['mean_abs_error']['mean']:.1f}  "
              f"inference {s['runtime_seconds']['inference']['mean']:.2f}s/pair")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
