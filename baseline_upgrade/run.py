"""Run validation selection followed by frozen test evaluation."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from baseline_upgrade.compat import ROOT, evaluation_functions, original_msa
from baseline_upgrade.detector import Config, compute_features, predict_features
from baseline_upgrade.objects import IOU_LEVELS, evaluate_objects, ground_truth


DATASET = "korea_90m"
PIXEL_M = 90.0
SEED = 42
PRIMARY_IOU = 0.10


def configurations(legacy_threshold):
    choices = {"B0": Config("B0", legacy_threshold)}
    slopes = (0.25, 0.5, 0.75, 1.0)
    for slope in slopes:
        choices[f"B0_s{slope:g}"] = Config("B0", slope)
    for method, slopes, deviations, ks in [
        ("B1", (0.5, 0.75, 1.0), (15, 30, 60), (0,)),
        ("B2", (0.5, 0.75, 1.0), (8, 15, 30), (2, 4)),
    ]:
        for slope, deviation, k in product(slopes, deviations, ks):
            choices[f"{method}_s{slope:g}_d{deviation}_k{k}"] = Config(method, slope, deviation, k)
    return choices


def load_block(block_id, sheets, split):
    path = ROOT / "data/errors" / f"{block_id}.npz"
    with np.load(path, allow_pickle=False) as source:
        if source["split"].item() != split:
            raise ValueError(f"{path}: split mismatch")
        dem, original, label, owner = (source[key] for key in ("dem_err", "dem", "label", "owner"))
    valid = label != 255
    if (dem.ndim != 2 or not dem.shape == original.shape == label.shape == owner.shape
            or not np.isin(label, (0, 1, 2, 3, 4, 255)).all()
            or not np.isfinite(dem[valid]).all()
            or not np.isin(owner[valid], sheets.index).all()):
        raise ValueError(f"{path}: inconsistent DEM, label or owner metadata")
    return dem, original, label, owner, valid


def clean_masks(dem, original, label, owner, sheets, valid):
    clean = np.zeros_like(valid)
    steep = np.zeros_like(valid)
    slope_degrees = evaluation_functions()["slope_degrees"]
    for index in sheets.index:
        pixels = valid & (owner == index)
        if not pixels.any() or np.any(label[pixels]) or np.any(dem[pixels] != original[pixels]):
            continue
        rows, cols = np.nonzero(pixels)
        bounds = np.s_[rows.min():rows.max()+1, cols.min():cols.max()+1]
        clean |= pixels
        steep[bounds] |= slope_degrees(original[bounds], pixels[bounds], PIXEL_M) >= 30
    return clean, steep


def summarize(counts, choices, split):
    funcs = evaluation_functions()
    ratio = funcs["ratio"]
    results = []
    for experiment, config in choices.items():
        c = counts[experiment]
        row = {
            "dataset": DATASET, "split": split, "experiment_id": experiment,
            **asdict(config), "seed": SEED, **dict(c),
            **funcs["metrics_from_counts"]({key: c[key] for key in ("tp", "fp", "fn", "tn")}),
            "valid_area_km2": c["valid_pixels"] * PIXEL_M**2 / 1e6,
            "fp_area_km2": c["fp"] * PIXEL_M**2 / 1e6,
            "review_fraction": ratio(c["tp"] + c["fp"], c["valid_pixels"]),
            "fp_fraction_valid": ratio(c["fp"], c["valid_pixels"]),
            "clean_fpr": ratio(c["clean_fp"], c["clean_pixels"]),
            "clean_steep_fpr": ratio(c["steep_fp"], c["steep_pixels"]),
            "seconds_per_sheet": ratio(c["inference_seconds"], c["sheets"]),
        }
        for cutoff in IOU_LEVELS:
            suffix = f"{cutoff:.2f}"
            tp = c[f"matched_{suffix}"]
            row[f"object_recall_{suffix}"] = ratio(tp, c["gt_objects"])
            row[f"object_miss_rate_{suffix}"] = ratio(c["gt_objects"] - tp, c["gt_objects"])
            row[f"object_precision_{suffix}"] = ratio(tp, c["pred_objects"])
            row[f"fp_objects_{suffix}"] = c["pred_objects"] - tp
            row[f"fp_objects_per_sheet_{suffix}"] = ratio(c["pred_objects"] - tp, c["sheets"])
            row[f"unmatched_area_km2_{suffix}"] = c[f"unmatched_px_{suffix}"] * PIXEL_M**2 / 1e6
            for kind in range(1, 5):
                n = c[f"gt_class_{kind}"]
                hit = c[f"matched_{suffix}_class_{kind}"]
                row[f"object_recall_{suffix}_class_{kind}"] = ratio(hit, n)
                row[f"object_miss_rate_{suffix}_class_{kind}"] = ratio(n - hit, n)
        results.append(row)
    return pd.DataFrame(results)


def run_split(split, groups, choices, *, capture=False):
    counts = {name: Counter() for name in choices}
    object_rows = []
    plot_example = None
    binary_counts = evaluation_functions()["binary_counts"]
    for block_id, sheets in groups:
        dem, original, label, owner, valid = load_block(block_id, sheets, split)
        clean, steep = clean_masks(dem, original, label, owner, sheets, valid)
        truth = ground_truth(label)
        ids, classes, gt_area = truth
        if capture:
            slopes = evaluation_functions()["slope_degrees"](original, valid, PIXEL_M)
            steep_counts = np.bincount(ids[slopes >= 30], minlength=len(classes))
            slope_counts = np.bincount(ids[np.isfinite(slopes)], minlength=len(classes))
            terrain = np.where(
                slope_counts == 0, "unknown",
                np.where(2 * steep_counts >= slope_counts, "mostly_steep", "other"),
            )
        cache = {}
        masks = {}
        for name, config in choices.items():
            key = (config.method, config.window, config.min_neighbors)
            if key not in cache:
                start = perf_counter()
                features = compute_features(dem, valid, config, (PIXEL_M, PIXEL_M), original_msa())
                cache[key] = features, perf_counter() - start
            features, feature_seconds = cache[key]
            start = perf_counter()
            _, pred = predict_features(features, valid, config)
            elapsed = feature_seconds + perf_counter() - start

            c = counts[name]
            c.update(binary_counts(pred[valid], label[valid]))
            c.update({
                "blocks": 1, "sheets": len(sheets), "inference_seconds": elapsed,
                "valid_pixels": int(valid.sum()), "gt_objects": len(classes) - 1,
                "clean_pixels": int(clean.sum()), "clean_fp": int(pred[clean].sum()),
                "steep_pixels": int(steep.sum()), "steep_fp": int(pred[steep].sum()),
            })
            pred_area, matches = evaluate_objects(pred, valid, truth)
            c["pred_objects"] += len(pred_area) - 1
            for kind in range(1, 5):
                c[f"gt_class_{kind}"] += int(np.count_nonzero(classes == kind))
            for cutoff, (gt, matched_pred, ious) in matches.items():
                suffix = f"{cutoff:.2f}"
                c[f"matched_{suffix}"] += len(gt)
                c[f"unmatched_px_{suffix}"] += int(pred_area[1:].sum() - pred_area[matched_pred + 1].sum())
                for kind in range(1, 5):
                    c[f"matched_{suffix}_class_{kind}"] += int(np.count_nonzero(classes[gt + 1] == kind))
                if capture:
                    matched = dict(zip(gt + 1, ious))
                    object_rows.extend({
                        "dataset": DATASET, "split": split, "experiment_id": name, "block_id": block_id,
                        "object_id": f"{block_id}:{component}", "class_id": int(classes[component]),
                        "gt_pixels": int(gt_area[component]), "iou_cutoff": cutoff,
                        "original_terrain": terrain[component],
                        "detected": component in matched, "match_iou": matched.get(component, np.nan),
                    } for component in range(1, len(classes)))
            if name in {"B0", "B2"} and capture and plot_example is None:
                masks[name] = (pred, matches[PRIMARY_IOU][0])
        if len(masks) == 2:
            added = np.setdiff1d(masks["B2"][1], masks["B0"][1])
            if added.size:
                component = added[np.argmin(gt_area[added + 1])] + 1
                rr, cc = np.nonzero(ids == component)
                bounds = np.s_[max(0, rr.min()-20):rr.max()+21, max(0, cc.min()-20):cc.max()+21]
                plot_example = (
                    block_id, component, dem[bounds].copy(), label[bounds].copy(),
                    masks["B0"][0][bounds].copy(), masks["B2"][0][bounds].copy(),
                )
        print(f"{split}: {block_id} ({len(sheets)} sheets)", flush=True)
    return summarize(counts, choices, split), object_rows, plot_example


def select_operating_points(validation, choices):
    tuned = validation[validation.experiment_id.str.startswith("B0_s")].sort_values(
        ["f1", "fp_fraction_valid"], ascending=[False, True]
    ).iloc[0]
    selected = {"B0": choices["B0"], "B0_tuned": choices[tuned.experiment_id]}
    selected_ids = {"B0": "B0", "B0_tuned": tuned.experiment_id}
    for method in ("B1", "B2"):
        rows = validation[validation.method == method]
        feasible = rows[rows.fp_fraction_valid <= tuned.fp_fraction_valid]
        if feasible.empty:
            feasible = rows
        eligible = feasible[feasible.f1 >= 0.95 * feasible.f1.max()]
        best = eligible.sort_values(
            ["object_recall_0.10", "fp_fraction_valid", "f1"], ascending=[False, True, False]
        ).iloc[0]
        selected[method] = choices[best.experiment_id]
        selected_ids[method] = best.experiment_id
    b2 = validation[validation.method == "B2"].copy()
    b2["fp_gap"] = (b2.fp_fraction_valid - tuned.fp_fraction_valid).abs()
    closest = b2.sort_values(["fp_gap", "object_recall_0.10"], ascending=[True, False]).iloc[0]
    selected["B2_nearest_fp"] = choices[closest.experiment_id]
    selected_ids["B2_nearest_fp"] = closest.experiment_id
    return selected, selected_ids


def save_example(example, output):
    if example is None:
        return
    import matplotlib.pyplot as plt

    block, component, dem, label, b0, b2 = example
    valid = label != 255
    actual = valid & (label > 0)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    panels = [
        (dem, "Error DEM (m)", "terrain"), (label, "Ground truth (classes 0–4)", "viridis"),
        (b0, "B0 detection", "gray"), (b2, "B2 detection", "gray"),
        (actual & (b0 == 0), "B0 missed pixels", "Reds"),
        (~actual & (b2 == 1), "B2 false-positive pixels", "Reds"),
    ]
    for ax, (data, title, cmap) in zip(axes.flat, panels):
        color_range = {} if title == "Error DEM (m)" else {
            "vmin": 0, "vmax": 4 if title.startswith("Ground truth") else 1,
        }
        ax.imshow(np.where(valid, data, np.nan), cmap=cmap, interpolation="nearest", **color_range)
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle(f"Test block {block} | GT object {block}:{component} matched by B2")
    fig.savefig(output / "test_example.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Evaluate two validation blocks only")
    parser.add_argument("--legacy-threshold", type=float, required=True, help="Preserved B0 threshold in m/m")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.legacy_threshold) or args.legacy_threshold <= 0:
        parser.error("--legacy-threshold must be positive and finite")
    if args.output.resolve().is_relative_to(ROOT / "outputs/baseline"):
        parser.error("Use a separate output directory from the original baseline")
    np.random.seed(SEED)
    table = pd.read_csv(ROOT / "splits/split.csv", dtype={"sheet_id": str, "block_id": str})
    groups = {
        split: list(rows.groupby("block_id", sort=True))
        for split, rows in table.groupby("split")
    }
    if table.groupby("block_id")["split"].nunique().gt(1).any():
        raise ValueError("A block spans multiple splits")
    choices = configurations(args.legacy_threshold)
    if args.smoke:
        choices = {"B0": choices["B0"], "B1": Config("B1", 0.75), "B2": Config("B2", 0.75)}
    validation, _, _ = run_split(
        "validation", groups["validation"][:2] if args.smoke else groups["validation"], choices
    )
    args.output.mkdir(parents=True, exist_ok=True)
    validation.to_csv(args.output / "validation.csv", index=False)
    if args.smoke:
        return

    selected, source_ids = select_operating_points(validation, choices)
    (args.output / "selected.json").write_text(json.dumps({
        name: {"validation_id": source_ids[name], **asdict(config)}
        for name, config in selected.items()
    }, indent=2) + "\n", encoding="utf-8")
    test, objects, example = run_split("test", groups["test"], selected, capture=True)
    test.to_csv(args.output / "test.csv", index=False)
    object_table = pd.DataFrame(objects)
    object_table.to_csv(args.output / "test_objects.csv", index=False)
    object_table["size_px"] = pd.cut(
        object_table.gt_pixels, [0, 9, 99, np.inf], labels=["1–9", "10–99", "100+"]
    )
    size_summary = object_table.groupby(
        ["experiment_id", "iou_cutoff", "class_id", "size_px"], observed=True
    ).detected.agg(gt_objects="size", matched_objects="sum", object_recall="mean")
    size_summary.to_csv(args.output / "test_object_sizes.csv")
    terrain_summary = object_table.groupby(
        ["experiment_id", "iou_cutoff", "original_terrain"], observed=True
    ).detected.agg(gt_objects="size", matched_objects="sum", object_recall="mean")
    terrain_summary.to_csv(args.output / "test_object_terrain.csv")
    save_example(example, args.output)


if __name__ == "__main__":
    main()
