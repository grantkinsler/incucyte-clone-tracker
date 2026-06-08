"""
Step 2 — Proximity-based clone assignment with automatic stage-shift correction.

At t=0, founder cells are read directly from labels.zarr[0] via regionprops
and clustered via union-find (cells within merge_dist px form one clone).
From t=1 onward, every segmented cell is assigned to the nearest clone
centroid from the previous timepoint.  Clone centroids update each timepoint.

Before assignment, bulk stage shifts are detected between every consecutive
frame pair via FFT cross-correlation on a downsampled cell-density image.
Transitions with |shift| > shift_threshold px are corrected by offsetting
the clone centroids before querying.

Usage:
    python pipeline/02_assign_clones.py --config config.yaml --well A3
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import zarr
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from skimage.measure import regionprops


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def make_density_map(frame, ds, H, W):
    props = regionprops(frame)
    if not props:
        return np.zeros((H // ds, W // ds), dtype=np.float32)
    ys = np.array([p.centroid[0] for p in props])
    xs = np.array([p.centroid[1] for p in props])
    img = np.zeros((H // ds, W // ds), dtype=np.float32)
    yi = np.clip((ys / ds).astype(int), 0, img.shape[0] - 1)
    xi = np.clip((xs / ds).astype(int), 0, img.shape[1] - 1)
    np.add.at(img, (yi, xi), 1)
    return img


def xcorr_shift(a, b, ds):
    """Return (dy, dx) px: how much cells in b are shifted relative to a."""
    a = a - a.mean()
    b = b - b.mean()
    cc = fftconvolve(a, b[::-1, ::-1], mode="full")
    peak = np.unravel_index(np.argmax(cc), cc.shape)
    shift_y = (peak[0] - (a.shape[0] - 1)) * ds
    shift_x = (peak[1] - (a.shape[1] - 1)) * ds
    return -shift_y, -shift_x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--well", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    well = args.well
    plate = cfg["experiment"]["plate_folder"]
    ccfg = cfg["clones"]
    H, W = cfg["segmentation"]["image_shape"]
    output_dir = Path(cfg["paths"]["output_root"]) / plate / well

    MERGE_DIST      = ccfg["merge_dist"]
    MAX_RADIUS      = ccfg["max_radius"]
    SHIFT_THRESHOLD = ccfg["shift_threshold"]
    DS              = ccfg["shift_downsample"]

    labels_store = zarr.open(str(output_dir / "labels.zarr"), mode="r")
    T = labels_store.shape[0]
    print(f"Well={well}  T={T} timepoints")

    # ------------------------------------------------------------------
    # Detect stage shifts
    # ------------------------------------------------------------------
    print(f"Detecting stage shifts (ds={DS}x, threshold={SHIFT_THRESHOLD}px) …")
    density_maps = []
    for t in range(T):
        frame = np.array(labels_store[t])
        density_maps.append(make_density_map(frame, DS, H, W))
        del frame

    stage_correction = {}
    for t in range(1, T):
        dy, dx = xcorr_shift(density_maps[t - 1], density_maps[t], DS)
        mag = np.sqrt(dy ** 2 + dx ** 2)
        flag = "  ← CORRECTING" if mag > SHIFT_THRESHOLD else ""
        print(f"  t={t-1}→t={t}:  dy={dy:+.0f}  dx={dx:+.0f}  |shift|={mag:.0f}px{flag}")
        if mag > SHIFT_THRESHOLD:
            stage_correction[t] = (dy, dx)
    del density_maps

    # ------------------------------------------------------------------
    # t=0 founder detection directly from labels.zarr[0]
    # ------------------------------------------------------------------
    well_cfg  = cfg["wells"][well]
    min_area  = well_cfg.get("min_area", cfg["segmentation"].get("min_area", 80))
    max_area  = well_cfg.get("max_area", cfg["segmentation"].get("max_area", 50000))
    print(f"Area filter: min={min_area}  max={max_area}")

    frame0 = np.array(labels_store[0])
    props0 = [p for p in regionprops(frame0)
              if min_area <= p.area <= max_area]
    t0_labels = np.array([p.label for p in props0])
    t0_yx     = np.array([p.centroid for p in props0])
    del frame0

    # Union-find: merge isolated pairs within MERGE_DIST into one clone
    _uf = {lbl: lbl for lbl in t0_labels}

    def _find(x):
        while _uf[x] != x:
            _uf[x] = _uf[_uf[x]]
            x = _uf[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            _uf[rb] = ra

    if len(t0_yx) > 0:
        tree0 = cKDTree(t0_yx)
        neighbor_counts = np.array(
            [len(tree0.query_ball_point(p, r=MERGE_DIST)) - 1 for p in t0_yx]
        )
        for i, j in tree0.query_pairs(r=MERGE_DIST):
            if neighbor_counts[i] == 1 and neighbor_counts[j] == 1:
                _union(t0_labels[i], t0_labels[j])

    roots = sorted({_find(lbl) for lbl in t0_labels})
    root_to_clone = {r: i for i, r in enumerate(roots)}
    t0_clone_id = {lbl: root_to_clone[_find(lbl)] for lbl in t0_labels}
    n_clones = len(roots)
    print(f"t=0: {len(t0_labels):,} cells → {n_clones:,} clones "
          f"({len(t0_labels) - n_clones} pairs merged)")

    # Build t=0 call rows and initialise clone centroids
    call_rows = []
    t0_pts: dict = defaultdict(list)
    for prop, lbl in zip(props0, t0_labels):
        cy, cx = prop.centroid
        cid = t0_clone_id[lbl]
        call_rows.append({"clone_id": cid, "t": 0, "y": cy, "x": cx,
                           "label_id": lbl, "source": "t0"})
        t0_pts[cid].append([cy, cx])

    clone_centroids = {cid: np.mean(pts, axis=0) for cid, pts in t0_pts.items()}
    print(f"  t=0: {len(call_rows):,} founder cells assigned")

    # ------------------------------------------------------------------
    # Proximity assignment t=1..T-1
    # ------------------------------------------------------------------
    print(f"Proximity assignment t=1..{T-1} (MAX_RADIUS={MAX_RADIUS}px) …")
    for t in range(1, T):
        frame = np.array(labels_store[t])
        if not np.any(frame > 0):
            print(f"  t={t}: empty — skipped")
            del frame
            continue

        props = regionprops(frame)
        correction = stage_correction.get(t, (0, 0))
        cid_list = np.array(list(clone_centroids.keys()), dtype=int)
        centroid_arr = np.array([clone_centroids[c] for c in cid_list])
        if correction != (0, 0):
            centroid_arr = centroid_arr + np.array(correction)

        kdtree = cKDTree(centroid_arr)
        cell_yx = np.array([p.centroid for p in props])
        dists, idxs = kdtree.query(cell_yx, k=1)

        new_pts: dict = defaultdict(list)
        n_assigned = 0
        for prop, dist, idx in zip(props, dists, idxs):
            cy, cx = prop.centroid
            if dist <= MAX_RADIUS:
                cid = int(cid_list[idx])
                call_rows.append({"clone_id": cid, "t": t, "y": cy, "x": cx,
                                   "label_id": prop.label, "source": "proximity"})
                new_pts[cid].append([cy, cx])
                n_assigned += 1
            else:
                call_rows.append({"clone_id": -1, "t": t, "y": cy, "x": cx,
                                   "label_id": prop.label, "source": "unassigned"})

        for cid, pts in new_pts.items():
            clone_centroids[cid] = np.mean(pts, axis=0)

        del frame
        corr_str = f"  [corrected dy={correction[0]:+.0f} dx={correction[1]:+.0f}]" if correction != (0, 0) else ""
        print(f"  t={t}: {n_assigned:,}/{len(props):,} assigned "
              f"({len(props)-n_assigned:,} unassigned){corr_str}", flush=True)

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    calls = pd.DataFrame(call_rows).sort_values(["clone_id", "t", "label_id"]).reset_index(drop=True)
    out_calls = output_dir / "clone_calls_proximity.csv"
    calls.to_csv(out_calls, index=False)
    print(f"\nSaved → {out_calls}")

    valid = calls[calls["clone_id"] >= 0]
    summary_rows = []
    for (cid, t), grp in valid.groupby(["clone_id", "t"]):
        summary_rows.append({
            "clone_id": int(cid),
            "t": int(t),
            "n_cells": grp["label_id"].nunique(),
        })
    summary = pd.DataFrame(summary_rows).sort_values(["clone_id", "t"])
    out_summary = output_dir / "clone_summary_proximity.csv"
    summary.to_csv(out_summary, index=False)
    print(f"Saved → {out_summary}")

    last_t = T - 1
    print(f"\nClone size distribution at t={last_t}:")
    tlast = valid[valid["t"] == last_t].groupby("clone_id").size()
    for size, count in tlast.value_counts().sort_index().items():
        print(f"  {size:3d} cells: {count:5d} clones")

    print(f"\nUnassigned cells per timepoint:")
    unassigned = calls[calls["clone_id"] == -1]
    for t in range(T):
        n = (unassigned["t"] == t).sum()
        total = (calls["t"] == t).sum()
        if total > 0:
            print(f"  t={t}: {n:,}/{total:,} unassigned ({100*n/total:.1f}%)")


if __name__ == "__main__":
    main()
