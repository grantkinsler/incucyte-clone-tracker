"""
Step 2 — Proximity-based clone assignment with automatic stage-shift correction.

Founders are detected across an init window of n_init_frames starting at
init_timepoint (default: 1 frame at t=0).  Within each init frame, isolated
cell pairs within merge_dist px are merged via union-find.  Across init frames,
cells from different frames within max_radius px are connected as the same cell
(handles segmentation misses in the early timepoints).  All connected cells
across the init window share one clone_id.

From the first post-init timepoint onward, every segmented cell is assigned to
the nearest individual cell from the previous `lookback` timepoints
(nearest-cell, not nearest-centroid).

Before assignment, bulk stage shifts are detected between every consecutive
frame pair via FFT cross-correlation on a downsampled cell-density image.
Transitions with |shift| > shift_threshold px are corrected by offsetting
the previous-timepoint cell positions before querying.

Usage:
    python pipeline/02_assign_clones.py --config config.yaml --well A3
"""

import argparse
from collections import deque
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
    LOOKBACK        = ccfg.get("lookback", 1)
    INIT_T          = ccfg.get("init_timepoint", 0)
    N_INIT_FRAMES   = ccfg.get("n_init_frames", 1)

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
    # Multi-frame founder detection: INIT_T .. INIT_T + N_INIT_FRAMES - 1
    # ------------------------------------------------------------------
    well_cfg  = cfg["wells"][well]
    min_area  = well_cfg.get("min_area", cfg["segmentation"].get("min_area", 80))
    max_area  = well_cfg.get("max_area", cfg["segmentation"].get("max_area", 50000))
    INIT_END  = min(INIT_T + N_INIT_FRAMES, T)
    print(f"Init window: t={INIT_T}..{INIT_END-1} ({INIT_END-INIT_T} frame(s))  "
          f"Area filter: min={min_area}  max={max_area}")

    # Collect all cells from the init window.
    # Coordinates are stored in two forms:
    #   (cy, cx)     — original frame coordinates for call_rows / lookback_buf
    #   (cy_ref, cx_ref) — shifted to INIT_T coordinate space for cross-frame union-find
    init_cells   = []   # (t, label, cy, cx)
    init_yx_ref  = []   # (cy_ref, cx_ref) in INIT_T space

    for t_i in range(INIT_T, INIT_END):
        frame_i = np.array(labels_store[t_i])
        props_i = [p for p in regionprops(frame_i) if min_area <= p.area <= max_area]
        del frame_i

        # Cumulative stage correction from INIT_T up to t_i
        cum_dy, cum_dx = 0.0, 0.0
        for t_c in range(INIT_T + 1, t_i + 1):
            if t_c in stage_correction:
                cum_dy += stage_correction[t_c][0]
                cum_dx += stage_correction[t_c][1]

        for p in props_i:
            cy, cx = p.centroid
            init_cells.append((t_i, p.label, cy, cx))
            init_yx_ref.append([cy - cum_dy, cx - cum_dx])
        print(f"  t={t_i}: {len(props_i):,} cells")

    n_init = len(init_cells)
    init_yx_ref = np.array(init_yx_ref, dtype=np.float64) if n_init > 0 else np.empty((0, 2))

    # Union-find over all init cells (integer indices 0..n_init-1)
    _uf = list(range(n_init))

    def _find(x):
        while _uf[x] != x:
            _uf[x] = _uf[_uf[x]]
            x = _uf[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            _uf[rb] = ra

    if n_init > 0:
        # Same-frame: merge isolated pairs within MERGE_DIST (existing behavior)
        for t_i in range(INIT_T, INIT_END):
            fidxs = [i for i, c in enumerate(init_cells) if c[0] == t_i]
            if len(fidxs) < 2:
                continue
            fyx = init_yx_ref[fidxs]
            tree_f = cKDTree(fyx)
            nc = np.array([len(tree_f.query_ball_point(p, r=MERGE_DIST)) - 1 for p in fyx])
            for ii, jj in tree_f.query_pairs(r=MERGE_DIST):
                if nc[ii] == 1 and nc[jj] == 1:
                    _union(fidxs[ii], fidxs[jj])

        # Cross-frame: connect cells from different frames within MAX_RADIUS
        # (same physical cell seen in multiple init frames)
        if N_INIT_FRAMES > 1:
            tree_all = cKDTree(init_yx_ref)
            for i, j in tree_all.query_pairs(r=MAX_RADIUS):
                if init_cells[i][0] != init_cells[j][0]:
                    _union(i, j)

    roots = sorted({_find(i) for i in range(n_init)})
    root_to_clone = {r: cid for cid, r in enumerate(roots)}
    cell_clone_id = [root_to_clone[_find(i)] for i in range(n_init)]
    n_clones = len(roots)
    n_same_frame_merged = n_init - len({_find(i) for i in range(n_init) if
                                        any(init_cells[j][0] == init_cells[i][0]
                                            for j in range(n_init) if j != i and _find(j) == _find(i))})
    print(f"Init window: {n_init:,} cells → {n_clones:,} clones")

    # Build call rows for all init frames; seed lookback_buf in chronological order
    call_rows = []
    lookback_buf: deque = deque(maxlen=LOOKBACK)

    for t_i in range(INIT_T, INIT_END):
        t_yx, t_cid = [], []
        for i, (t, lbl, cy, cx) in enumerate(init_cells):
            if t != t_i:
                continue
            cid = cell_clone_id[i]
            call_rows.append({"clone_id": cid, "t": t_i, "y": cy, "x": cx,
                               "label_id": lbl, "source": "init"})
            t_yx.append([cy, cx])
            t_cid.append(cid)
        t_yx_arr  = np.array(t_yx,  dtype=np.float64) if t_yx  else np.empty((0, 2))
        t_cid_arr = np.array(t_cid, dtype=int)         if t_cid else np.empty(0, dtype=int)
        lookback_buf.append((t_yx_arr, t_cid_arr))
        print(f"  t={t_i}: {len(t_yx):,} init cells assigned")

    # ------------------------------------------------------------------
    # Proximity assignment INIT_END..T-1  (nearest individual cell, lookback)
    # ------------------------------------------------------------------
    print(f"Proximity assignment t={INIT_END}..{T-1} "
          f"(MAX_RADIUS={MAX_RADIUS}px, nearest-cell, lookback={LOOKBACK}) …")
    for t in range(INIT_END, T):
        frame = np.array(labels_store[t])
        if not np.any(frame > 0):
            print(f"  t={t}: empty — skipped")
            lookback_buf.append((np.empty((0, 2)), np.empty(0, dtype=int)))
            del frame
            continue

        props = regionprops(frame)
        correction = stage_correction.get(t, (0, 0))

        # Stack all cells in the lookback window.
        # Apply the current stage correction to ALL of them — the approximation
        # error for older frames is <30 px, well below MAX_RADIUS.
        yx_parts  = [f[0] for f in lookback_buf if len(f[0]) > 0]
        cid_parts = [f[1] for f in lookback_buf if len(f[1]) > 0]
        query_yx  = np.vstack(yx_parts)  if yx_parts  else np.empty((0, 2))
        query_cid = np.concatenate(cid_parts) if cid_parts else np.empty(0, dtype=int)

        if correction != (0, 0):
            query_yx = query_yx + np.array(correction, dtype=np.float64)
        kdtree = cKDTree(query_yx)

        cell_yx = np.array([p.centroid for p in props])
        dists, idxs = kdtree.query(cell_yx, k=1)

        new_yx  = []
        new_cid = []
        n_assigned = 0
        for prop, dist, idx in zip(props, dists, idxs):
            cy, cx = prop.centroid
            if dist <= MAX_RADIUS:
                cid = int(query_cid[idx])
                call_rows.append({"clone_id": cid, "t": t, "y": cy, "x": cx,
                                   "label_id": prop.label, "source": "proximity"})
                new_yx.append([cy, cx])
                new_cid.append(cid)
                n_assigned += 1
            else:
                call_rows.append({"clone_id": -1, "t": t, "y": cy, "x": cx,
                                   "label_id": prop.label, "source": "unassigned"})

        new_yx_arr  = np.array(new_yx,  dtype=np.float64) if new_yx  else np.empty((0, 2))
        new_cid_arr = np.array(new_cid, dtype=int)         if new_cid else np.empty(0, dtype=int)
        lookback_buf.append((new_yx_arr, new_cid_arr))

        del frame
        corr_str = (f"  [corrected dy={correction[0]:+.0f} dx={correction[1]:+.0f}]"
                    if correction != (0, 0) else "")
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
        n     = (unassigned["t"] == t).sum()
        total = (calls["t"] == t).sum()
        if total > 0:
            tag = " [init]" if t < INIT_END else ""
            print(f"  t={t}: {n:,}/{total:,} unassigned ({100*n/total:.1f}%){tag}")


if __name__ == "__main__":
    main()
