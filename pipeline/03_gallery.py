"""
Step 3 — Clone gallery for visual QC.

Generates a PNG gallery where each row is one clone and each column is a
timepoint.  The focus clone is highlighted in colour; other clones in the
crop are dimmed; unassigned cells are grey.

Usage:
    python pipeline/03_gallery.py --config config.yaml --well A3 [--seed 42]
"""

import argparse
import re
from pathlib import Path

import matplotlib.colors as mc
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import yaml
import zarr
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def parse_time_hours(s):
    m = re.match(r"(\d+)d(\d+)h(\d+)m", s)
    return int(m.group(1)) * 24 + int(m.group(2)) + int(m.group(3)) / 60


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--well", required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    well = args.well
    plate = cfg["experiment"]["plate_folder"]
    gcfg = cfg["gallery"]
    H_img, W_img = cfg["segmentation"]["image_shape"]
    well_cfg = cfg["wells"][well]
    skip_indices = set(well_cfg.get("skip_phase_indices", []))

    CROP_HALF   = gcfg["crop_half"]
    EDGE_MARGIN = gcfg["edge_margin"]
    N_SMALL     = gcfg["n_small"]
    N_MED       = gcfg["n_med"]
    N_LARGE     = gcfg["n_large"]
    SEED        = args.seed if args.seed is not None else gcfg["seed"]

    output_dir = Path(cfg["paths"]["output_root"]) / plate / well
    incucyte_dir = Path(cfg["paths"]["incucyte_root"]) / plate

    # Load phase images (skip missing frames)
    pattern = re.compile(rf"phase_{well}_1_(\d+d\d+h\d+m)\.tif")
    all_entries = sorted(
        [(parse_time_hours(m.group(1)), i, f)
         for i, f in enumerate(sorted(incucyte_dir.iterdir()))
         if (m := pattern.match(f.name))],
        key=lambda x: x[0],
    )
    seq_entries = [(h, f) for h, i, f in all_entries if i not in skip_indices]

    calls = pd.read_csv(output_dir / "clone_calls_proximity.csv")
    labels_store = zarr.open(str(output_dir / "labels.zarr"), mode="r")
    T = min(int(calls["t"].max()) + 1, labels_store.shape[0])

    time_hours = [h for h, _ in seq_entries[:T]]
    phase_imgs = [tifffile.imread(str(f)) for _, f in seq_entries[:T]]
    H, W = phase_imgs[0].shape
    print(f"Loaded {T} phase images: {', '.join(f'{h:.0f}h' for h in time_hours)}")

    # Clone colour LUT
    n_clones = int(calls["clone_id"].max()) + 1
    phi = 0.6180339887
    idx = np.arange(n_clones)
    clone_rgb = mc.hsv_to_rgb(np.stack([
        (idx * phi) % 1.0,
        0.60 + 0.25 * ((idx * 0.31) % 1.0),
        0.85 + 0.15 * ((idx * 0.17) % 1.0),
    ], axis=1)).astype(np.float32)

    UNASSIGNED_RGBA = np.array([0.30, 0.30, 0.30, 0.20], dtype=np.float32)
    ALPHA_MAIN  = 0.72
    ALPHA_OTHER = 0.15

    label_meta: dict = {t: {} for t in range(T)}
    for _, row in calls[calls["t"] < T].iterrows():
        t, lbl, cid, src = int(row["t"]), int(row["label_id"]), int(row["clone_id"]), str(row["source"])
        label_meta[t][lbl] = (cid, src)

    founders = (calls[(calls["t"] == 0) & (calls["clone_id"] >= 0)]
                .groupby("clone_id")
                .apply(lambda g: list(zip(g["y"], g["x"])))
                .to_dict())

    t6_size = (calls[(calls["clone_id"] >= 0) & (calls["t"] == T - 1)]
               .groupby("clone_id")["label_id"].nunique()
               .to_dict())
    t0_pos = (calls[(calls["clone_id"] >= 0) & (calls["t"] == 0)]
              .groupby("clone_id")[["y", "x"]].mean())
    t_last_pos = (calls[(calls["clone_id"] >= 0) & (calls["t"] == T - 1)]
                  .groupby("clone_id")[["y", "x"]].mean())

    rng = np.random.default_rng(SEED)

    def pick_clones(size_min, size_max, n_pick):
        pool = [
            cid for cid, sz in t6_size.items()
            if size_min <= sz <= size_max
            and cid in t0_pos.index and cid in t_last_pos.index
            and EDGE_MARGIN < t0_pos.loc[cid, "y"] < H_img - EDGE_MARGIN
            and EDGE_MARGIN < t0_pos.loc[cid, "x"] < W_img - EDGE_MARGIN
        ]
        if not pool:
            return []
        sample = pool if len(pool) <= n_pick else list(
            rng.choice(pool, size=min(n_pick * 4, len(pool)), replace=False)
        )
        def key(c):
            n_f = len(founders.get(c, []))
            has_s = calls[(calls["clone_id"] == c) & (calls["source"] != "t0")].shape[0] > 0
            return (-int(n_f > 1) - int(has_s),)
        sample.sort(key=key)
        return sample[:n_pick]

    chosen = pick_clones(2, 4, N_SMALL) + pick_clones(5, 12, N_MED) + pick_clones(13, 999, N_LARGE)
    print(f"Selected {len(chosen)} clones (seed={SEED})")

    stroke = [pe.withStroke(linewidth=2, foreground="black")]

    def make_crop(ax, t_idx, cy, cx, focus_clone):
        y0 = int(np.clip(cy - CROP_HALF, 0, H))
        y1 = int(np.clip(cy + CROP_HALF, 0, H))
        x0 = int(np.clip(cx - CROP_HALF, 0, W))
        x1 = int(np.clip(cx + CROP_HALF, 0, W))
        ax.imshow(phase_imgs[t_idx][y0:y1, x0:x1], cmap="gray", origin="upper")
        lbl = np.array(labels_store[t_idx, y0:y1, x0:x1])
        max_lbl = int(lbl.max())
        if max_lbl == 0:
            return
        lut = np.zeros((max_lbl + 1, 4), dtype=np.float32)
        for lbl_id, (cid, src) in label_meta[t_idx].items():
            if lbl_id > max_lbl:
                continue
            if cid == focus_clone:
                lut[lbl_id, :3] = clone_rgb[cid]
                lut[lbl_id, 3] = ALPHA_MAIN
            elif cid >= 0:
                lut[lbl_id, :3] = clone_rgb[cid]
                lut[lbl_id, 3] = ALPHA_OTHER
            else:
                lut[lbl_id] = UNASSIGNED_RGBA
        ax.imshow(lut[lbl], origin="upper")
        focus_color = tuple(clone_rgb[focus_clone].tolist())
        for prop in regionprops(lbl):
            min_row, min_col, _, _ = prop.bbox
            meta = label_meta[t_idx].get(prop.label)
            if meta and meta[0] == focus_clone:
                color, fs = focus_color, 6
            else:
                color, fs = "white", 5
            ax.text(min_col, min_row - 3, str(prop.label),
                    fontsize=fs, color=color, ha="left", va="bottom",
                    path_effects=stroke)

    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, T, figsize=(T * 4, n_rows * 4), squeeze=False)
    fig.patch.set_facecolor("black")
    fig.suptitle(
        f"Clone gallery — {cfg['experiment']['name']}  well={well}  seed={SEED}\n"
        f"highlight=focus clone · dim=other clones · grey=unassigned",
        color="white", fontsize=9,
    )

    for row, cid in enumerate(chosen):
        cy0, cx0 = t0_pos.loc[cid, "y"], t0_pos.loc[cid, "x"]
        cyn, cxn = t_last_pos.loc[cid, "y"], t_last_pos.loc[cid, "x"]
        centre_y, centre_x = (cy0 + cyn) / 2, (cx0 + cxn) / 2
        sz = t6_size.get(cid, "?")
        axes[row, 0].set_ylabel(
            f"c{cid}\n{sz} cells@t{T-1}\n{len(founders.get(cid,[]))} founder(s)",
            fontsize=6, rotation=0, labelpad=70, va="center", ha="right", color="white",
        )
        for col in range(T):
            ax = axes[row, col]
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("black")
            if row == 0:
                ax.set_title(f"t={col} ({time_hours[col]:.0f}h)", color="white", fontsize=9)
            make_crop(ax, col, centre_y, centre_x, cid)

    plt.tight_layout()
    out_path = output_dir / f"clone_gallery_{well}_seed{SEED}.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="black")
    plt.close()
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
