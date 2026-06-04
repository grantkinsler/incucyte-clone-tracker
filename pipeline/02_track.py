"""
Step 2 — Run ultrack ILP tracking and export tracks.csv.

Reads labels.zarr produced by step 01, builds an ultrack graph with
Gaussian distance weights, solves the ILP, and writes tracks.csv with
columns: track_id, parent_track_id, t, y, x.

Usage:
    python pipeline/02_track.py --config config.yaml --well A3
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import zarr

# skimage compatibility patch required by ultrack
import skimage.util._map_array as _skimage_map_module
_orig = _skimage_map_module.map_array
def _patched(input_arr, input_vals, output_vals, out=None):
    return _orig(np.array(input_arr), np.array(input_vals), np.array(output_vals), out)
_skimage_map_module.map_array = _patched


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--well", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    well = args.well
    plate = cfg["experiment"]["plate_folder"]
    tcfg = cfg["tracking"]
    output_dir = Path(cfg["paths"]["output_root"]) / plate / well
    zarr_path = output_dir / "labels.zarr"

    print(f"Well={well}  Loading labels from {zarr_path}")
    labels_store = zarr.open(str(zarr_path), mode="r")
    T = labels_store.shape[0]

    from ultrack import MainConfig, track, to_tracks_layer
    from ultrack.config import DataConfig, SegmentationConfig, LinkingConfig, TrackingConfig

    config = MainConfig(
        data=DataConfig(working_dir=str(output_dir)),
        segmentation=SegmentationConfig(
            min_area=tcfg["min_area"],
            max_area=tcfg["max_area"],
        ),
        linking=LinkingConfig(
            max_distance=tcfg["max_distance"],
            max_neighbors=tcfg["max_neighbors"],
        ),
        tracking=TrackingConfig(
            division_weight=tcfg["division_weight"],
            appear_weight=tcfg["appear_weight"],
            disappear_weight=tcfg["disappear_weight"],
        ),
    )

    # Build nodes and links from labels
    from ultrack.imgproc import labels_to_edges
    import dask.array as da
    labels_da = da.from_zarr(str(zarr_path))
    _, edges = labels_to_edges(labels_da)

    from ultrack import add_labels
    add_labels(config, labels_da, overwrite="all")

    # Patch node_prob sentinel values
    import sqlite3
    db_path = output_dir / "data.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            f"UPDATE nodes SET node_prob = ? WHERE node_prob < 0",
            (tcfg["node_prob_reward"],)
        )

    # Replace IoU link weights with Gaussian distance weights
    sigma = tcfg["sigma"]
    with sqlite3.connect(str(db_path)) as conn:
        nodes_df = pd.read_sql("SELECT id, t, y, x FROM nodes", conn)
        links_df = pd.read_sql("SELECT id, source_id, target_id FROM links", conn)

    src = nodes_df.set_index("id")[["y", "x"]].loc[links_df["source_id"]].values
    tgt = nodes_df.set_index("id")[["y", "x"]].loc[links_df["target_id"]].values
    dist2 = ((src - tgt) ** 2).sum(axis=1)
    weights = np.exp(-dist2 / (2 * sigma ** 2)).astype(float)

    BATCH = 250_000
    with sqlite3.connect(str(db_path)) as conn:
        for i in range(0, len(links_df), BATCH):
            batch = links_df.iloc[i:i + BATCH]
            conn.executemany(
                "UPDATE links SET weight = ? WHERE id = ?",
                zip(weights[i:i + BATCH].tolist(), batch["id"].tolist()),
            )
            conn.commit()
            print(f"  Updated weights {i}–{min(i+BATCH, len(links_df))}/{len(links_df)}", flush=True)

    # Solve ILP
    from ultrack import solve
    solve(config)

    # Export tracks
    tracks, _ = to_tracks_layer(config)
    tracks_df = pd.DataFrame(tracks, columns=["track_id", "t", "z", "y", "x"])
    tracks_df = tracks_df.drop(columns=["z"], errors="ignore")

    # Add parent_track_id
    from ultrack.tracks import get_tracks_edges_df
    edges_df = get_tracks_edges_df(config)
    parent_map = edges_df.set_index("track_id")["parent_track_id"].to_dict() if not edges_df.empty else {}
    tracks_df["parent_track_id"] = tracks_df["track_id"].map(parent_map).fillna(-1).astype(int)

    out_path = output_dir / "tracks.csv"
    tracks_df.to_csv(out_path, index=False)
    n_div = (tracks_df["parent_track_id"] > 0).sum()
    print(f"\nSaved → {out_path}")
    print(f"  {tracks_df['track_id'].nunique():,} tracks  {n_div:,} division events")


if __name__ == "__main__":
    main()
