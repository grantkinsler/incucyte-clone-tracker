"""
Step 1 — Fetch cellpose annotations from NimbusImage and build labels.zarr.

For each timepoint, polygon annotations are rasterised into integer label
masks and saved as a single zarr array of shape (T, H, W).  A 2-pixel
boundary is erased between touching cells so that they are distinguished
as separate objects in downstream analysis.

Requires NI_API_URL and NI_API_KEY environment variables (set in ~/.zshrc).

Usage:
    python pipeline/01_fetch_and_segment.py --config config.yaml --well A3
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
import zarr
from skimage.draw import polygon as sk_polygon
from skimage.segmentation import find_boundaries


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def fetch_all_annotations(ds, tag, xy_index):
    """Fetch all annotations for a well in one paginated pass; return dict keyed by NimbusImage t index."""
    offset, all_anns = 0, []
    while True:
        batch = ds.annotations.list(tags=[tag], limit=500, offset=offset)
        if not batch:
            break
        all_anns.extend(batch)
        offset += len(batch)

    # Group by timepoint and deduplicate within each timepoint
    by_t = defaultdict(lambda: {"seen": set(), "anns": []})
    for ann in all_anns:
        if ann.location.xy != xy_index:
            continue
        ni_t = ann.location.t
        coords = ann.coordinates
        key = (round(coords[0]["x"]), round(coords[0]["y"]))
        entry = by_t[ni_t]
        if key not in entry["seen"]:
            entry["seen"].add(key)
            entry["anns"].append(ann)

    return {ni_t: v["anns"] for ni_t, v in by_t.items()}


def rasterise_frame(anns, H, W):
    """Convert polygon annotations to an integer label image."""
    label_img = np.zeros((H, W), dtype=np.int32)
    for lbl_id, ann in enumerate(anns, start=1):
        coords = ann.coordinates
        ys = np.array([c["y"] for c in coords])
        xs = np.array([c["x"] for c in coords])
        rr, cc = sk_polygon(ys, xs, shape=(H, W))
        label_img[rr, cc] = lbl_id
    return label_img


def erase_boundaries(label_img):
    """Remove 2-px boundary pixels between touching cells (thick mode)."""
    bnd = find_boundaries(label_img, mode="thick")
    out = label_img.copy()
    out[bnd] = 0
    return out


class _Ann:
    """Minimal annotation wrapper for re-rasterising from cached JSON."""
    def __init__(self, coords):
        self.coordinates = coords


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--well", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    well = args.well
    well_cfg = cfg["wells"][well]
    xy_index = well_cfg["xy_index"]
    skip_indices = set(well_cfg.get("skip_phase_indices", []))

    H, W = cfg["segmentation"]["image_shape"]
    plate = cfg["experiment"]["plate_folder"]
    tag = cfg["nimbusimage"]["annotation_tag"]
    folder_id = cfg["nimbusimage"]["dataset_folder_id"]
    output_dir = Path(cfg["paths"]["output_root"]) / plate / well
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover phase images and build the (sequential zarr index, NimbusImage t index, path) table
    incucyte_root = Path(cfg["paths"]["incucyte_root"]) / plate
    pattern = re.compile(rf"phase_{well}_1_(\d+d\d+h\d+m)\.tif")

    def parse_hours(s):
        m = re.match(r"(\d+)d(\d+)h(\d+)m", s)
        return int(m.group(1)) * 24 + int(m.group(2)) + int(m.group(3)) / 60

    # entries: (hours, file_index, path) sorted by acquisition time
    # file_index == NimbusImage t index (both are 0-based positions in the time series)
    entries = sorted(
        [(parse_hours(m.group(1)), i, f)
         for i, f in enumerate(sorted(incucyte_root.iterdir()))
         if (m := pattern.match(f.name))],
        key=lambda x: x[0],
    )
    # Keep original NimbusImage index (ni_t) alongside the sequential zarr index (t)
    seq_entries = [(h, ni_t, f) for h, ni_t, f in entries if ni_t not in skip_indices]
    T = len(seq_entries)
    print(f"Well={well}  T={T} timepoints (skipped indices: {skip_indices})")

    # Fetch any missing annotation JSON files in a single NimbusImage pass
    missing_ni_t = [ni_t for _, ni_t, _ in seq_entries
                    if not (output_dir / f"annotations_t{ni_t}.json").exists()]
    if missing_ni_t:
        print(f"Fetching annotations from NimbusImage ({len(missing_ni_t)} timepoints missing) …")
        import nimbusimage as ni
        client = ni.connect()
        ds = client.get_dataset(folder_id)
        anns_by_t = fetch_all_annotations(ds, tag, xy_index)
        for ni_t, anns in anns_by_t.items():
            ann_file = output_dir / f"annotations_t{ni_t}.json"
            if not ann_file.exists():
                with open(ann_file, "w") as f:
                    json.dump([a.coordinates for a in anns], f)
        print(f"  Cached annotation JSON for {len(anns_by_t)} timepoints")
    else:
        print("All annotation JSON files already cached — skipping NimbusImage fetch.")

    zarr_path = output_dir / "labels.zarr"
    store = zarr.open(str(zarr_path), mode="w", shape=(T, H, W),
                      chunks=(1, H, W), dtype="int32")

    for t, (time_h, ni_t, _) in enumerate(seq_entries):
        ann_file = output_dir / f"annotations_t{ni_t}.json"
        with open(ann_file) as f:
            raw = json.load(f)
        anns = [_Ann(a) for a in raw]

        frame = rasterise_frame(anns, H, W)
        frame = erase_boundaries(frame)
        store[t] = frame
        print(f"  t={t} (NI t={ni_t}, {time_h:.0f}h): {len(anns)} cells → "
              f"{int((frame > 0).sum()):,} foreground px")

    print(f"\nSaved → {zarr_path}  shape={store.shape}")


if __name__ == "__main__":
    main()
