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
from pathlib import Path

import numpy as np
import yaml
import zarr
from skimage.draw import polygon as sk_polygon
from skimage.segmentation import find_boundaries


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def paginated_annotations(ds, tag, xy_index, t):
    """Fetch all annotations for a given well XY index and timepoint."""
    import nimbusimage as ni
    offset, anns = 0, []
    while True:
        batch = ds.annotations.list(tags=[tag], limit=500, offset=offset)
        if not batch:
            break
        anns.extend(batch)
        offset += 500

    # Filter to this well (location.xy == xy_index) and timepoint
    well_anns = [a for a in anns if a.location.xy == xy_index and a.location.t == t]

    # Deduplicate (double-submitted jobs produce identical annotation sets)
    seen, unique = set(), []
    for ann in well_anns:
        coords = ann.coordinates
        key = (round(coords[0]["x"]), round(coords[0]["y"]))
        if key not in seen:
            seen.add(key)
            unique.append(ann)
    return unique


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

    import nimbusimage as ni
    client = ni.connect()
    ds = client.get_dataset(folder_id)

    # Find all timepoints present for this well
    incucyte_root = Path(cfg["paths"]["incucyte_root"]) / plate
    pattern = re.compile(rf"phase_{well}_1_(\d+d\d+h\d+m)\.tif")

    def parse_hours(s):
        m = re.match(r"(\d+)d(\d+)h(\d+)m", s)
        return int(m.group(1)) * 24 + int(m.group(2)) + int(m.group(3)) / 60

    entries = sorted(
        [(parse_hours(m.group(1)), i, f)
         for i, f in enumerate(sorted(incucyte_root.iterdir()))
         if (m := pattern.match(f.name))],
        key=lambda x: x[0],
    )
    seq_entries = [(h, f) for h, i, f in entries if i not in skip_indices]
    T = len(seq_entries)
    print(f"Well={well}  T={T} timepoints (skipped indices: {skip_indices})")

    zarr_path = output_dir / "labels.zarr"
    store = zarr.open(str(zarr_path), mode="w", shape=(T, H, W),
                      chunks=(1, H, W), dtype="int32")

    for t, (time_h, _) in enumerate(seq_entries):
        print(f"  t={t} ({time_h:.0f}h): fetching annotations …", flush=True)
        ann_file = output_dir / f"annotations_t{t}.json"

        if ann_file.exists():
            with open(ann_file) as f:
                raw = json.load(f)
            # Re-rasterise from cached JSON
            class _Ann:
                def __init__(self, coords): self.coordinates = coords
            anns = [_Ann(a) for a in raw]
        else:
            anns = paginated_annotations(ds, tag, xy_index, t)
            with open(ann_file, "w") as f:
                json.dump([a.coordinates for a in anns], f)

        frame = rasterise_frame(anns, H, W)
        frame = erase_boundaries(frame)
        store[t] = frame
        print(f"    {len(anns)} cells → {int((frame > 0).sum()):,} foreground px")

    print(f"\nSaved → {zarr_path}  shape={store.shape}")


if __name__ == "__main__":
    main()
