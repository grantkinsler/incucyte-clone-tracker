# incucyte-clone-tracker

A pipeline for tracking clonal expansion of cells in time-lapse phase-contrast Incucyte images.

Cells are segmented with [Cellpose](https://cellpose.org) via [NimbusImage](https://nimbusimage.com) and then assigned to founder clones using a proximity-based method that is robust to segmentation errors and automatically corrects for stage drift between timepoints.

## Overview

```
Phase images (Incucyte TIFFs)
    │
    ▼  (Cellpose on NimbusImage — manual step via web UI)
    │
    ▼  Step 1: fetch_and_segment  →  labels.zarr
    ▼  Step 2: assign_clones      →  clone_calls_proximity.csv
    ▼  Step 3: gallery            →  clone_gallery_WELL_seedN.png
```

**Key features:**
- No cell tracking required — proximity assignment is self-correcting and does not depend on ILP tracking
- t=0 founder cells read directly from segmentation masks; nearby pairs automatically merged into one clone
- Automatic stage-shift detection and correction via FFT cross-correlation between frames
- Handles missing timepoints (e.g. failed segmentation jobs) gracefully
- All parameters in one YAML config file — no editing Python scripts

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/incucyte-clone-tracker.git
cd incucyte-clone-tracker
```

### 2. Create the conda environment

```bash
conda env create -f environment.yml
conda activate clone-tracker
```

### 3. Set NimbusImage credentials

Add to `~/.zshrc` (or `~/.bashrc`):

```bash
export NI_API_URL="https://app.nimbusimage.com/girder/api/v1"
export NI_API_KEY="YOUR_API_KEY"
```

Then reload: `source ~/.zshrc`

---

## Quick start

### 1. Create your config file

```bash
cp config_example.yaml config.yaml
# Edit config.yaml with your paths, dataset ID, and well names
```

### 2. Run the full pipeline

```bash
# All wells defined in config.yaml
python run_all.py --config config.yaml

# Single well only
python run_all.py --config config.yaml --well A3

# Re-assign clones and regenerate gallery without re-fetching segmentations
python run_all.py --config config.yaml --well A3 --steps 2 3
```

### 3. Review the gallery

Open `outputs/<plate_folder>/<well>/clone_gallery_<well>_seed<N>.png`.  
Each row is one clone, each column is a timepoint.  Highlighted = focus clone, dimmed = other clones, grey = unassigned cells.

---

## Pipeline steps in detail

### Step 1 — Fetch annotations & build `labels.zarr`
```bash
python pipeline/01_fetch_and_segment.py --config config.yaml --well A3
```
Downloads polygon annotations from NimbusImage (cached locally as `annotations_t{N}.json`), rasterises them into integer label images, erases 2-px boundaries between touching cells, and writes a `(T, H, W)` zarr array.

### Step 2 — Assign cells to clones
```bash
python pipeline/02_assign_clones.py --config config.yaml --well A3
```
1. Reads t=0 founder cells directly from `labels.zarr[0]` via `regionprops` and filters by area.
2. Clusters founders within `merge_dist` px into one clone via union-find (handles sister pairs already divided before imaging began).
3. Detects bulk stage shifts between every consecutive frame pair via FFT cross-correlation on a downsampled cell-density image.  Transitions exceeding `shift_threshold` px are automatically corrected.
4. Assigns every segmented cell at each timepoint to the nearest clone centroid, up to `max_radius` px.

Outputs: `clone_calls_proximity.csv` and `clone_summary_proximity.csv`.

### Step 3 — Gallery
```bash
python pipeline/03_gallery.py --config config.yaml --well A3 --seed 42
```
Generates a stratified random sample of clones (small / medium / large by final cell count) and renders a crop gallery for visual QC.

---

## Configuration reference

See [`config_example.yaml`](config_example.yaml) for a fully annotated example.

| Section | Key | Description |
|---|---|---|
| `experiment` | `plate_folder` | Subfolder name under `incucyte_root` |
| `paths` | `incucyte_root` | Directory containing phase TIFF images |
| `paths` | `output_root` | Where zarr, CSV, and PNG outputs are written |
| `nimbusimage` | `dataset_folder_id` | NimbusImage folder ID (from `client.list_datasets()`) |
| `wells` | `xy_index` | XY position index in NimbusImage (0-based) |
| `wells` | `skip_phase_indices` | Sorted indices of phase images to exclude (failed annotations) |
| `segmentation` | `image_shape` | `[H, W]` of each phase image in pixels |
| `segmentation` | `min_area` | Minimum cell area in px² — filters debris (default 80) |
| `segmentation` | `max_area` | Maximum cell area in px² (default 50000) |
| `clones` | `merge_dist` | Radius to merge nearby t=0 founders (default 60 px) |
| `clones` | `max_radius` | Max distance from clone centroid to accept a cell (default 200 px) |
| `clones` | `shift_threshold` | Transitions above this magnitude are stage-shift corrected (default 50 px) |
| `clones` | `shift_downsample` | Downsampling factor for shift detection — higher is faster (default 10) |
| `gallery` | `crop_half` | Half-width of each crop panel in px (default 350) |
| `gallery` | `edge_margin` | Exclude clones within this many px of the image edge (default 350) |
| `gallery` | `n_small` | Number of small clones (2–4 cells at last timepoint) to show |
| `gallery` | `n_med` | Number of medium clones (5–12 cells) to show |
| `gallery` | `n_large` | Number of large clones (13+ cells) to show |
| `gallery` | `seed` | Random seed for clone selection |

---

## Output files

| File | Description |
|---|---|
| `labels.zarr` | `(T, H, W)` integer segmentation masks |
| `clone_calls_proximity.csv` | One row per (cell, timepoint): `clone_id, t, y, x, label_id, source` |
| `clone_summary_proximity.csv` | One row per (clone, timepoint): `clone_id, t, n_cells` |
| `clone_gallery_<well>_seed<N>.png` | Visual QC gallery |

---

## Citation

If you use this pipeline, please cite:

- Cellpose: [Stringer et al. 2021](https://www.nature.com/articles/s41592-020-01018-x)
