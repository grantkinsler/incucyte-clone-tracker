# incucyte-clone-tracker

A pipeline for tracking clonal expansion of cells in time-lapse phase-contrast incucyte images.

Cells are segmented with [Cellpose](https://cellpose.org) via [NimbusImage](https://nimbusimage.com), tracked with [ultrack](https://github.com/royerlab/ultrack), and then assigned to founder clones using a proximity-based method that is robust to individual tracking errors and automatically corrects for stage drift between timepoints.

## Overview

```
Phase images (incucyte TIFFs)
    │
    ▼  (Cellpose on NimbusImage — manual step via web UI)
    │
    ▼  Step 1: fetch_and_segment  →  labels.zarr
    ▼  Step 2: track              →  tracks.csv
    ▼  Step 3: assign_clones      →  clone_calls_proximity.csv
    ▼  Step 4: gallery            →  clone_gallery_WELL_seedN.png
```

**Key features:**
- Proximity-based clone assignment — errors in individual tracks do not propagate to all descendants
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

# Skip segmentation/tracking if already done — just re-assign clones and visualise
python run_all.py --config config.yaml --well A3 --steps 3 4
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
Downloads polygon annotations from NimbusImage (cached locally as `annotations_t{N}.json`), rasterises them into integer label images, erases 2-px boundaries between touching cells (so ultrack sees them as separate objects), and writes a `(T, H, W)` zarr array.

### Step 2 — Track with ultrack
```bash
python pipeline/02_track.py --config config.yaml --well A3
```
Builds an ultrack graph with Gaussian distance link weights (σ=20 px by default), solves the ILP, and exports `tracks.csv` with columns `track_id, parent_track_id, t, y, x`.

### Step 3 — Assign cells to clones
```bash
python pipeline/03_assign_clones.py --config config.yaml --well A3
```
1. Clusters t=0 founder cells within `merge_dist` px into one clone (handles sister pairs already divided before imaging began).
2. Detects bulk stage shifts between every consecutive frame pair via FFT cross-correlation on a downsampled cell-density image.  Transitions exceeding `shift_threshold` px are automatically corrected.
3. Assigns every segmented cell at each timepoint to the nearest clone centroid, up to `max_radius` px.

Outputs: `clone_calls_proximity.csv` and `clone_summary_proximity.csv`.

### Step 4 — Gallery
```bash
python pipeline/04_gallery.py --config config.yaml --well A3 --seed 42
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
| `tracking` | `sigma` | Gaussian distance weight σ in px (default 20) |
| `clones` | `merge_dist` | Radius to merge nearby t=0 founders (default 60 px) |
| `clones` | `max_radius` | Max distance from clone centroid to accept a cell (default 200 px) |
| `clones` | `shift_threshold` | Transitions above this magnitude are stage-shift corrected (default 50 px) |
| `gallery` | `crop_half` | Half-width of each crop panel in px (default 350) |

---

## Output files

| File | Description |
|---|---|
| `labels.zarr` | `(T, H, W)` integer segmentation masks |
| `tracks.csv` | ultrack tracks: `track_id, parent_track_id, t, y, x` |
| `clone_calls_proximity.csv` | One row per (cell, timepoint): `clone_id, t, y, x, label_id, source` |
| `clone_summary_proximity.csv` | One row per (clone, timepoint): `clone_id, t, n_cells` |
| `clone_gallery_<well>_seed<N>.png` | Visual QC gallery |

---

## Citation

If you use this pipeline, please cite:

- ultrack: [Bragantini et al. 2024](https://github.com/royerlab/ultrack)
- Cellpose: [Stringer et al. 2021](https://www.nature.com/articles/s41592-020-01018-x)
