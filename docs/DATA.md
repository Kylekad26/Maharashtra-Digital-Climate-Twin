# Data

## Source

ERA5-Land `ECMWF/ERA5_LAND/DAILY_AGGR` accessed through Google Earth Engine. Daily values are UTC days.
Wide-domain rain networks additionally use NOAA OISST sea-surface-temperature indices.

| Item | Value |
|---|---|
| Area | lon 72.5–81.5, lat 15.5–22.1 |
| Grid | 67 × 91 at 0.1°, 5,661 land cells |
| Period | 2000-01-01 to 2026-09-24 (9,764 days) |
| Train / val / test | 2000–2018 / 2019–2021 / 2022–2025 (2026 partial hindcast) |

## The UI bundle (`ui_ready_bundle/`, not in git)

```
ui_ready_bundle/
  model.pt, model_defs.py, model_inference.py   the 8 ResUNets and their loader
  stats.json, scores_v2.json, model_history.json   normalisation stats and published scores
  maharashtra_districts.geojson, maharashtra_talukas.geojson
  HANDOFF.md
  data/
    actual.npy, forecast.npy, cube9_ui.npy      observed, predicted and model-input arrays
    cell_skill.npy                                per-cell skill
    land_mask.npy, mask.npy, mask_v3.npy          land / valid-cell masks
    district_id.npy
    cells.geojson, cells_v3.geojson, edge_fill.geojson, talukas_assigned.geojson
    cell_district_overlap.csv, cell_taluka_overlap.csv
    meta.json
```

The bundle is several hundred MB, so it is kept out of the repository (`.gitignore`). Share it through a GitHub
Release asset, Git LFS, or Google Drive and put the link here once chosen: **TODO: add download link**.

`build_boundary_assets.py` regenerates the GeoJSON cells, masks and overlap tables from the district/taluka
boundaries.

## Regenerating the data

See [TRAINING.md](TRAINING.md): Earth Engine exports GeoTIFFs of the nine variables, which are stacked into cubes and
normalised with training-period climatology.

## Licence note

ERA5-Land is © ECMWF / Copernicus Climate Change Service; cite as Muñoz-Sabater et al. (2021) and follow the Copernicus licence.
