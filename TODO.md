# TODO: Adjust Wall and Tile Identification and Update Interface Parameters

## Tasks
- [x] Add parameter controls to templates/index.html (sliders/inputs for expansion_factor, LOCK_THRESHOLD, NUM_ROWS, NUM_COLS, Canny thresholds, contour area min)
- [x] Update app.py: Add global parameters dict and routes to get/set parameters
- [x] Modify detection functions in app.py to use dynamic parameters instead of hardcoded values
- [x] Improve wall detection: Add adaptive thresholding for varying lighting
- [x] Improve tile detection: Relax contour heuristics for small tiles
- [x] Add texture analysis placeholder for tile identification
- [ ] Test improvements with video processing
- [x] Update TODO.md to mark completed tasks
