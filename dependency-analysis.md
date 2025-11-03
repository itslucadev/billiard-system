# Dependency Analysis

## ✅ USED Dependencies (Required)

### Core Dependencies

- **coloredlogs** - Used in `main.py` for logging
- **opencv-python** - Used extensively throughout (cv2)
- **supervision** - Used extensively for video processing and detections
- **numpy** - Used everywhere (likely transitive dependency, but essential)

### Machine Learning & Tracking

- **torch** - Used in `strategies/ball_detection/yolo_strategy.py`
- **ultralytics** - Used in `strategies/ball_detection/yolo_strategy.py` and `utils/convert-to-coreml.py`
- **filterpy** - Used in `strategies/tracking/sort_strategy.py` (KalmanFilter)
- **lap** - Used in `strategies/tracking/utils.py` (linear assignment)

### Image Processing

- **scikit-image** - Used in `strategies/ball_detection/opencv_strategy.py` (threshold_otsu)
- **scikit-learn** - Used in `utils.py` (KMeans clustering)

### GUI

- **pyqt6** - Used in `utils/gui.py`

### Missing from pyproject.toml (but used):

- **scipy** - Used in `modules/episode_manager.py` (cKDTree) and `strategies/annotation/trajectory.py` (splev, splprep) and `strategies/tracking/utils.py` (linear_sum_assignment fallback)
- **PIL/Pillow** - Used in `strategies/annotation/trajectory.py` (Image)
- **tqdm** - Used in `strategies/processing/save_strategy.py`
- **matplotlib** - Used in `strategies/tracking/sort_strategy.py` and `utils/hsv_histogram.py`

---

## ❌ UNUSED Dependencies (Can be removed)

1. **coremltools** - Only used in `utils/convert-to-coreml.py` (utility script, not core functionality)
2. **imutils** - Not found anywhere in codebase
3. **latex** - Not found anywhere in codebase
4. **roboflow** - Not found anywhere in codebase
5. **segment-anything** - Not found anywhere in codebase
6. **shapely** - Not found anywhere in codebase
7. **snakeviz** - Not found anywhere in codebase (profiling tool, likely dev-only)
8. **statsmodels** - Not found anywhere in codebase
9. **torchvision** - Not found anywhere in codebase (torch is used, but torchvision isn't imported)

---

## 📝 Recommendations

1. **Remove unused dependencies** to reduce install size and potential conflicts
2. **Add missing dependencies** that are actually used:
   - scipy
   - Pillow (PIL)
   - tqdm
   - matplotlib
3. **Consider making some dependencies optional**:
   - `coremltools` - only needed for model conversion utility
   - `pyqt6` - only needed if using GUI (`utils/gui.py`)
   - `snakeviz` - profiling tool, should be dev dependency if kept
