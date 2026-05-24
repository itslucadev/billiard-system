# Label Studio Dataset Workflow

Status: draft

## Goal

Use the existing video assets to build a stronger billiard-ball detector. The dataset should be broad enough to cover normal play, but biased toward frames where the current detector or tracker fails.

## Source Material

The current asset folder contains exercise clips, long-form clips, and additional test clips. These are enough to start a useful detector dataset, but adjacent video frames are highly redundant. Sampling should therefore combine:

- uniform frames across many videos
- hard cases from benchmark JSON files
- manual additions after visual review

## Export Candidates

Generate Label Studio tasks with current YOLO detections as prelabels:

```bash
uv run python tools/export_label_studio_candidates.py \
  --video-glob 'assets/**/*.mp4' \
  --video-glob 'assets/**/*.MP4' \
  --video-glob 'assets/**/*.mov' \
  --benchmark-json benchmark_results/icloud-success-2-yolo-coreml-moving-640-879-conf025-predictions.json \
  --empty-frame-path assets/table.png \
  --gray-empty-frame-path assets/table_gray.png \
  --yolo-model-path yolo_detection/detection-v1/weights/best.mlpackage \
  --frames-per-video 40 \
  --max-benchmark-frames-per-video 80 \
  --image-format jpg \
  --jpeg-quality 92 \
  --output datasets/billiards-hardcases-v1
```

The exporter writes:

- `images/`: warped table frames for labeling
- `tasks.json`: Label Studio import tasks
- `metadata.jsonl`: frame source, frame index, selection reason, and prelabel counts
- `rejected.jsonl`: source frames rejected by quality gates
- `summary.json`: accepted/rejected counts and quality-gate reason counts
- `label_config.xml`: object detection labeling config

By default the exporter uses `--reference-selection auto`. It probes the first frame of each source video and uses `--gray-empty-frame-path` when the center cloth region has low saturation. Use `--reference-selection fixed` only when exporting from one known table reference.

Quality gates reject frames that are likely to create bad labels:

- source video dimensions that do not match the empty-table reference after undistortion
- warped-table frames below the minimum size
- warped-table aspect ratios outside the expected billiard-table range
- warped frames with too much black padding

Use `--allow-source-shape-mismatch` only for deliberate experiments. Mixed camera geometry should usually be exported into a separate dataset with its own reference frame/calibration.

## Labeling Rules

Label every visible ball in every selected frame. Partial labels are harmful: if a visible ball is not labeled, the detector can learn that the ball is background.

Correction workflow:

1. Import `label_config.xml` into a Label Studio project.
2. Import `tasks.json`.
3. Review the prelabels.
4. Add missing balls.
5. Move inaccurate boxes.
6. Delete false positives.
7. Export annotations in YOLO format.

Use one class first:

- `ball`

Separate ball identity, color, and cue detection can come later. The first detector goal is robust ball recall.

## Import Into Label Studio

Use a new object-detection project.

1. Create the project.
2. Paste the contents of `label_config.xml` into the labeling interface config.
3. Import `tasks.json`.
4. Review each image and correct the prelabels.

If Label Studio cannot display `file://` images directly, run Label Studio with local-file serving enabled and regenerate tasks with:

```bash
uv run python tools/export_label_studio_candidates.py \
  --video-glob 'assets/**/*.mp4' \
  --video-glob 'assets/**/*.MP4' \
  --video-glob 'assets/**/*.mov' \
  --benchmark-json benchmark_results/icloud-success-2-yolo-coreml-moving-640-879-conf025-predictions.json \
  --empty-frame-path assets/table.png \
  --gray-empty-frame-path assets/table_gray.png \
  --yolo-model-path yolo_detection/detection-v1/weights/best.mlpackage \
  --frames-per-video 40 \
  --max-benchmark-frames-per-video 80 \
  --local-files-prefix '/data/local-files/?d=' \
  --image-format jpg \
  --jpeg-quality 92 \
  --output datasets/billiards-hardcases-v1
```

## Split Policy

Do not split random frames into train/validation/test. Split by video or session so the validation set contains genuinely different examples.

Recommended first split:

- train: most exercise and long-form clips
- validation: one or two held-out exercises
- test: the manually reviewed regression clip around `assets/!exercises/0002/success_2.mp4` frames `640-879`

## Acceptance Metrics

A new detector is better only if it improves the same benchmark windows:

- lower raw detector miss count
- fewer prediction-only tracker frames
- fewer ID gaps
- no large increase in duplicate detections
- acceptable processing FPS

The tracker prediction bridge should remain in place, but a better detector should reduce how often the bridge is needed.

## Convert Reviewed Labels

After manual review, export Label Studio annotations as JSON and convert them into an Ultralytics dataset:

```bash
uv run python tools/label_studio_to_yolo.py \
  --label-studio-json datasets/billiards-hardcases-v1/label-studio-export.json \
  --force-test-video 'assets/!exercises/0002/success_2.mp4' \
  --output datasets/billiards-yolo-v1
```

The converter writes:

- `images/train`, `images/val`, `images/test`
- `labels/train`, `labels/val`, `labels/test`
- `data.yaml`
- `conversion_stats.json`

For smoke tests only, the converter can use prelabels:

```bash
uv run python tools/label_studio_to_yolo.py \
  --label-studio-json datasets/billiards-hardcases-v1/tasks.json \
  --force-test-video 'assets/!exercises/0002/success_2.mp4' \
  --output benchmark_results/yolo-conversion-smoke \
  --use-predictions
```

Do not train a production detector from uncorrected prelabels.

## Train Detector

After conversion, train a first model:

```bash
uv run python tools/train_yolo_detector.py \
  --data datasets/billiards-yolo-v1/data.yaml \
  --model yolo11n.pt \
  --project yolo_detection \
  --name detection-hardcases-v1 \
  --epochs 100 \
  --imgsz 960 \
  --batch 8 \
  --device mps
```

Then benchmark the trained model on the manually reviewed regression clip before promoting it:

```bash
uv run python main.py --benchmark \
  --detector yolo \
  --min-confidence 0.25 \
  --yolo-model-path yolo_detection/detection-hardcases-v1/weights/best.pt \
  --video-path 'assets/!exercises/0002/success_2.mp4' \
  --empty-frame-path assets/table_gray.png \
  --start-frame 640 \
  --benchmark-max-frames 240 \
  --benchmark-output benchmark_results/hardcases-v1-moving-640-879.json \
  --benchmark-video-output benchmark_results/hardcases-v1-moving-640-879.mp4
```

## First Candidate Export

Generated dataset:

- Path: `datasets/billiards-hardcases-v1`
- Tasks: `339`
- Videos represented: `33`
- Image files: `339`
- Missing image references: `0`
- Size: about `171 MB`

Selection reasons:

- `uniform_sample`: `260`
- `low_detector_count`: `69`
- `prediction_bridge`: `29`
- `duplicate_raw_detection`: `13`

This is a first review set, not a final training set. The next step is to import it into Label Studio, correct all prelabels, and export YOLO annotations.

## Reviewed Dataset V1

Manual Label Studio review produced the first supervised dataset:

- Reviewed Label Studio export: `benchmark_results/label-studio-reviewed-export.json`
- YOLO dataset: `datasets/billiards-yolo-reviewed-v1`
- Accepted/submitted annotations: `261`
- Skipped/problem tasks: `78`
- Train split: `163` images, `580` boxes
- Validation split: `17` images, `54` boxes
- Test split: `81` images, `189` boxes

Skipped tasks are mostly clustered in `assets/!exercises/0002/success_2.mp4`, with some additional wrong crops from other clips. The exporter now auto-selects blue/gray table references per video; those skipped tasks should be regenerated before being used for detector training.

Training result:

```bash
.venv/bin/python tools/train_yolo_detector.py \
  --data datasets/billiards-yolo-reviewed-v1/data.yaml \
  --model yolo11n.pt \
  --project runs/detect \
  --name billiards-reviewed-v1-cpu \
  --epochs 20 \
  --imgsz 640 \
  --batch 4 \
  --device cpu \
  --patience 8 \
  --exist-ok
```

The MPS training path failed during loss assignment with a PyTorch/Ultralytics shape mismatch, even though label validation found `823` boxes and `0` bad labels. CPU training completed successfully.

Best validation metrics for `runs/detect/billiards-reviewed-v1-cpu/weights/best.pt`:

- Precision: `0.981`
- Recall: `0.980`
- mAP50: `0.989`
- mAP50-95: `0.878`
- CPU inference reported by Ultralytics validation: `16.5 ms/image`

Held-out test split metrics:

- Precision: `0.994`
- Recall: `1.000`
- mAP50: `0.990`
- mAP50-95: `0.852`
- CPU inference reported by Ultralytics validation: `14.3 ms/image`

Static image metrics are not enough for promotion. The detector must still pass moving-video verification and tracker identity review.
