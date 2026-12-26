# AGENTS.md

This file provides guidance to AI coding agents working in this repository (`d:\me\Python\AI_HAUI`).

## Overview

Face-recognition student project (HAUI), documented in Vietnamese (`README.md`, `docs/`). DeepFace detects faces and extracts embeddings; a hand-written KNN (`knn_func.py`) and 9 scikit-learn classifiers (`classifiers.py`) classify them.

**Project goal:** compare **10 classification algorithms** on **one fixed embedding (`ArcFace`)**, demo the best 2 in a Streamlit app (`app.py`), evaluate 5–6 metrics, FPS/latency, and failure cases, and support realtime webcam recognition (`realtime.py`, `realtime_page.py`).

### Current State

- **10-algorithm comparison (`benchmark.py`, `classifiers.py`, `plot_results.py`):** Implemented and run on the fixed 109-person subset (`>= 30` images per person, 5,459 images pinned in `results/algorithms/subset_people.txt` and `subset_images.txt`), reading from the face cache without re-detecting. Results and charts live in `results/algorithms/`; `--quick` runs 20 people into `output/benchmark_quick/`.
- **Reports & docs (`docs/SO_SANH_THUAT_TOAN.md`):** Filled with the 109-person benchmark numbers (generated manually from the CSVs, so numbers become stale if `benchmark.py` is re-run until updated). An earlier 9-embedding comparison (`benchmark_embeddings.py`, KNN-only on 62 LFW people) is kept as an appendix in `docs/SO_SANH_MO_HINH.md` and `results/`.
- **Demo models & app (`app.py`, `train_model.py`, `train_person.py`):**
  - Default demo algorithms (`config.DEMO_ALGORITHMS`): `["SVM-linear", "KNN"]` (chosen by the project owner because the top 6 classifiers overlap in 5-fold CV, replacing `SVM-RBF` from the strict ranking rule with the project's own `KNN`).
  - Saved demo models in `output/model_ArcFace_*` were retrained on a larger `--train-list` (134 people / 9,062 images) and can be updated incrementally from the capture page via `train_person.py`, so they differ from the 109-person benchmark models.
  - `app.py` includes the "Thuật toán phân loại (ArcFace)" source, `.npz` source, PostgreSQL source, and a two-tab comparison page (10 algorithms and 9 embeddings).
- **Realtime webcam page (`realtime.py`, `realtime_page.py`, `docs/realtime/BAO_CAO_REALTIME.md`):** Fourth page "🎥 Nhận diện realtime" using `streamlit-webrtc` (browser webcam), `REALTIME_DETECTOR = "yunet"` (while saved models were trained on RetinaFace crops), and a worker thread with IoU tracking + vote smoothing. Works only with the algorithm source (`SVM-linear`, `KNN`, ...); `.npz`/PostgreSQL sources are not wired to realtime. Measured only on synthetic video, still photos, and short unlabeled webcam sessions (scenarios S1–S10 and anti-spoofing are not done; `config.RT_THRESHOLD_OFFSET` remains `0.0`).
- **Remaining / unavailable:** Optional full run on all 1,774 people in `dataset/` and confirming `ArcFace` on the 109-person subset are not done. DeepFace's `DeepFace` and `Buffalo_L` models cannot run in this environment (TF 2.21 / Google Drive weights) and sit in `config.UNAVAILABLE_MODELS`.

## Environment & Commands

No automated test suite or linter. Python 3.12 venv in `.venv` (`.venv/Scripts/python.exe` on Windows; Python 3.13 also works). See `.claude/launch.json` for preconfigured Streamlit launch flags.

**Import order rule:** `config.py` reconfigures `stdout`/`stderr` to UTF-8 (needed on Windows when output is piped, because DeepFace logs emoji). Always import `config` before `deepface` in new modules.

### Setup & Data Preparation

```bash
pip install -r requirements.txt
python prepare_data.py                  # download LFW into dataset/<Name>/N.jpg
python prepare_pins.py                  # Kaggle Pins (external/pins/): 30 imgs/person -> dataset/, 10 imgs/person -> external/pins_demo_test/ (never ingested; upload in app to demo)
```

### Benchmarks & Charts

```bash
python benchmark.py [--quick] [--algos A B] [--skip-cv] [--skip-timing]   # 10 classifiers on ArcFace, fixed subset -> results/algorithms/ (no detection; ~13 min full)
python benchmark_embeddings.py [--models A B] [--skip-fps] [--fps-images N]   # 9 embeddings x KNN -> results/*.csv, failures/, best_models.json (detects all uncached images in dataset/)
python build_scale_lists.py --exclude "<folder>"   # nested image lists for 109 / >=30 / >=10-image people, <= 60 each -> results/scale/p<N>/images.txt (refuses to overwrite)
python benchmark.py --list results/scale/p261/images.txt --out results/scale/p261   # benchmark on a scale list (faces must already be cropped); 261 people ~1h40, ExtraTrees ~6 GB
python eval_scale_strangers.py          # stranger false-accept rate of the 10 algorithms at every scale level -> results/scale/strangers.csv (~20 min)
python eval_impostors_algos.py          # stranger false-accept rate for the 10 algorithms on benchmark train split -> results/algorithms/impostor_eval.csv (~5 min; needs output/impostor_faces)
python plot_results.py                  # 8 charts for the 10-algorithm comparison -> results/algorithms/*.png (2 demo algorithms blue, rest grey)
python plot_results.py --kind embeddings   # charts for the 9-embedding appendix from results/*.csv; --dir X plots another folder (e.g. output/benchmark_quick)
python plot_scale.py                    # results/scale/scale_comparison.png
```

### Training

```bash
python train_model.py                   # train config.DEMO_ALGORITHMS (SVM-linear + KNN) on ArcFace, benchmark subset, no detection -> output/model_ArcFace_{SVM-linear.joblib,KNN.npz}
python train_model.py --algo SVM-RBF MLP   # train any of config.CLASSIFIER_NAMES (not combinable with --model/--db)
python build_train_list.py --team "<folder>"  # bigger demo training set (benchmark people + team + >=30 imgs, up to 60 each) -> output/train_list/{train,test,strangers}.txt (refuses to overwrite)
python train_model.py --train-list output/train_list/train.txt   # train demo models on that list, cropping missing faces first (plain `train_model.py` reverts to 109 benchmark people)
python train_person.py "<folder>"       # incrementally add one person (or new photos) to the demo models; triggered in background by capture page "Train người này" button
python train_model.py --model ArcFace   # legacy: KNN per embedding on ALL of dataset/ (calls ensure_face_cache) -> output/model_knn_<model>.npz
```

### Running the App & Verification

```bash
streamlit run app.py
python check_upload_regression.py --compare   # MUST print OK after editing app.py, recognition.py, or detect_faces (--save only for intentional changes; golden: results/realtime/upload_golden.json)
python -m realtime --selftest                 # tracker scenarios, no model needed
python realtime_demo.py --images dataset --faces 3 --seconds 30 --algo SVM-linear   # offline realtime run on synthetic video (dataset/ is TRAIN data, so accuracy is optimistic); or --video FILE
python benchmark_realtime_detector.py --skip-accuracy   # detector speed + crop similarity -> results/realtime/ (accuracy part needs external/pins_demo_test/)
python calibrate_live_threshold.py            # Unknown threshold through realtime pipeline, 80/20 temporary model -> results/realtime/live_threshold*.csv
```

### Optional PostgreSQL + pgvector Store

```bash
docker compose up -d                    # local PostgreSQL + pgvector
python train_model.py --model ArcFace --db             # ingest and write vectors into PostgreSQL
python train_model.py --model ArcFace --db-recalibrate # recompute DB Unknown threshold from all stored vectors
python build_impostors.py --limit 1000  # one person only: unnamed faces from external/face-detection -> impostors tables in DB
python eval_impostors.py                # DB only: stranger false-accept rate at each model's threshold -> results/impostor_eval.csv
```

## Architecture

Core pipeline: `image -> RetinaFace detect + align -> embedding (ArcFace) -> L2-normalize -> classifier -> name / Unknown`.

- `config.py` — Single source of truth for `MODEL_NAMES` (9 runnable embeddings), `UNAVAILABLE_MODELS`, `DETECTOR_BACKEND`, `REALTIME_DETECTOR`, `RT_*` constants, `BENCH_EMBEDDING`, `BENCH_MIN_IMAGES`, `CLASSIFIER_NAMES`, `DEMO_ALGORITHMS`, `K`, `SEED`, `PIPELINE_FINGERPRINT`, `normalize_name`, and paths (`DATASET_DIR`, `OUTPUT_DIR`, `RESULTS_DIR`, `ALGO_RESULTS_DIR`, `model_path`).
- `face_pipeline.py` — Shared by app, training, and benchmarks: `imread_unicode` / `imwrite_unicode`, `detect_faces(img, backend=None)`, `embed_face`, `ensure_face_cache` (detects each dataset image once into `output/faces/` + `index.csv`; supports `only` filter), `load_cached_faces` / `load_bench_subset` (reads cache without detecting), and `embed_dataset` (per-model cache in `output/embeddings/<model>.npz`). Detection is slow (~1.3 s/image on CPU); delete caches if dataset images change in place.
- `knn_func.py` — Hand-written `KNN` (Euclidean distance, majority vote, ties broken by nearest neighbor), `kneighbors`, `l2_normalize`, `load_knn_from_npz` (returns `None` if missing; reads optional `threshold`).
- `classifiers.py` — Unified interface for all 10 classifiers: `build(name)`, `fit`, `predict`, `scores(model, X)` (higher = more confident), `save` / `load`, and `display_order()`. Wraps `knn_func.KNN` as `KNNClassifier`.
- `vector_db.py` — Optional PostgreSQL + pgvector store (`FACE_DB_URL` in `.env`, git-ignored, see `.env.example`; defaults to `docker-compose.yml` container). Keyed by machine-independent `image_key = <person>/<file>` (`persons`, `faces`, `emb_<model>`, `model_meta`). `check_pipeline` refuses mismatched `PIPELINE_FINGERPRINT`. `train_model.py --db` upserts only; `--db-prune` deletes faces missing from local `dataset/` (never run `--db-prune` against a shared DB from a partial dataset). `PgVectorKNN` exposes the `KNN` interface using pgvector `<->` (Euclidean) + `knn_func.majority_vote`. HNSW indexes are created only for models `<= 2000` dims (VGG-Face 4096 dims searches sequentially). `benchmark.py` and `benchmark_embeddings.py` do not use the DB.
- `build_impostors.py` / `eval_impostors.py` / `eval_impostors_algos.py` — Measure false-accept rate of strangers using unnamed faces from Kaggle `fareselmenshawii/face-detection-dataset` in `external/face-detection/` (git-ignored; ~2% corrupt files in zip are skipped). `build_impostors.py` caches filtered crops in `output/impostor_faces/` and writes `impostors` + `imp_<model>` tables (never voted for by KNN).
- `prepare_pins.py` — Splits `external/pins/` (`hereisburak/pins-face-recognition`, 105 celebrities, scraped from Pinterest so some labels are noisy) into 30 train images/person (`dataset/`) and 10 test images/person (`external/pins_demo_test/`, git-ignored).
- `benchmark.py` & `benchmark_embeddings.py` — Fixed stratified 80/20 split (`SEED = 42`). `benchmark.py` compares the 10 classifiers on `ArcFace` (`load_bench_subset`, no detection) -> `results/algorithms/`. `benchmark_embeddings.py` compares the 9 embeddings with KNN -> `results/`; `--models` merges into existing CSVs.
- `train_model.py` — Two modes:
  - Algorithm mode (default): `train_algorithm` fits a `classifiers.py` model on the benchmark subset (or `--train-list`) and calibrates a confidence threshold via 5-fold out-of-fold predictions (5th percentile of correct predictions, stored in `classifiers.save` meta).
  - Legacy `--model` mode: trains KNN on all of `dataset/` and calibrates a per-model Unknown distance threshold via leave-one-out (95th percentile), saved in `.npz`.
- `train_person.py` — Incremental training for `DEMO_ALGORITHMS` (`SVM-linear` + `KNN`) from the capture page. Crops/embeds only new photos, updates `output/train_list/train.txt`, refits Stage 1 immediately (keeping old threshold), then recalibrates out-of-fold in Stage 2 (~4 min at ~9k images). Tracks status in `output/train_person.json` (one job at a time) and backs up old models to `output/backup/before_add_*`. No `streamlit` import; other 8 algorithms are not updated.
- `ui.py` + `.streamlit/config.toml` — shadcn/ui-inspired styling (`ui.inject_css`, `page_header`, `card`, `badge`, `sidebar_brand`). Keep UI styling in `ui.py`, not inline in `app.py`.
- `app.py` — Multi-page Streamlit app (`st.navigation`): Capture (`📸 Chụp ảnh`, timestamp+uuid filenames to avoid team collisions), Recognize (`Thuật toán phân loại (ArcFace)` default when `output/model_ArcFace_*` exist, `File .npz`, and `PostgreSQL`), Compare (10 algorithms tab + 9 embeddings tab), and Realtime (`🎥 Nhận diện realtime`, thin wrapper lazily importing `realtime_page`). `load_algo` keeps at most 3 models in RAM (`RandomForest` ~0.8 GB, `ExtraTrees` ~1.6 GB). `DecisionTree`/`GaussianNB`/`LDA` warn that saturated probabilities make the Unknown threshold ineffective. Pre-existing quirk: `draw_vietnamese_text` passes BGR colors to PIL (RGB), drawing the `"Unknown"` label blue while its box is red.
- `recognition.py` — Pure recognition helpers shared by `app.py` and `realtime.py` (no `streamlit` import): `predict_name_from_face`, `predict_name_with_algo`, `draw_rounded_rectangle`, `FaceResult`, `make_algo_predictor(model, meta, threshold_offset)`, and `draw_results` (one PIL pass per frame; draws `"Unknown"` label red).
- `realtime.py` — `iou`, `Track`, `Tracker` (greedy IoU matching, EMA box smoothing, per-cycle embed scheduling), and `RealtimeRecognizer` (one worker thread for detect + tracker, plus one embed thread running the predictor so boxes track smoothly during the ~0.4–1 s ArcFace + classifier call; `submit` drops stale frames; `latest()` returns immutable `Snapshot`; `idle_timeout` stops orphan workers). No `streamlit` import; imports `deepface` lazily so `--selftest` is instant.
- `realtime_page.py` — `RealtimeProcessor` (`VideoProcessorBase`: `recv` only submits frames and draws latest snapshot) and UI (sliders, live metrics, session logs to `results/realtime/live_log_*.csv`). Never call `st.*` or `st.cache_*` from processor/worker threads; load models on the script thread before opening the stream. On import, patches `aiortc` / `MediaRelay` so video relays drop queued frames (prevents >10 s lag) and sets a video bitrate floor (prevents browser downscaling 1280x720 to 320x180); re-check both patches after upgrading `aiortc` or `streamlit-webrtc`.
- **Git-ignored vs tracked:** `dataset/`, `output/`, `external/`, and `results/realtime/live_log_*.csv` are git-ignored. Charts and failure reports in `results/` are intentionally tracked in git (`.gitignore` exceptions).

## Critical Gotchas

- **BGR vs RGB in DeepFace:** DeepFace treats numpy inputs as **BGR** (OpenCV convention). Never convert to RGB before `DeepFace.represent` / `extract_faces`. `extract_faces` returns crops in RGB, which `detect_faces` converts back to BGR.
- **L2-normalized space:** Embeddings are L2-normalized everywhere; distances and thresholds are only meaningful in that space and never transfer across models or classifiers.
- **Cropping consistency:** `benchmark.py`, `benchmark_embeddings.py`, and `train_model.py` embed cached crops with `detector_backend="skip"`; `app.py` crops come from `detect_faces`. Keep this consistent when modifying the pipeline.
- **Unicode paths on Windows:** Always read/write images via `imread_unicode` / `imwrite_unicode` in `face_pipeline.py`, not `cv2.imread` / `cv2.imwrite` (which fail on non-ASCII person folder names on Windows).
- **Threshold calibration incompatibility:** `benchmark_embeddings.py` uses the 95th percentile of NN distance over correctly classified test samples; legacy `train_model.py --model` uses leave-one-out over the full dataset; algorithm mode uses 5-fold out-of-fold confidence percentiles. Do not compare their numerical values directly.
- **`ensure_face_cache` fallback:** When no face is detected (`detected = 0`), `ensure_face_cache` falls back to saving the whole image so the sample remains in the evaluation set.
- **Realtime detector vs training detector:** Realtime crops use `REALTIME_DETECTOR` (`yunet`), whereas saved models were trained on `DETECTOR_BACKEND` (`retinaface`). Never change `DETECTOR_BACKEND` or `PIPELINE_FINGERPRINT` for realtime—they describe how the saved embeddings/models were trained.
- **`SVM-linear` tight threshold:** `SVM-linear` confidence sits near `108.33` with only ~`0.001` margin between known and unknown faces; any `RT_THRESHOLD_OFFSET` / slider adjustment must be tiny (`RT_THRESHOLD_SLIDER` uses `0.002` range, `0.0001` step).
- **Streamlit reload & `isinstance`:** `classifiers.scores` detects KNN by duck-typing (`hasattr(model, "scores")`), not `isinstance`. When Streamlit hot-reloads modules, objects cached in `st.cache_resource` belong to the old class object. Keep duck-typing for any new type checks on cached models.
- **Error handling in realtime:** `predict_name_with_algo` catches exceptions and returns `("Unknown", None)`. `RealtimeRecognizer` treats `None` confidence as an error and does not vote, displaying a warning rather than labeling everyone as `"Unknown"`.
- **Mandatory regression check:** After editing `app.py`, `recognition.py`, or `detect_faces`, run `python check_upload_regression.py --compare`. It tests both upload branches (algorithm source and `.npz` source) outside Streamlit, catching runtime upload errors that `AppTest` misses.
- **Missing external datasets:** `external/pins_demo_test/` is not in git and may be absent; realtime evaluation tools then fall back to `dataset/` (optimistic train accuracy) or an 80/20 temporary split (`calibrate_live_threshold.py`).
- **Stale/unrelated files:** `haar/` and `README_DEEPFACE.md` are obsolete leftovers (Haar Cascade / `app_deepface.py` / Facenet) that do not match the codebase. `tutor.md` is an unrelated AI-tutor persona prompt.
