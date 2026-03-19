"""
Optimized Multi-Strategy Preprocessing Pipeline
================================================
HOW TO USE:
  1. Open your DATA_PREPROCESSING notebook in Colab
  2. Run cells 1 through 8 (imports → strategy factory)
     This defines: setup_dataset, PreprocessingConfig, all Strategy classes,
     get_preprocessing_strategy, set_all_seeds, polygon_to_mask, etc.
  3. Run setup_dataset() in a cell
  4. Paste THIS ENTIRE SCRIPT into a NEW cell and run it

  It replaces the old main() with an optimized pipeline that:
    - Loads each image ONCE, applies all 6 strategies × 3 seeds
    - Uses multiprocessing with 4 workers (Colab Pro)
    - Writes to local SSD, then backs up to Drive
    - Supports resume (skips already-processed images)
"""

import os
import json
import cv2
import numpy as np
import multiprocessing as mp
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm
from pycocotools.coco import COCO
import logging
import subprocess
import random as random_mod

logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================
STRATEGIES = [
    'baseline', 'random_crop', 'center_crop',
    'bbox_guided', 'mask_guided', 'mask_guided_aware'
]
SEEDS = [42, 123, 456]
N_WORKERS = 4  # Colab Pro CPUs
JPEG_QUALITY = 90

DATA_ROOT = Path('PATH_TO_PLANTSEG')
OUTPUT_BASE = Path('PATH_TO_PLANTSEG_OUTPUT')
DRIVE_BACKUP = Path('PATH_TO_DRIVE_BACKUP')

# ============================================================
# VERIFY PREREQUISITES
# ============================================================
_required = [
    'PreprocessingConfig', 'BaselineStrategy', 'RandomCropStrategy',
    'CenterCropStrategy', 'BBoxGuidedStrategy', 'MaskGuidedStrategy',
    'get_preprocessing_strategy', 'polygon_to_mask'
]
_missing = [n for n in _required if n not in dir()]
if _missing:
    raise RuntimeError(
        f"❌ Missing: {_missing}\n"
        "   Run preprocessing notebook cells 1-8 first!"
    )
print("✅ All prerequisite classes loaded")

# ============================================================
# LOAD DATA (once, in main process)
# ============================================================
ann_file = DATA_ROOT / 'annotations' / 'instances.json'
split_file = DATA_ROOT / 'annotations' / 'split_ids.json'

if not ann_file.exists():
    raise FileNotFoundError(f"Run setup_dataset() first! Missing: {ann_file}")

print(f"Loading COCO annotations from {ann_file}...")
_g_coco = COCO(str(ann_file))
print(f"  ✅ {len(_g_coco.imgs)} images, {len(_g_coco.anns)} annotations")

# Load fixed splits
with open(split_file) as f:
    _split_ids = json.load(f)

_g_img_to_split = {}
for split_name, ids in _split_ids.items():
    for img_id in ids:
        _g_img_to_split[img_id] = split_name

print(f"  ✅ Splits: {len(_split_ids['train'])} train, "
      f"{len(_split_ids['val'])} val, {len(_split_ids['test'])} test")

# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================
print("Creating output directories...")
for strategy in STRATEGIES:
    for seed in SEEDS:
        for split in ['train', 'val', 'test']:
            (OUTPUT_BASE / f'preprocessed_{strategy}_seed{seed}' / 'images' / split).mkdir(parents=True, exist_ok=True)
            (OUTPUT_BASE / f'preprocessed_{strategy}_seed{seed}' / 'labels' / split).mkdir(parents=True, exist_ok=True)
print(f"  ✅ Created {len(STRATEGIES) * len(SEEDS)} dataset directories")

# ============================================================
# WORKER FUNCTION (runs in forked child process)
# ============================================================
def process_one_image(img_id):
    """Load one image, apply all 6 strategies × 3 seeds, save outputs."""
    try:
        # Access globals inherited via fork
        coco = _g_coco
        img_to_split = _g_img_to_split

        # --- Load image ---
        img_info = coco.imgs[img_id]
        img_path = DATA_ROOT / 'images' / img_info['file_name']
        if not img_path.exists():
            return {'img_id': img_id, 'status': 'not_found'}

        image = cv2.imread(str(img_path))
        if image is None:
            return {'img_id': img_id, 'status': 'load_failed'}

        # --- Load annotations once ---
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        if len(anns) == 0:
            return {'img_id': img_id, 'status': 'no_annotations'}

        # --- Get split ---
        split_name = img_to_split.get(img_id)
        if split_name is None:
            return {'img_id': img_id, 'status': 'no_split'}

        # --- Extract masks/bboxes ONCE (strategy-independent) ---
        tmp_config = PreprocessingConfig(strategy='baseline', seed=42)
        extractor = BaselineStrategy(tmp_config)
        masks_orig, bboxes_orig, labels_orig = extractor.extract_masks_and_bboxes(
            anns, image.shape
        )

        if len(masks_orig) == 0:
            return {'img_id': img_id, 'status': 'no_valid_masks'}

        # --- Apply all strategies × seeds ---
        counts = {'ok': 0, 'skipped': 0, 'error': 0}

        for strategy_name in STRATEGIES:
            for seed in SEEDS:
                out_dir = OUTPUT_BASE / f'preprocessed_{strategy_name}_seed{seed}'
                out_img = out_dir / 'images' / split_name / f'{img_id:012d}.jpg'
                out_lbl = out_dir / 'labels' / split_name / f'{img_id:012d}.txt'

                # Resume support: skip if already done
                if out_img.exists():
                    counts['skipped'] += 1
                    continue

                # Deterministic seed per (image, seed) — independent of order
                np.random.seed(seed * 100000 + img_id)
                random_mod.seed(seed * 100000 + img_id)

                # Deep copy source data (strategies mutate in-place)
                img_copy = image.copy()
                masks_copy = [m.copy() for m in masks_orig]
                bboxes_copy = [b[:] for b in bboxes_orig]
                labels_copy = labels_orig[:]

                try:
                    config = PreprocessingConfig(strategy=strategy_name, seed=seed)
                    config.output_root = out_dir
                    config.is_train = (split_name == 'train')
                    strategy = get_preprocessing_strategy(config)

                    proc_img, proc_masks, proc_bboxes, proc_labels = \
                        strategy.preprocess(img_copy, masks_copy, bboxes_copy, labels_copy)

                    if len(proc_masks) == 0:
                        counts['skipped'] += 1
                        continue

                    # Save image
                    cv2.imwrite(str(out_img), proc_img,
                                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

                    # Save YOLO-seg annotation
                    h, w = proc_img.shape[:2]
                    yolo_ann = strategy.create_yolo_annotation(
                        proc_masks, proc_bboxes, proc_labels, w, h
                    )

                    if yolo_ann:
                        out_lbl.write_text(yolo_ann)
                        counts['ok'] += 1
                    else:
                        out_img.unlink(missing_ok=True)
                        counts['skipped'] += 1

                except Exception as e:
                    counts['error'] += 1
                    logger.debug(f"Error {strategy_name}_seed{seed} img {img_id}: {e}")

        return {'img_id': img_id, 'status': 'processed', **counts}

    except Exception as e:
        return {'img_id': img_id, 'status': 'error', 'error': str(e)}


# ============================================================
# RUN PIPELINE
# ============================================================
all_image_ids = list(_g_coco.imgs.keys())
total_outputs = len(all_image_ids) * len(STRATEGIES) * len(SEEDS)

print(f"\n{'='*70}")
print(f"🚀 OPTIMIZED PREPROCESSING PIPELINE")
print(f"   {len(all_image_ids)} images × {len(STRATEGIES)} strategies × {len(SEEDS)} seeds")
print(f"   = {total_outputs} total outputs")
print(f"   Workers: {N_WORKERS} (multiprocessing with fork)")
print(f"   Output: {OUTPUT_BASE}")
print(f"{'='*70}\n")

from time import time
t0 = time()

# Use multiprocessing.Pool with fork (Linux/Colab)
# Child processes inherit _g_coco, _g_img_to_split via copy-on-write
with mp.Pool(N_WORKERS) as pool:
    results = list(tqdm(
        pool.imap_unordered(process_one_image, all_image_ids, chunksize=50),
        total=len(all_image_ids),
        desc="Processing images"
    ))

elapsed = time() - t0
print(f"\n⏱️  Preprocessing complete in {elapsed/60:.1f} minutes")
print(f"   ({elapsed/len(all_image_ids)*1000:.1f} ms per image, "
      f"{elapsed/total_outputs*1000:.1f} ms per output)")

# Count results
status_counts = defaultdict(int)
total_ok = 0
total_errors = 0
for r in results:
    status_counts[r['status']] += 1
    total_ok += r.get('ok', 0)
    total_errors += r.get('error', 0)

print(f"\n📊 Image-level results:")
for status, count in sorted(status_counts.items()):
    print(f"   {status}: {count}")
print(f"\n   Total outputs written: {total_ok}")
if total_errors > 0:
    print(f"   ⚠️  Total errors: {total_errors}")

# ============================================================
# CREATE data.yaml + METADATA FOR EACH DATASET
# ============================================================
print(f"\n{'='*70}")
print("📝 Creating data.yaml and metadata for all datasets...")
print(f"{'='*70}")

category_names = [cat['name'] for cat in _g_coco.dataset['categories']]

for strategy_name in STRATEGIES:
    for seed in SEEDS:
        out_dir = OUTPUT_BASE / f'preprocessed_{strategy_name}_seed{seed}'

        # data.yaml (YOLO format)
        yaml_content = f"""# Dataset configuration for {strategy_name}
path: PATH_TO_PLANTSEG_OUTPUT/preprocessed_{strategy_name}_seed{seed}
train: images/train
val: images/val
test: images/test

# Classes
nc: {len(category_names)}
names: {category_names}

# Preprocessing strategy
strategy: {strategy_name}
seed: {seed}
"""
        (out_dir / 'data.yaml').write_text(yaml_content)

        # Count files
        split_stats = {}
        for split in ['train', 'val', 'test']:
            n_img = len(list((out_dir / 'images' / split).glob('*.jpg')))
            n_lbl = len(list((out_dir / 'labels' / split).glob('*.txt')))
            split_stats[split] = {'images': n_img, 'labels': n_lbl}

        # Metadata
        metadata = {
            'strategy': strategy_name,
            'seed': seed,
            'timestamp': datetime.now().isoformat(),
            'pipeline': 'optimized_multi_strategy',
            'config': {
                'target_size': [640, 640],
                'crop_padding': 0.2,
                'min_mask_quality': 0.3,
                'max_crop_ratio': 0.85,
                'jpeg_quality': JPEG_QUALITY,
            },
            'statistics': {
                'split_counts': split_stats,
                'total_images': sum(s['images'] for s in split_stats.values()),
                'total_labels': sum(s['labels'] for s in split_stats.values()),
            }
        }
        with open(out_dir / 'preprocessing_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

print("  ✅ Done!")

# ============================================================
# SUMMARY TABLE
# ============================================================
print(f"\n{'='*70}")
print("📊 DATASET SUMMARY")
print(f"{'='*70}")
print(f"  {'Strategy':<25} {'Seed':<7} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>7}")
print(f"  {'-'*60}")

for strategy_name in STRATEGIES:
    for seed in SEEDS:
        out_dir = OUTPUT_BASE / f'preprocessed_{strategy_name}_seed{seed}'
        counts = {}
        for split in ['train', 'val', 'test']:
            counts[split] = len(list((out_dir / 'images' / split).glob('*.jpg')))
        total = sum(counts.values())
        print(f"  {strategy_name:<25} {seed:<7} {counts['train']:>7} "
              f"{counts['val']:>7} {counts['test']:>7} {total:>7}")

# ============================================================
# BACKUP TO DRIVE
# ============================================================
print(f"\n{'='*70}")
print("💾 BACKING UP TO GOOGLE DRIVE")
print(f"   Destination: {DRIVE_BACKUP}")
print(f"{'='*70}\n")

DRIVE_BACKUP.mkdir(parents=True, exist_ok=True)

for strategy_name in STRATEGIES:
    for seed in SEEDS:
        ds_name = f'preprocessed_{strategy_name}_seed{seed}'
        src = OUTPUT_BASE / ds_name
        dst = DRIVE_BACKUP / ds_name

        print(f"  📦 Copying {ds_name}...", end=" ", flush=True)

        # Use shutil.copytree for reliability
        import shutil
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(str(src), str(dst))

        # Verify
        n_src = sum(1 for _ in src.rglob('*') if _.is_file())
        n_dst = sum(1 for _ in dst.rglob('*') if _.is_file())
        if n_src == n_dst:
            print(f"✅ ({n_dst} files)")
        else:
            print(f"⚠️  src={n_src} vs dst={n_dst} files!")

print(f"\n{'='*70}")
print("✅ ALL DONE! Preprocessed datasets are:")
print(f"   Local:  {OUTPUT_BASE}/preprocessed_<strategy>_seed<seed>/")
print(f"   Drive:  {DRIVE_BACKUP}/preprocessed_<strategy>_seed<seed>/")
print(f"{'='*70}")
