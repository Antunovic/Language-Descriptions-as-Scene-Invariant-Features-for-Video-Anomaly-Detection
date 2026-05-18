"""
Gaussian Smoothing Impact Analysis - All Experiments (Two-Stage Scoring)

Runs all method x modality x dataset combinations with two-stage scoring:
  - Coarse: 32-frame embeddings (visual_32 / textual_prompt2)
  - Fine:   8-frame  embeddings (visual_8  / textual_prompt_2_8_frames)
  - Threshold sweep to find optimal two-stage threshold
  - Gaussian smoothing sweep on best-threshold frame scores

Method implementations live in:
    validation/methods/distance/*.py        (6 distance-based methods)
    validation/methods/reconstruction/*.py  (4 reconstruction-based methods)

Each method exposes a unified `score(train_emb, test_emb_coarse, test_emb_fine)`
function returning `(coarse_scores, fine_scores)`.

Output: validation/smoothing_impact_results.csv

Usage (from project root):
    python validation/run_smoothing_analysis.py
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

VALIDATION_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(VALIDATION_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, VALIDATION_DIR)
os.chdir(ROOT_DIR)

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

from validator import validate_anomaly_scores
from methods.distance import METHODS as DISTANCE_METHODS
from methods.reconstruction import METHODS as RECONSTRUCTION_METHODS

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
SIGMAS = [1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0]
THRESHOLD_PCTS = [0.20, 0.25, 0.30, 0.35, 0.40]

print(f"Device: {DEVICE}")
print(f"Sigmas: {SIGMAS}")
print(f"Threshold pcts: {THRESHOLD_PCTS}")

# ============================================================================
# EMBEDDING PATHS  (32-frame coarse + 8-frame fine for both modalities)
# ============================================================================

COARSE_EMB_PATHS = {
    ("visual", "ucsdped2", "train"): "embeddings/ucsdped2/visual_32/ucsd_ped2_visual_train_embeddings.parquet",
    ("visual", "ucsdped2", "test"):  "embeddings/ucsdped2/visual_32/ucsd_ped2_visual_test_embeddings.parquet",
    ("visual", "cuhkavenue", "train"): "embeddings/cuhkavenue/visual_32/cuhk_avenue_visual_train_embeddings.parquet",
    ("visual", "cuhkavenue", "test"):  "embeddings/cuhkavenue/visual_32/cuhk_avenue_visual_test_embeddings.parquet",
    ("visual", "shanghaitech", "train"): "embeddings/shangaitech/visual_32/shanghaitech_visual_train_embeddings.parquet",
    ("visual", "shanghaitech", "test"):  "embeddings/shangaitech/visual_32/shanghaitech_visual_test_embeddings.parquet",
    ("textual", "ucsdped2", "train"): "embeddings/ucsdped2/textual_prompt2/ucsd_ped2_textual_train_embeddings.parquet",
    ("textual", "ucsdped2", "test"):  "embeddings/ucsdped2/textual_prompt2/ucsd_ped2_textual_test_embeddings.parquet",
    ("textual", "cuhkavenue", "train"): "embeddings/cuhkavenue/textual_prompt2/cuhk_avenue_textual_train_embeddings.parquet",
    ("textual", "cuhkavenue", "test"):  "embeddings/cuhkavenue/textual_prompt2/cuhk_avenue_textual_test_embeddings.parquet",
    ("textual", "shanghaitech", "train"): "embeddings/shangaitech/textual_prompt2/shanghaitech_textual_train_embeddings.parquet",
    ("textual", "shanghaitech", "test"):  "embeddings/shangaitech/textual_prompt2/shanghaitech_textual_test_embeddings.parquet",
}

FINE_EMB_PATHS = {
    ("textual", "ucsdped2"): "embeddings/ucsdped2/textual_prompt_2_8_frames/ucsd_ped2_textual_test_embeddings.parquet",
    ("textual", "cuhkavenue"): "embeddings/cuhkavenue/textual_prompt_2_8_frames/cuhk_avenue_textual_test_embeddings.parquet",
    ("textual", "shanghaitech"): "embeddings/shangaitech/textual_prompt_2_8_frames/shanghaitech_textual_test_embeddings.parquet",
    ("visual", "ucsdped2"): "embeddings/ucsdped2/visual_8/ucsd_ped2_visual_test_embeddings.parquet",
    ("visual", "cuhkavenue"): "embeddings/cuhkavenue/visual_8/cuhk_avenue_visual_test_embeddings.parquet",
    ("visual", "shanghaitech"): "embeddings/shangaitech/visual_8/shanghaitech_visual_test_embeddings.parquet",
}

COARSE_CLIP_LEN = 32
FINE_CLIP_LEN = 8

# ============================================================================
# EMBEDDING LOADING
# ============================================================================

def load_embeddings(path):
    df = pd.read_parquet(path)
    emb = np.array(df["embedding"].tolist())
    return df, emb

# ============================================================================
# TWO-STAGE FRAME ASSEMBLY
# ============================================================================

def build_frame_scores_two_stage(coarse_scores, fine_scores, threshold,
                                  coarse_clips_per_fine=4, fine_clip_len=8):
    """
    For each coarse clip:
      - If flagged (score > threshold) or a neighbor of a flagged clip,
        expand using the corresponding fine clip scores.
      - Otherwise repeat the coarse score across the clip.
    Trailing fine clips beyond coarse coverage are appended verbatim.
    """
    n_coarse = len(coarse_scores)
    n_fine = len(fine_scores)
    coarse_len = fine_clip_len * coarse_clips_per_fine

    flagged = {i for i in range(n_coarse) if coarse_scores[i] > threshold}
    neighbors = set()
    for i in flagged:
        if i > 0:
            neighbors.add(i - 1)
        if i < n_coarse - 1:
            neighbors.add(i + 1)
    flagged |= neighbors

    frame_scores = []
    for i in range(n_coarse):
        if i in flagged:
            fine_start = i * coarse_clips_per_fine
            fine_end = min(fine_start + coarse_clips_per_fine, n_fine)
            if fine_start < n_fine:
                for j in range(fine_start, fine_end):
                    frame_scores.extend([fine_scores[j]] * fine_clip_len)
                missing = coarse_clips_per_fine - (fine_end - fine_start)
                if missing > 0:
                    frame_scores.extend([coarse_scores[i]] * (missing * fine_clip_len))
            else:
                frame_scores.extend([coarse_scores[i]] * coarse_len)
        else:
            frame_scores.extend([coarse_scores[i]] * coarse_len)

    tail_start = n_coarse * coarse_clips_per_fine
    if tail_start < n_fine:
        for j in range(tail_start, n_fine):
            frame_scores.extend([fine_scores[j]] * fine_clip_len)

    return np.array(frame_scores)


def two_stage_validate(coarse_scores, fine_scores, coarse_df, fine_df, dataset,
                       coarse_clip_len=COARSE_CLIP_LEN, fine_clip_len=FINE_CLIP_LEN):
    """Sweep thresholds, keep the one with the highest AUC."""
    coarse_clips_per_fine = coarse_clip_len // fine_clip_len
    videos_coarse = coarse_df["video_name"].values
    videos_fine = fine_df["video_name"].values
    unique_videos = pd.unique(videos_coarse)

    max_coarse = np.max(coarse_scores)
    best_auc, best_result, best_threshold_pct = -1, None, None

    for pct in THRESHOLD_PCTS:
        threshold = pct * max_coarse
        all_frame_scores, all_video_names = [], []

        for vn in unique_videos:
            v_coarse = coarse_scores[videos_coarse == vn]
            v_fine = fine_scores[videos_fine == vn]
            v_frames = build_frame_scores_two_stage(
                v_coarse, v_fine, threshold,
                coarse_clips_per_fine=coarse_clips_per_fine,
                fine_clip_len=fine_clip_len,
            )
            all_frame_scores.append(v_frames)
            all_video_names.extend([vn] * len(v_frames))

        clip_df = pd.DataFrame({
            "anomaly_score": np.concatenate(all_frame_scores),
            "video_name": all_video_names,
        })
        result = validate_anomaly_scores(clip_df, dataset, clip_length=1)

        if result["auc"] is not None and result["auc"] > best_auc:
            best_auc = result["auc"]
            best_result = result
            best_threshold_pct = pct

    return best_result, best_threshold_pct


def single_stage_validate(scores, df_test, dataset, clip_length):
    clip_df = pd.DataFrame({"anomaly_score": scores, "video_name": df_test["video_name"].values})
    return validate_anomaly_scores(clip_df, dataset, clip_length)

# ============================================================================
# GAUSSIAN SMOOTHING SWEEP
# ============================================================================

def smoothing_sweep(result):
    df = result["frame_level_df"]
    raw_auc = result["auc"]
    y_true = df["gt_label"].values

    video_groups = {
        vn: df.loc[df["video_name"] == vn, "anomaly_score"].values
        for vn in df["video_name"].unique()
    }

    sigma_aucs = {}
    for sigma in SIGMAS:
        smoothed = []
        for scores in video_groups.values():
            smoothed.extend(gaussian_filter1d(scores, sigma=sigma))
        try:
            sigma_aucs[sigma] = roc_auc_score(y_true, smoothed)
        except Exception:
            sigma_aucs[sigma] = None

    best_smoothed = raw_auc
    best_sigma = 0.0
    for sigma, auc in sigma_aucs.items():
        if auc is not None and auc > best_smoothed:
            best_smoothed = auc
            best_sigma = sigma

    return sigma_aucs, best_smoothed, best_sigma

# ============================================================================
# METHOD REGISTRY (loaded from validation/methods/)
# ============================================================================

ALL_METHODS = {**DISTANCE_METHODS, **RECONSTRUCTION_METHODS}

EXPERIMENTS = [
    (method, modality, dataset)
    for method in ALL_METHODS
    for modality in ("visual", "textual")
    for dataset in ("ucsdped2", "cuhkavenue", "shanghaitech")
]

# ============================================================================
# RUNNER
# ============================================================================

def run_all():
    results = []
    total = len(EXPERIMENTS)

    for idx, (method, modality, dataset) in enumerate(EXPERIMENTS):
        print(f"\n{'='*70}")
        print(f"[{idx+1}/{total}] {method} | {modality} | {dataset}")
        print(f"{'='*70}")

        try:
            df_train, train_emb = load_embeddings(COARSE_EMB_PATHS[(modality, dataset, "train")])
            df_test_coarse, test_emb_coarse = load_embeddings(COARSE_EMB_PATHS[(modality, dataset, "test")])
        except Exception as e:
            print(f"LOAD FAIL (coarse): {e}")
            _append_fail(results, method, modality, dataset, f"COARSE_LOAD: {e}")
            continue

        test_emb_fine = None
        df_test_fine = None
        fine_key = (modality, dataset)
        if fine_key in FINE_EMB_PATHS:
            try:
                df_test_fine, test_emb_fine = load_embeddings(FINE_EMB_PATHS[fine_key])
                print(f"Fine embeddings loaded: {test_emb_fine.shape}")
            except Exception as e:
                print(f"Fine embeddings not available: {e}")

        has_fine = test_emb_fine is not None and df_test_fine is not None
        print(f"Train: {train_emb.shape}, Coarse test: {test_emb_coarse.shape}, two-stage: {has_fine}")

        try:
            t0 = time.time()
            score_fn = ALL_METHODS[method]
            coarse_scores, fine_scores = score_fn(
                train_emb,
                test_emb_coarse,
                test_emb_fine if has_fine else None,
            )
            print(f"Scores computed ({time.time()-t0:.1f}s)")

            if has_fine and fine_scores is not None:
                result, best_threshold_pct = two_stage_validate(
                    coarse_scores, fine_scores, df_test_coarse, df_test_fine, dataset)
                two_stage = True
                print(f"Two-stage AUC: {result['auc']:.4f} (threshold_pct={best_threshold_pct})")
            else:
                result = single_stage_validate(coarse_scores, df_test_coarse, dataset, COARSE_CLIP_LEN)
                best_threshold_pct = None
                two_stage = False
                print(f"Single-stage AUC: {result['auc']:.4f}")

            raw_auc = result["auc"]
            sigma_aucs, best_smoothed, best_sigma = smoothing_sweep(result)
            for s in SIGMAS:
                val = sigma_aucs.get(s)
                print(f"  sigma={s:5.1f}: {val:.4f}" if val else f"  sigma={s:5.1f}: N/A")
            print(f"  BEST: {best_smoothed:.4f} (sigma={best_sigma})")

            row = {
                "method": method, "modality": modality, "dataset": dataset,
                "raw_auc": round(raw_auc, 4) if raw_auc else None,
                "two_stage": two_stage,
                "best_threshold_pct": best_threshold_pct,
                "status": "OK",
            }
            for s in SIGMAS:
                row[f"s{s}"] = round(sigma_aucs[s], 4) if sigma_aucs.get(s) is not None else None
            row["best_smoothed"] = round(best_smoothed, 4)
            row["best_sigma"] = best_sigma
            results.append(row)

        except Exception as e:
            print(f"FAILED: {e}")
            import traceback
            traceback.print_exc()
            _append_fail(results, method, modality, dataset, f"ERROR: {e}")

        save_incremental(results)

    return results


def _append_fail(results, method, modality, dataset, status):
    row = {"method": method, "modality": modality, "dataset": dataset, "status": status}
    for s in SIGMAS:
        row[f"s{s}"] = None
    row.update({"raw_auc": None, "two_stage": False, "best_threshold_pct": None,
                "best_smoothed": None, "best_sigma": None})
    results.append(row)


def save_incremental(results):
    path = os.path.join(VALIDATION_DIR, "smoothing_impact_results.csv")
    pd.DataFrame(results).to_csv(path, index=False)


def print_summary(results):
    print(f"\n\n{'='*90}")
    print("SMOOTHING IMPACT SUMMARY")
    print(f"{'='*90}")

    ok = [r for r in results if r["status"] == "OK"]
    fail = len(results) - len(ok)
    print(f"Completed: {len(ok)}/{len(results)} ({fail} failures)")

    for modality in ("visual", "textual"):
        mod = [r for r in ok if r["modality"] == modality]
        if not mod:
            continue
        print(f"\n--- {modality.upper()} ---")
        print(f"{'Method':<18} {'Dataset':<12} {'Raw':>8} {'Best':>8} {'Sigma':>6} {'Thresh':>6} {'Delta':>8} {'2S':>3}")
        print("-" * 72)
        for r in sorted(mod, key=lambda x: (x["method"], x["dataset"])):
            delta = (r["best_smoothed"] - r["raw_auc"]) if r["raw_auc"] is not None else None
            ts = "Y" if r.get("two_stage") else "N"
            th = f"{r['best_threshold_pct']:.2f}" if r.get("best_threshold_pct") else "-"
            print(f"{r['method']:<18} {r['dataset']:<12} {r['raw_auc']:8.4f} {r['best_smoothed']:8.4f} "
                  f"{r['best_sigma']:6.1f} {th:>6} {delta:+8.4f} {ts:>3}")


if __name__ == "__main__":
    t0 = time.time()
    results = run_all()
    print_summary(results)
    print(f"\nTotal: {(time.time()-t0)/60:.1f} min")
