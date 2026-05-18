"""
Validator for Video Anomaly Detection

Converts clip-level anomaly scores to frame-level predictions and evaluates against ground truth.
Handles alignment between clip-based scores and frame-based ground truth labels.
"""

import pandas as pd
import numpy as np
import os
from sklearn.metrics import roc_curve, auc, roc_auc_score
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')

# ============================================================================
# Dataset Configuration
# ============================================================================

DATASET_CONFIG = {
    "ucsdped2": {
        "gt_file": "embeddings/gt/ucsd_ped2_gt.parquet",
    },
    "cuhkavenue": {
        "gt_file": "embeddings/gt/cuhk_avenue_gt.parquet",
    },
    "shanghaitech": {
        "gt_file": "embeddings/gt/shanghaitech_gt.parquet",
    },
}

# ============================================================================
# Main Validator Function
# ============================================================================

def validate_anomaly_scores(clip_scores_df, dataset_name, clip_length=32):
    """
    Validates anomaly scores by expanding clip-level scores to frame-level
    and aligning with ground truth (per-video alignment).

    Args:
        clip_scores_df (pd.DataFrame): Clip-level scores with columns:
            - 'anomaly_score': float score for each clip
            - 'video_name': video identifier (required for per-video alignment)
        dataset_name (str): Name of dataset ("ucsdped2", "cuhkavenue", "shanghaitech")
        clip_length (int): Number of frames per clip (default: 32)

    Returns:
        dict: Dictionary containing:
            - 'frame_level_df': DataFrame with columns [video_name, frame_idx, gt_label, anomaly_score]
            - 'auc': ROC-AUC score
            - 'fpr': False positive rates
            - 'tpr': True positive rates
            - 'alignment_info': Dictionary with alignment details
    """

    print(f"\n{'='*70}")
    print(f"VALIDATOR - Dataset: {dataset_name.upper()}")
    print(f"{'='*70}")

    # ---- Load ground truth ----
    gt_file = DATASET_CONFIG[dataset_name]["gt_file"]
    if not os.path.exists(gt_file):
        raise FileNotFoundError(f"Ground truth file not found: {gt_file}")

    print(f"\nLoading ground truth from: {gt_file}")
    gt_df = pd.read_parquet(gt_file)
    print(f"GT DataFrame shape: {gt_df.shape}")
    print(f"GT columns: {gt_df.columns.tolist()}")

    # ---- Expand clip scores to frame level (per-video) ----
    print(f"\nExpanding clip-level scores to frame-level (per-video)...")
    print(f"Clip length: {clip_length}")
    print(f"Number of clips: {len(clip_scores_df)}")

    # Check if video_name is available for per-video alignment
    has_video_name = 'video_name' in clip_scores_df.columns

    if has_video_name:
        # Per-video alignment (correct approach)
        print(f"Using per-video alignment...")
        frame_data = []
        alignment_info = {
            'original_frames': 0,
            'original_gt': len(gt_df),
            'aligned_length': 0,
            'frames_discarded': 0,
            'gt_rows_discarded': 0,
        }

        # Get unique videos in order they appear
        unique_videos = clip_scores_df['video_name'].unique()

        for video_name in unique_videos:
            video_clips = clip_scores_df[clip_scores_df['video_name'] == video_name]
            video_gt = gt_df[gt_df['video_name'] == video_name]

            # Expand this video's clips to frames
            video_frame_scores = np.repeat(
                video_clips['anomaly_score'].values,
                clip_length
            )

            n_expanded = len(video_frame_scores)
            n_gt = len(video_gt)

            if n_expanded < n_gt:
                print(f"  WARNING: Video {video_name} has {n_gt} GT frames but only "
                      f"{n_expanded} score frames. Expand using 8-frame embeddings "
                      f"to cover all GT frames.")

            # Always align to GT length — never discard GT rows.
            # Experiment scripts are responsible for providing enough scores
            # (using 8-frame embeddings to fill gaps beyond 32-frame coverage).
            # Trim excess scores; if short, repeat last score as fallback.
            if n_expanded >= n_gt:
                video_frame_scores = video_frame_scores[:n_gt]
            else:
                pad_value = video_frame_scores[-1] if n_expanded > 0 else 0.0
                video_frame_scores = np.concatenate([
                    video_frame_scores,
                    np.full(n_gt - n_expanded, pad_value)
                ])
            aligned_len = n_gt

            video_gt_labels = video_gt['label'].values[:aligned_len]

            # Store results
            for frame_idx, (gt_label, anomaly_score) in enumerate(
                zip(video_gt_labels, video_frame_scores)
            ):
                frame_data.append({
                    'video_name': video_name,
                    'frame_idx': frame_idx,
                    'gt_label': gt_label,
                    'anomaly_score': anomaly_score,
                })

            alignment_info['original_frames'] += n_expanded
            alignment_info['aligned_length'] += aligned_len
            alignment_info['frames_discarded'] += max(0, n_expanded - n_gt)
            alignment_info['gt_rows_discarded'] = 0  # GT is never discarded

        frame_level_df = pd.DataFrame(frame_data)
        print(f"Per-video alignment complete")
        print(f"  Total videos processed: {len(unique_videos)}")

    else:
        # Fallback: global alignment (less accurate)
        print(f"WARNING: video_name not found. Using global alignment (less accurate)...")
        frame_scores = []
        for idx, row in clip_scores_df.iterrows():
            score = row['anomaly_score']
            for _ in range(clip_length):
                frame_scores.append(score)

        frame_scores = np.array(frame_scores)
        n_scores = len(frame_scores)
        n_gt = len(gt_df)

        if n_scores < n_gt:
            print(f"  WARNING: Only {n_scores} score frames for {n_gt} GT frames. "
                  f"Expand using 8-frame embeddings to cover all GT frames.")

        # Always align to GT length — never discard GT rows
        if n_scores >= n_gt:
            frame_scores_aligned = frame_scores[:n_gt]
            frames_discarded = n_scores - n_gt
        else:
            pad_value = frame_scores[-1] if n_scores > 0 else 0.0
            frame_scores_aligned = np.concatenate([
                frame_scores,
                np.full(n_gt - n_scores, pad_value)
            ])
            frames_discarded = 0

        gt_aligned = gt_df.iloc[:n_gt].copy()

        alignment_info = {
            'original_frames': n_scores,
            'original_gt': n_gt,
            'aligned_length': n_gt,
            'frames_discarded': frames_discarded,
            'gt_rows_discarded': 0,
        }

        gt_aligned['anomaly_score'] = frame_scores_aligned
        frame_level_df = gt_aligned[[c for c in gt_aligned.columns if c != 'dataset'] + ['anomaly_score']]
        if 'label' in frame_level_df.columns:
            frame_level_df = frame_level_df.rename(columns={'label': 'gt_label'})

    print(f"  Aligned length: {alignment_info['aligned_length']}")
    print(f"  Score frames discarded (from padding): {alignment_info['frames_discarded']}")
    print(f"  GT rows discarded: {alignment_info['gt_rows_discarded']}")

    # ---- Frame-level DataFrame ready ----
    print(f"\nFrame-level DataFrame created:")
    print(f"  Shape: {frame_level_df.shape}")
    print(f"  Columns: {frame_level_df.columns.tolist()}")

    # ---- Compute metrics ----
    print(f"\nComputing ROC-AUC...")
    y_true = frame_level_df['gt_label'].values
    y_scores = frame_level_df['anomaly_score'].values

    # Check if we have both classes
    if len(np.unique(y_true)) < 2:
        print(f"  WARNING: Only one class in ground truth. Skipping AUC computation.")
        roc_auc = None
        fpr = None
        tpr = None
    else:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        print(f"  ROC-AUC: {roc_auc:.4f}")

    # Class distribution
    n_normal = (y_true == 0).sum()
    n_anomaly = (y_true == 1).sum()
    print(f"\nClass distribution:")
    print(f"  Normal: {n_normal} ({100*n_normal/len(y_true):.1f}%)")
    print(f"  Anomaly: {n_anomaly} ({100*n_anomaly/len(y_true):.1f}%)")

    # Score statistics
    print(f"\nAnomaly score statistics:")
    print(f"  Min: {y_scores.min():.4f}")
    print(f"  Max: {y_scores.max():.4f}")
    print(f"  Mean: {y_scores.mean():.4f}")
    print(f"  Std: {y_scores.std():.4f}")

    print(f"\n{'='*70}\n")

    return {
        'frame_level_df': frame_level_df,
        'auc': roc_auc,
        'fpr': fpr,
        'tpr': tpr,
        'alignment_info': alignment_info,
        'y_true': y_true,
        'y_scores': y_scores,
    }


def save_results(validation_result, dataset_name, output_dir=None):
    """
    Save validation results (CSV and ROC plot) to disk.

    Args:
        validation_result (dict): Result from validate_anomaly_scores()
        dataset_name (str): Dataset name for file naming
        output_dir (str): Output directory (defaults to current directory)
    """
    if output_dir is None:
        output_dir = "."

    # Save DataFrame
    csv_path = os.path.join(output_dir, f"validation_results_{dataset_name}.csv")
    validation_result['frame_level_df'].to_csv(csv_path, index=False)
    print(f"Results saved to: {csv_path}")

    # Save ROC plot if AUC was computed
    if validation_result['auc'] is not None:
        png_path = os.path.join(output_dir, f"roc_validation_{dataset_name}.png")
        plt.figure(figsize=(10, 8))
        plt.plot(validation_result['fpr'], validation_result['tpr'],
                color='blue', lw=3,
                label=f'{dataset_name.upper()} (AUC = {validation_result["auc"]:.4f})')
        plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {dataset_name.upper()}')
        plt.legend(loc='lower right')
        plt.savefig(png_path, dpi=150)
        plt.close()
        print(f"ROC plot saved to: {png_path}")


def print_alignment_summary(alignment_info):
    """Print a summary of alignment operations."""
    print(f"\nAlignment Summary:")
    print(f"  Original frame scores: {alignment_info['original_frames']}")
    print(f"  Original GT frames: {alignment_info['original_gt']}")
    print(f"  Final aligned length: {alignment_info['aligned_length']}")
    print(f"  Frames discarded from scores: {alignment_info['frames_discarded']}")
    print(f"  GT rows discarded: {alignment_info['gt_rows_discarded']}")

