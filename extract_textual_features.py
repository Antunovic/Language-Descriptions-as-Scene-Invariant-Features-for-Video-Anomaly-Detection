"""
Extract Textual Features from Video Dataset

This script combines caption generation and embedding generation:
1. For each video, generate captions for all 16-frame clips using InternVL3.5-8B (dual GPU)
2. Free GPU memory from caption models
3. Generate text embeddings for all captions using Qwen3-Embedding-8B (dual GPU)
4. Save results to parquet file

Supports dual-GPU processing for both caption and embedding generation.
"""

import warnings
import os
import logging
import time
import gc
from typing import List
from concurrent.futures import ThreadPoolExecutor

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

import CONFIG
from internvl3_5_model import InternVL3_5Model
from qwen3_embedding_model import Qwen3EmbeddingModel
from datasets import ShanghaiTechDataset, UCSDped2Dataset, CUHKAvenueDataset


def process_videos_on_device(
    caption_model: InternVL3_5Model,
    dataset: ShanghaiTechDataset,
    video_indices: List[int],
    caption_prompt: str,
    device_id: int = 0,
) -> List[dict]:
    """
    Process a subset of videos on a specific device for caption generation.
    
    Args:
        caption_model: Caption model instance (already on correct device)
        dataset: Dataset to process
        video_indices: Indices of videos to process
        caption_prompt: Prompt for caption generation
        device_id: GPU device ID (for logging)
        
    Returns:
        List of dicts with video_name, clip_index, caption
    """
    results = []
    
    # Count total clips for progress bar
    total_clips = 0
    for video_idx in video_indices:
        clips, _, _ = dataset[video_idx]
        total_clips += clips.shape[0]
    
    pbar = tqdm(
        total=total_clips,
        desc=f"GPU {device_id} captions",
        position=device_id,
        leave=True
    )
    
    for video_idx in video_indices:
        clips, labels, metadata = dataset[video_idx]
        video_name = metadata['video_name']
        num_clips = clips.shape[0]
        
        for clip_idx in range(num_clips):
            clip = clips[clip_idx]
            
            # Permute from (T, C, H, W) to (T, H, W, C) for InternVL processing
            clip_np = clip.permute(0, 2, 3, 1).numpy().astype('uint8')
            
            # Subsample: take every 2nd frame to reduce memory usage
            # (e.g., 32 frames -> 16 frames for caption model)
            #clip_np_subsampled = clip_np[::2]
            
            # Generate caption
            caption = caption_model.generate_caption(
                frames=clip_np,
                prompt=caption_prompt,
                max_new_tokens=150,
                temperature=0.3,
            )
            
            results.append({
                'video_name': video_name,
                'clip_index': clip_idx,
                'caption': caption,
                'original_video_idx': video_idx
            })
            
            pbar.update(1)
    
    pbar.close()
    return results


def process_embeddings_on_device(
    embedding_model: Qwen3EmbeddingModel,
    captions: List[str],
    indices: List[int],
    device_id: int = 0,
) -> List[tuple]:
    """
    Process a subset of captions on a specific device for embedding generation.
    
    Args:
        embedding_model: Embedding model instance (already on correct device)
        captions: All captions
        indices: Indices of captions to process
        device_id: GPU device ID (for logging)
        
    Returns:
        List of (index, embedding) tuples
    """
    # Get subset of captions for this device
    captions_subset = [captions[i] for i in indices]
    
    print(f"GPU {device_id}: Encoding {len(captions_subset)} captions...")
    
    # Generate embeddings with progress
    embeddings = embedding_model.encode(
        captions_subset,
        normalize=True,
        batch_size=8,
        show_progress=True
    )
    
    print(f"GPU {device_id}: Done!")
    
    # Return with original indices
    return [(indices[i], embeddings[i]) for i in range(len(indices))]


def extract_textual_features(
    dataset_name: str = "shanghaitech",
    split: str = "train",
    max_videos: int = None,
    caption_prompt: str = None,
):
    """
    Extract textual features (captions + embeddings) from video dataset.
    
    Uses dual-GPU processing for both caption and embedding generation.
    
    Args:
        split: Dataset split to process ("train" or "test")
        max_videos: Maximum number of videos to process (None = all)
        caption_prompt: Custom prompt for caption generation
    """
    dataset_name = dataset_name.lower()
    if dataset_name == "shanghaitech":
        print(f"Processing ShanghaiTech {split.upper()} Dataset")
        root_dir = CONFIG.SHANGHAITECH_TRAIN if split == "train" else CONFIG.SHANGHAITECH_TEST
        dataset_class = ShanghaiTechDataset
    elif dataset_name == "ucsdped2":
        print(f"Processing UCSD Ped2 {split.upper()} Dataset")
        root_dir = CONFIG.UCSD_PED2_TRAIN if split == "train" else CONFIG.UCSD_PED2_TEST
        dataset_class = UCSDped2Dataset
    elif dataset_name == "cuhkavenue":
        print(f"Processing CUHK Avenue {split.upper()} Dataset")
        root_dir = CONFIG.CUHK_AVENUE_TRAIN if split == "train" else CONFIG.CUHK_AVENUE_TEST
        dataset_class = CUHKAvenueDataset
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
        
    print("=" * 60)
    
    # Check available GPUs
    num_gpus = torch.cuda.device_count()
    print(f"\nDetected {num_gpus} GPU(s)")
    for i in range(num_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    
    use_dual_gpu = num_gpus >= 2
    
    if use_dual_gpu:
        print("\n*** DUAL-GPU MODE ENABLED ***")
    else:
        print("\n*** SINGLE-GPU MODE ***")
    
    # Default caption prompt
    if caption_prompt is None:
        caption_prompt = "Describe what is happening in this video clip."
    
    # 1. Load Dataset
    print("\n[1/5] Loading Dataset...")
    
    dataset = dataset_class(
        root_dir=root_dir,
        split=split,
        load_labels=False,
        include_remainder=True,
    )
    
    num_videos = len(dataset)
    if max_videos is not None:
        num_videos = min(num_videos, max_videos)
    
    print(f"[OK] Dataset loaded ({num_videos} videos to process)")
    
    start_time = time.time()
    
    # =========================================================================
    # PHASE 1: CAPTION GENERATION
    # =========================================================================
    print("\n[2/5] Loading Caption Model(s) (InternVL3.5-4B)...")
    
    if use_dual_gpu:
        print("Loading model on GPU 0...")
        caption_model_gpu0 = InternVL3_5Model(device="cuda:0")
        print("Loading model on GPU 1...")
        caption_model_gpu1 = InternVL3_5Model(device="cuda:1")
        print("[OK] Both caption models loaded")
    else:
        caption_model = InternVL3_5Model()
        print("[OK] Caption model loaded")
    
    print("\n[3/5] Generating Captions...")
    caption_start = time.time()
    
    if use_dual_gpu:
        # Split videos between two GPUs
        # Split videos between two GPUs (70% for GPU 0, 30% for GPU 1)
        mid_point = int(num_videos * 0.65)
        indices_gpu0 = list(range(0, mid_point))
        indices_gpu1 = list(range(mid_point, num_videos))
        
        print(f"GPU 0 will process videos: 0-{mid_point - 1} ({len(indices_gpu0)} videos)")
        print(f"GPU 1 will process videos: {mid_point}-{num_videos - 1} ({len(indices_gpu1)} videos)")
        
        # Process in parallel using threads
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_gpu0 = executor.submit(
                process_videos_on_device,
                caption_model_gpu0,
                dataset,
                indices_gpu0,
                caption_prompt,
                0
            )
            future_gpu1 = executor.submit(
                process_videos_on_device,
                caption_model_gpu1,
                dataset,
                indices_gpu1,
                caption_prompt,
                1
            )
            
            results_gpu0 = future_gpu0.result()
            results_gpu1 = future_gpu1.result()
        
        # Combine and sort results
        all_caption_data = results_gpu0 + results_gpu1
        all_caption_data.sort(key=lambda x: (x['original_video_idx'], x['clip_index']))
        
    else:
        all_caption_data = []
        
        for video_idx in tqdm(range(num_videos), desc="Processing videos"):
            clips, labels, metadata = dataset[video_idx]
            video_name = metadata['video_name']
            num_clips = clips.shape[0]
            
            for clip_idx in range(num_clips):
                clip = clips[clip_idx]
                clip_np = clip.permute(0, 2, 3, 1).numpy().astype('uint8')
                
                # Subsample: take every 2nd frame to reduce memory usage
                #clip_np_subsampled = clip_np[::2]
                
                caption = caption_model.generate_caption(
                    frames=clip_np,
                    prompt=caption_prompt,
                    max_new_tokens=150,
                    temperature=0.3,
                )
                
                all_caption_data.append({
                    'video_name': video_name,
                    'clip_index': clip_idx,
                    'caption': caption,
                    'original_video_idx': video_idx
                })
    
    caption_time = time.time() - caption_start
    total_clips = len(all_caption_data)
    print(f"[OK] Generated {total_clips} captions in {caption_time:.2f}s ({caption_time/60:.1f} min)")
    
    # =========================================================================
    # FREE GPU MEMORY
    # =========================================================================
    print("\n--- Freeing GPU memory from caption models ---")
    
    if use_dual_gpu:
        del caption_model_gpu0
        del caption_model_gpu1
    else:
        del caption_model
    
    gc.collect()
    torch.cuda.empty_cache()
    print("[OK] GPU memory freed")
    
    # =========================================================================
    # PHASE 2: EMBEDDING GENERATION
    # =========================================================================
    print("\n[4/5] Loading Embedding Model(s) (Qwen3-Embedding-8B)...")
    
    # Extract all captions
    all_captions = [d['caption'] for d in all_caption_data]
    
    if use_dual_gpu:
        print("Loading model on GPU 0...")
        embedding_model_gpu0 = Qwen3EmbeddingModel(device="cuda:0")
        embedding_model_gpu0.load_model()
        print("Loading model on GPU 1...")
        embedding_model_gpu1 = Qwen3EmbeddingModel(device="cuda:1")
        embedding_model_gpu1.load_model()
        print("[OK] Both embedding models loaded")
    else:
        embedding_model = Qwen3EmbeddingModel(
            device="cuda:0" if torch.cuda.is_available() else "cpu"
        )
        embedding_model.load_model()
        print("[OK] Embedding model loaded")
    
    print("\n[5/5] Generating Embeddings...")
    embedding_start = time.time()
    
    if use_dual_gpu:
        # Split captions between two GPUs
        # Split captions between two GPUs (70% for GPU 0, 30% for GPU 1)
        mid_point = int(len(all_captions) * 0.6)
        indices_gpu0 = list(range(0, mid_point))
        indices_gpu1 = list(range(mid_point, len(all_captions)))
        
        print(f"GPU 0 will process captions: 0-{mid_point - 1} ({len(indices_gpu0)} captions)")
        print(f"GPU 1 will process captions: {mid_point}-{len(all_captions) - 1} ({len(indices_gpu1)} captions)")
        
        # Process in parallel
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_gpu0 = executor.submit(
                process_embeddings_on_device,
                embedding_model_gpu0,
                all_captions,
                indices_gpu0,
                0
            )
            future_gpu1 = executor.submit(
                process_embeddings_on_device,
                embedding_model_gpu1,
                all_captions,
                indices_gpu1,
                1
            )
            
            results_gpu0 = future_gpu0.result()
            results_gpu1 = future_gpu1.result()
        
        # Combine and sort by original index
        all_embedding_results = results_gpu0 + results_gpu1
        all_embedding_results.sort(key=lambda x: x[0])
        embeddings = [emb for _, emb in all_embedding_results]
        
    else:
        embeddings_array = embedding_model.encode(
            all_captions,
            normalize=True,
            batch_size=8,
            show_progress=True
        )
        embeddings = [embeddings_array[i] for i in range(len(all_captions))]
    
    embedding_time = time.time() - embedding_start
    print(f"[OK] Generated embeddings in {embedding_time:.2f}s")
    
    # =========================================================================
    # SAVE RESULTS
    # =========================================================================
    
    # Build final data
    all_data = []
    for i, d in enumerate(all_caption_data):
        all_data.append({
            'video_name': d['video_name'],
            'clip_index': d['clip_index'],
            'caption': d['caption'],
            'embedding': embeddings[i].tolist() if hasattr(embeddings[i], 'tolist') else embeddings[i]
        })
    
    elapsed_time = time.time() - start_time
    
    # Create DataFrame
    df = pd.DataFrame(all_data)
    
    # Save to parquet
    if dataset_name == "shanghaitech":
        output_path = CONFIG.SHANGHAITECH_TEXTUAL_TRAIN_EMBEDDINGS_PATH if split == "train" else CONFIG.SHANGHAITECH_TEXTUAL_TEST_EMBEDDINGS_PATH
    elif dataset_name == "ucsdped2":
        output_path = CONFIG.UCSD_PED2_TEXTUAL_TRAIN_EMBEDDINGS_PATH if split == "train" else CONFIG.UCSD_PED2_TEXTUAL_TEST_EMBEDDINGS_PATH
    else:
        output_path = CONFIG.CUHK_AVENUE_TEXTUAL_TRAIN_EMBEDDINGS_PATH if split == "train" else CONFIG.CUHK_AVENUE_TEXTUAL_TEST_EMBEDDINGS_PATH
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Total videos processed: {num_videos}")
    print(f"Total clips: {total_clips}")
    print(f"Embedding dimension: {len(all_data[0]['embedding'])}")
    print(f"Caption generation time: {caption_time:.2f}s ({caption_time/60:.1f} min)")
    print(f"Embedding generation time: {embedding_time:.2f}s ({embedding_time/60:.1f} min)")
    print(f"Total processing time: {elapsed_time:.2f}s ({elapsed_time/60:.1f} min)")
    print(f"Speed: {total_clips / elapsed_time:.2f} clips/second")
    print(f"Output saved to: {output_path}")
    print(f"DataFrame shape: {df.shape}")
    
    print("\n" + "=" * 60)
    print("Textual Feature Extraction Complete!")
    print("=" * 60)


def main():
    """Main entry point with manual configuration."""
    
    # ========== CONFIGURE PARAMETERS HERE ==========
    dataset_name = "ucsdped2"  # "shanghaitech", "ucsdped2", or "cuhkavenue"
    split = "train"              # "train" or "test"
    max_videos = None           # None = all videos, or set to integer
    caption_prompt =""""Role": Expert Security Surveillance Analyst. Your goal is to provide highly accurate, objective, and motion-focused descriptions of video clips
                        "Context": Pedestrian-only campus zone. Fixed cam, the video clip consists of 8 frames captured from a fixed surveillance camera, covering approximately 1 second of real-time footage.
                        "Instruction": Analyze objects, motion, and relationships. Focus on detecting deviations from normal pedestrian behavior (sitting, walking, standing).
                        "Format Constraint": Use max 150 tokens. Bullet points only. Strictly follow this schema:

                        - ENTITIES: [List only: who/what and appearance]
                        - DYNAMICS: [Key movements across frames]
                        - INTERACTIONS: [Spatial relation between subjects]""" 
                        
                         # None = default prompt, or set custom prompt
    # ===============================================
    
    extract_textual_features(
        dataset_name=dataset_name,
        split=split,
        max_videos=max_videos,
        caption_prompt=caption_prompt,
    )


if __name__ == "__main__":
    main()

#cuhkavenue train prompt2 videos-0.5