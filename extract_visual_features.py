"""
Extract Visual Features from InternVL3.5-8B Vision Encoder

This script extracts visual embeddings from the vision encoder component
of InternVL3.5, without passing through the language model.

Usage:
    - Split each video into 16-frame clips using sliding window
    - Generate one visual embedding per clip
"""

import warnings
import os
import sys
import io

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", message=".*FlashAttention.*")

import torch
import numpy as np
from PIL import Image
from typing import List, Union, Optional
from transformers import AutoModel
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

import pandas as pd
from tqdm import tqdm

import CONFIG
from datasets import ShanghaiTechDataset, UCSDped2Dataset, CUHKAvenueDataset


class InternVL3_5VisualFeatureExtractor:
    """
    Extracts visual features from InternVL3.5's vision encoder.
    
    This class loads the vision encoder and extracts embeddings
    without running the language model component.
    """
    
    # ImageNet normalization constants
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    
    def __init__(
        self,
        model_name: str = None,
        device: str = None,
        load_in_8bit: bool = None,
        load_in_4bit: bool = None,
        input_size: int = 448,
    ):
        """
        Initialize the visual feature extractor.
        
        Args:
            model_name: HuggingFace model identifier for InternVL3.5
            device: Device to load model on ('cuda' or 'cpu')
            load_in_8bit: Whether to load model in 8-bit mode
            load_in_4bit: Whether to load model in 4-bit mode
            input_size: Input image size for the vision encoder (default 448)
        """
        self.model_name = model_name or CONFIG.INTERN_VL3_5_MODEL_NAME
        self.device = device or CONFIG.INTERN_VL3_5_DEVICE
        self.load_in_8bit = load_in_8bit if load_in_8bit is not None else CONFIG.INTERN_VL3_5_LOAD_IN_8BIT
        self.load_in_4bit = load_in_4bit if load_in_4bit is not None else CONFIG.INTERN_VL3_5_LOAD_IN_4BIT
        self.input_size = input_size
        
        self.model = None
        self.vision_model = None
        self.transform = self._build_transform()
        
        print(f"Initializing InternVL3.5 Visual Feature Extractor: {self.model_name}")
        self._load_model()
    
    def _build_transform(self):
        """Build image preprocessing transform."""
        return transforms.Compose([
            transforms.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            transforms.Resize((self.input_size, self.input_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
        ])
    
    def _load_model(self):
        """Load the InternVL3.5 model and extract vision encoder."""
        print(f"Loading model on device: {self.device}")
        
        # Prepare loading kwargs
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16,
        }
        
        # Add quantization config if requested
        if self.load_in_8bit:
            print("Loading model in 8-bit mode...")
            model_kwargs["load_in_8bit"] = True
            model_kwargs["device_map"] = "auto"
        elif self.load_in_4bit:
            print("Loading model in 4-bit mode...")
            model_kwargs["load_in_4bit"] = True
            model_kwargs["device_map"] = "auto"
        
        # Load full model (suppress stdout temporarily)
        print("Loading model (this may take a few minutes)...")
        original_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            self.model = AutoModel.from_pretrained(
                self.model_name,
                **model_kwargs
            )
        finally:
            sys.stdout = original_stdout
        
        # Move to device if not using quantization
        if not self.load_in_8bit and not self.load_in_4bit:
            self.model = self.model.to(self.device)
        
        self.model.eval()
        
        # Extract vision model component
        if hasattr(self.model, 'vision_model'):
            self.vision_model = self.model.vision_model
            print("✓ Extracted vision_model from InternVL3.5")
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'vision_model'):
            self.vision_model = self.model.model.vision_model
            print("✓ Extracted vision_model from model.model")
        else:
            print("Available model attributes:")
            for attr in dir(self.model):
                if not attr.startswith('_') and 'vision' in attr.lower():
                    print(f"  - {attr}")
            raise AttributeError("Could not find vision_model in the model.")
        
        print("Model loaded successfully!")
        print(f"Vision model type: {type(self.vision_model).__name__}")
    
    def preprocess_frame(self, frame: Union[np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Preprocess a single frame for the vision encoder.
        
        Args:
            frame: Input frame as numpy array (H, W, C) or PIL Image
            
        Returns:
            Preprocessed tensor ready for model input
        """
        if isinstance(frame, np.ndarray):
            if frame.shape[-1] == 3:  # (H, W, C)
                pil_image = Image.fromarray(frame.astype('uint8'), 'RGB')
            elif len(frame.shape) == 2:  # (H, W) grayscale
                pil_image = Image.fromarray(frame.astype('uint8'), 'L').convert('RGB')
            else:
                raise ValueError(f"Unexpected frame shape: {frame.shape}")
        elif isinstance(frame, Image.Image):
            pil_image = frame.convert('RGB')
        else:
            raise TypeError(f"Unsupported frame type: {type(frame)}")
        
        return self.transform(pil_image)
    
    def extract_clip_features(
        self,
        clip: np.ndarray,
        aggregate: str = "mean",
    ) -> np.ndarray:
        """
        Extract visual features from a single video clip (16 frames).
        
        Args:
            clip: Video clip with shape (T, H, W, C) where T=16
            aggregate: Aggregation method ('mean', 'max', 'concat', 'none')
            
        Returns:
            Aggregated feature vector (hidden_size,) or matrix (T, hidden_size)
        """
        # Preprocess all frames in the clip
        # clip shape: (T, H, W, C) -> list of preprocessed tensors
        pixel_values = torch.stack([
            self.preprocess_frame(clip[i]) for i in range(clip.shape[0])
        ]).to(torch.bfloat16)
        
        # Move to model device
        model_device = next(self.vision_model.parameters()).device
        pixel_values = pixel_values.to(model_device)
        
        # Extract features using vision model
        with torch.no_grad():
            outputs = self.vision_model(pixel_values)
            
            # Handle different output formats
            if hasattr(outputs, 'last_hidden_state'):
                hidden_states = outputs.last_hidden_state
            elif hasattr(outputs, 'pooler_output'):
                features = outputs.pooler_output.cpu().float().numpy()
                return self._aggregate_features(features, aggregate)
            elif isinstance(outputs, torch.Tensor):
                hidden_states = outputs
            else:
                hidden_states = outputs[0]
        
        # Extract CLS token for each frame (first token)
        frame_features = hidden_states[:, 0, :].cpu().float().numpy()
        
        return self._aggregate_features(frame_features, aggregate)
    
    def _aggregate_features(
        self,
        features: np.ndarray,
        aggregate: str,
    ) -> np.ndarray:
        """
        Aggregate frame-level features into clip-level feature.
        
        Args:
            features: Frame features with shape (T, hidden_size)
            aggregate: Aggregation method
            
        Returns:
            Aggregated feature vector or matrix
        """
        if aggregate == "mean":
            return features.mean(axis=0)
        elif aggregate == "max":
            return features.max(axis=0)
        elif aggregate == "concat":
            return features.flatten()
        elif aggregate == "none":
            return features
        else:
            raise ValueError(f"Unknown aggregation method: {aggregate}")


def process_clips_on_device(
    extractor: InternVL3_5VisualFeatureExtractor,
    clips: torch.Tensor,
    clip_indices: List[int],
    aggregate: str = "mean",
    device_id: int = 0,
) -> List[tuple]:
    """
    Process a subset of clips on a specific device.
    
    Args:
        extractor: Feature extractor instance (already on correct device)
        clips: All clips tensor (num_clips, T, C, H, W)
        clip_indices: Indices of clips to process
        aggregate: Aggregation method for frame features
        device_id: GPU device ID (for logging)
        
    Returns:
        List of (clip_index, embedding) tuples
    """
    results = []
    
    for idx in clip_indices:
        clip = clips[idx]
        
        # Permute from (T, C, H, W) to (T, H, W, C) for feature extraction
        clip_np = clip.permute(0, 2, 3, 1).numpy().astype('uint8')
        
        # Extract features for this clip
        embedding = extractor.extract_clip_features(
            clip=clip_np,
            aggregate=aggregate
        )
        
        results.append((idx, embedding))
    
    return results


def extract_features_dual_gpu(
    clips: torch.Tensor,
    aggregate: str = "mean",
) -> np.ndarray:
    """
    Extract features using two GPUs in parallel.
    
    Splits clips between two GPUs and processes them concurrently.
    
    Args:
        clips: All clips tensor (num_clips, T, C, H, W)
        aggregate: Aggregation method for frame features
        
    Returns:
        Embeddings array (num_clips, hidden_size)
    """
    from concurrent.futures import ThreadPoolExecutor
    
    num_clips = clips.shape[0]
    
    # Split clip indices between two GPUs
    mid_point = num_clips // 2
    indices_gpu0 = list(range(0, mid_point))
    indices_gpu1 = list(range(mid_point, num_clips))
    
    print(f"GPU 0 will process clips: 0-{mid_point - 1} ({len(indices_gpu0)} clips)")
    print(f"GPU 1 will process clips: {mid_point}-{num_clips - 1} ({len(indices_gpu1)} clips)")
    
    # Load extractors on each GPU
    print("\nLoading model on GPU 0...")
    extractor_gpu0 = InternVL3_5VisualFeatureExtractor(device="cuda:0")
    
    print("\nLoading model on GPU 1...")
    extractor_gpu1 = InternVL3_5VisualFeatureExtractor(device="cuda:1")
    
    print("\nBoth models loaded. Starting parallel extraction...")
    
    # Process clips in parallel using threads
    # GIL is released during GPU operations so this works well
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_gpu0 = executor.submit(
            process_clips_on_device,
            extractor_gpu0,
            clips,
            indices_gpu0,
            aggregate,
            0
        )
        future_gpu1 = executor.submit(
            process_clips_on_device,
            extractor_gpu1,
            clips,
            indices_gpu1,
            aggregate,
            1
        )
        
        # Wait for both to complete
        results_gpu0 = future_gpu0.result()
        results_gpu1 = future_gpu1.result()
    
    # Combine results and sort by original index
    all_results = results_gpu0 + results_gpu1
    all_results.sort(key=lambda x: x[0])  # Sort by clip index
    
    # Extract just the embeddings (in correct order)
    embeddings = np.array([emb for _, emb in all_results])
    
    return embeddings


def extract_features_single_gpu(
    clips: torch.Tensor,
    extractor: InternVL3_5VisualFeatureExtractor,
    aggregate: str = "mean",
) -> np.ndarray:
    """
    Extract features using a single GPU (original method).
    
    Args:
        clips: All clips tensor (num_clips, T, C, H, W)
        extractor: Feature extractor instance
        aggregate: Aggregation method for frame features
        
    Returns:
        Embeddings array (num_clips, hidden_size)
    """
    num_clips = clips.shape[0]
    all_embeddings = []
    
    for i in range(num_clips):
        clip = clips[i]
        
        # Permute from (T, C, H, W) to (T, H, W, C) for feature extraction
        clip_np = clip.permute(0, 2, 3, 1).numpy().astype('uint8')
        
        # Extract features for this clip
        embedding = extractor.extract_clip_features(
            clip=clip_np,
            aggregate=aggregate
        )
        
        all_embeddings.append(embedding)
    
    return np.array(all_embeddings)


def main():
    """
    Extract visual features from entire ShanghaiTech dataset.
    
    Processes all videos, extracts embeddings for each clip,
    and saves results to a parquet file.
    
    Automatically uses dual-GPU processing if two GPUs are available.
    """
    import time
    import os
    
    # ========== CONFIGURE PARAMETERS HERE ==========
    dataset_name = "cuhkavenue"  # "shanghaitech", "ucsdped2", or "cuhkavenue"
    split = "test"               # "train" or "test"
    clip_length = 32             # 32 for coarse visual_32 embeddings, 8 for fine visual_8 embeddings
    # ===============================================

    dataset_name = dataset_name.lower()
    if clip_length not in (8, 32):
        raise ValueError(f"clip_length must be 8 or 32, got {clip_length}")

    # Pick coarse (32-frame) or fine (8-frame) output path based on clip_length
    if dataset_name == "shanghaitech":
        print(f"Processing ShanghaiTech {split.upper()} Dataset (clip_length={clip_length})")
        root_dir = CONFIG.SHANGHAITECH_TRAIN if split == "train" else CONFIG.SHANGHAITECH_TEST
        if clip_length == 32:
            output_path = CONFIG.SHANGHAITECH_VISUAL_TRAIN_EMBEDDINGS_PATH if split == "train" else CONFIG.SHANGHAITECH_VISUAL_TEST_EMBEDDINGS_PATH
        else:
            output_path = CONFIG.SHANGHAITECH_VISUAL_TRAIN_8F_EMBEDDINGS_PATH if split == "train" else CONFIG.SHANGHAITECH_VISUAL_TEST_8F_EMBEDDINGS_PATH
        dataset_class = ShanghaiTechDataset
    elif dataset_name == "ucsdped2":
        print(f"Processing UCSD Ped2 {split.upper()} Dataset (clip_length={clip_length})")
        root_dir = CONFIG.UCSD_PED2_TRAIN if split == "train" else CONFIG.UCSD_PED2_TEST
        if clip_length == 32:
            output_path = CONFIG.UCSD_PED2_VISUAL_TRAIN_EMBEDDINGS_PATH if split == "train" else CONFIG.UCSD_PED2_VISUAL_TEST_EMBEDDINGS_PATH
        else:
            output_path = CONFIG.UCSD_PED2_VISUAL_TRAIN_8F_EMBEDDINGS_PATH if split == "train" else CONFIG.UCSD_PED2_VISUAL_TEST_8F_EMBEDDINGS_PATH
        dataset_class = UCSDped2Dataset
    elif dataset_name == "cuhkavenue":
        print(f"Processing CUHK Avenue {split.upper()} Dataset (clip_length={clip_length})")
        root_dir = CONFIG.CUHK_AVENUE_TRAIN if split == "train" else CONFIG.CUHK_AVENUE_TEST
        if clip_length == 32:
            output_path = CONFIG.CUHK_AVENUE_VISUAL_TRAIN_EMBEDDINGS_PATH if split == "train" else CONFIG.CUHK_AVENUE_VISUAL_TEST_EMBEDDINGS_PATH
        else:
            output_path = CONFIG.CUHK_AVENUE_VISUAL_TRAIN_8F_EMBEDDINGS_PATH if split == "train" else CONFIG.CUHK_AVENUE_VISUAL_TEST_8F_EMBEDDINGS_PATH
        dataset_class = CUHKAvenueDataset
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
        
    print("=" * 60)
    print("InternVL3.5 Visual Feature Extraction")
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
    
    # 1. Load Dataset
    print("\n[1/4] Loading Dataset...")
    
    dataset = dataset_class(
        root_dir=root_dir,
        split=split,
        load_labels=False,
        clip_length=clip_length,
        stride=clip_length,
    )
    num_videos = len(dataset)
    print(f"[OK] Dataset loaded ({num_videos} videos)")
    
    # 2. Initialize extractors (load once, reuse for all videos)
    print("\n[2/4] Loading Feature Extractor(s)...")
    
    if use_dual_gpu:
        print("Loading model on GPU 0...")
        extractor_gpu0 = InternVL3_5VisualFeatureExtractor(device="cuda:0")
        print("Loading model on GPU 1...")
        extractor_gpu1 = InternVL3_5VisualFeatureExtractor(device="cuda:1")
        extractors = (extractor_gpu0, extractor_gpu1)
        print("[OK] Both extractors loaded")
    else:
        extractor = InternVL3_5VisualFeatureExtractor()
        extractors = None
        print("[OK] Extractor loaded")
    
    # 3. Extract Features for ALL videos
    print("\n[3/4] Extracting Visual Features...")
    
    all_data = []  # List of dicts for DataFrame
    total_clips = 0
    start_time = time.time()
    
    for video_idx in tqdm(range(num_videos), desc="Processing videos"):
        clips, labels, metadata = dataset[video_idx]
        video_name = metadata['video_name']
        num_clips = clips.shape[0]
        
        # Extract embeddings for this video
        if use_dual_gpu:
            embeddings = extract_features_dual_gpu_with_extractors(
                clips=clips,
                extractors=extractors,
                aggregate="mean"
            )
        else:
            embeddings = extract_features_single_gpu(
                clips=clips,
                extractor=extractor,
                aggregate="mean"
            )
        
        # Store each clip's embedding with metadata
        for clip_idx in range(num_clips):
            all_data.append({
                'video_name': video_name,
                'clip_index': clip_idx,
                'embedding': embeddings[clip_idx].tolist()  # Convert to list for parquet
            })
        
        total_clips += num_clips
    
    elapsed_time = time.time() - start_time
    
    # 4. Create DataFrame and save to parquet
    print("\n[4/4] Saving to Parquet...")

    df = pd.DataFrame(all_data)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df.to_parquet(output_path, index=False)
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Total videos processed: {num_videos}")
    print(f"Total clips: {total_clips}")
    print(f"Embedding dimension: {len(all_data[0]['embedding'])}")
    print(f"Processing time: {elapsed_time:.2f} seconds ({elapsed_time/60:.1f} min)")
    print(f"Speed: {total_clips / elapsed_time:.2f} clips/second")
    print(f"Output saved to: {output_path}")
    print(f"DataFrame shape: {df.shape}")
    
    print("\n" + "=" * 60)
    print("Feature Extraction Complete!")
    print("=" * 60)
    
    return df


def extract_features_dual_gpu_with_extractors(
    clips: torch.Tensor,
    extractors: tuple,
    aggregate: str = "mean",
) -> np.ndarray:
    """
    Extract features using pre-loaded dual-GPU extractors.
    
    Args:
        clips: All clips tensor (num_clips, T, C, H, W)
        extractors: Tuple of (extractor_gpu0, extractor_gpu1)
        aggregate: Aggregation method for frame features
        
    Returns:
        Embeddings array (num_clips, hidden_size)
    """
    from concurrent.futures import ThreadPoolExecutor
    
    extractor_gpu0, extractor_gpu1 = extractors
    num_clips = clips.shape[0]
    
    # Split clip indices between two GPUs
    mid_point = num_clips // 2
    indices_gpu0 = list(range(0, mid_point))
    indices_gpu1 = list(range(mid_point, num_clips))
    
    # Process clips in parallel using threads
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_gpu0 = executor.submit(
            process_clips_on_device,
            extractor_gpu0,
            clips,
            indices_gpu0,
            aggregate,
            0
        )
        future_gpu1 = executor.submit(
            process_clips_on_device,
            extractor_gpu1,
            clips,
            indices_gpu1,
            aggregate,
            1
        )
        
        results_gpu0 = future_gpu0.result()
        results_gpu1 = future_gpu1.result()
    
    # Combine results and sort by original index
    all_results = results_gpu0 + results_gpu1
    all_results.sort(key=lambda x: x[0])
    
    embeddings = np.array([emb for _, emb in all_results])
    
    return embeddings


if __name__ == "__main__":
    df = main()

