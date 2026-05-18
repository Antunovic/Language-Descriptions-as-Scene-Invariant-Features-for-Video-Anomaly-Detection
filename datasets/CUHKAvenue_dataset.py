"""
CUHK Avenue Dataset Preparation for Video Anomaly Detection

This module provides a PyTorch Dataset class for loading and preprocessing
the CUHK Avenue dataset for use with InternVL3.5-8B model.
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
from typing import Optional, Tuple, List, Dict, Any

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import CONFIG
from utils.video_utils import extract_frames_sliding_window, get_video_metadata


class CUHKAvenueDataset(Dataset):
    """
    PyTorch Dataset for CUHK Avenue video anomaly detection dataset.
    
    The CUHK Avenue dataset structure is expected to be:
    root/
        training_videos/
            01.avi
            02.avi
            ...
        testing_videos/
            01.avi
            02.avi
            ...
    
    This class supports both training and testing splits.
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = "test",
        clip_length: Optional[int] = None,
        stride: Optional[int] = None,
        transform: Optional[callable] = None,
        load_labels: bool = True,
        return_video_path: bool = True,
        include_remainder: bool = False,
    ):
        """
        Initialize CUHK Avenue dataset with sliding window frame extraction.

        Args:
            root_dir: Root directory of the dataset (training_videos or testing_videos folder)
            split: Dataset split ('train' or 'test')
            clip_length: Number of consecutive frames per clip. If None, use CONFIG.CLIP_LENGTH
            stride: Stride between clips. If None, use CONFIG.STRIDE
            transform: Optional transform to apply to frames
            load_labels: Whether to load anomaly labels (only available for test set)
            return_video_path: Whether to return video path in __getitem__
            include_remainder: If True, add one extra clip for leftover frames
        """
        self.root_dir = Path(root_dir)
        self.split = split.lower()
        self.clip_length = clip_length or CONFIG.CLIP_LENGTH
        self.stride = stride or CONFIG.STRIDE
        self.transform = transform
        self.load_labels = load_labels
        self.return_video_path = return_video_path
        self.include_remainder = include_remainder
        
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset root directory not found: {self.root_dir}")
        
        # Find all videos
        self.video_paths = self._get_video_paths()
        
        if len(self.video_paths) == 0:
            raise ValueError(f"No videos found in {self.root_dir}")
        
        print(f"Loaded {len(self.video_paths)} videos from {self.split} split")
        print(f"Using sliding window: clip_length={self.clip_length}, stride={self.stride}")
        
        # Load labels if requested (only for test set)
        self.labels = {}
        if self.load_labels and self.split == "test":
            self._load_labels()
    
    def _get_video_paths(self) -> List[Path]:
        """
        Scan directory for video files.
        
        Returns:
            List of paths to videos
        """
        video_paths = []
        
        if self.root_dir.exists():
            # Look for common video formats found in CUHK Avenue (usually .avi)
            for ext in ['*.avi', '*.mp4', '*.mov', '*.mkv']:
                video_paths.extend(sorted(self.root_dir.glob(ext)))
        
        return video_paths
    
    def _load_labels(self):
        """
        Load anomaly labels for test set.
        
        CUHK Avenue ground truth is often provided as .mat files or specific format.
        Assuming pre-processed .npy files exist in a 'test_label' or similar directory 
        similar to ShanghaiTech structure for consistency.
        
        If not found, we skip label loading with a warning.
        """
        # Attempt to find labels in probable locations relative to data root
        # Usually dataset structure: 
        # CUHK_Avenue/
        #   training_videos/
        #   testing_videos/
        #   testing_label_mask/ or similar
        
        parent_dir = self.root_dir.parent
        possible_label_dirs = [
            parent_dir / "testing_label_mask",
            parent_dir / "test_frame_mask",
            parent_dir / "ground_truth_demo/testing_label_mask"
        ]
        
        label_dir = None
        for d in possible_label_dirs:
            if d.exists():
                label_dir = d
                break
        
        if label_dir is None:
            print(f"Warning: No label directory found. Expecting .npy files for frame-level masks.")
            return
        
        for video_path in self.video_paths:
            # video_name like "01" (from 01.avi)
            video_name = video_path.stem
            
            # Label files might be named like "01_label.npy" or just "01.npy"
            label_path = label_dir / f"{video_name}.npy"
            if not label_path.exists():
                label_path = label_dir / f"{video_name}_label.npy"
            
            if label_path.exists():
                try:
                    labels = np.load(str(label_path))
                    self.labels[video_name] = labels
                except Exception as e:
                    print(f"Warning: Failed to load labels for {video_name}: {e}")
            else:
                pass 
                # print(f"Warning: No labels found for {video_name}")
    
    def __len__(self) -> int:
        """Return the number of videos in the dataset."""
        return len(self.video_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        """
        Get a video sample using sliding window extraction.
        
        Args:
            idx: Index of video to retrieve
            
        Returns:
            Tuple containing:
                - clips: Tensor of shape (num_clips, clip_length, C, H, W)
                - clip_labels: Tensor of clip-level labels (if available)
                - metadata: Dictionary with video metadata
        """
        video_path = self.video_paths[idx]
        video_name = video_path.stem
        
        # Extract frames using sliding window (reusing utility for video files)
        clips = self._extract_clips_from_video(video_path)
        
        # Apply transform if provided
        if self.transform:
            transformed_clips = []
            for clip in clips:
                transformed_clips.append(self.transform(clip))
            clips = np.array(transformed_clips)
        
        num_clips = clips.shape[0]
        
        # Get labels if available
        clip_labels = None
        if self.load_labels and video_name in self.labels:
            frame_labels = self.labels[video_name]
            total_frames = len(frame_labels)
            
            # Extract frame-level labels for each clip
            clip_labels_list = []
            for i in range(num_clips):
                start_idx = i * self.stride
                end_idx = start_idx + self.clip_length
                
                # Get frame labels for this clip
                if end_idx <= total_frames:
                    clip_frame_labels = frame_labels[start_idx:end_idx]
                else:
                    # Handle last clip - pad with zeros
                    clip_frame_labels = frame_labels[start_idx:total_frames]
                    padding_needed = self.clip_length - len(clip_frame_labels)
                    clip_frame_labels = np.concatenate([
                        clip_frame_labels, 
                        np.zeros(padding_needed, dtype=frame_labels.dtype)
                    ])
                
                clip_labels_list.append(clip_frame_labels)
            
            clip_labels = torch.tensor(np.array(clip_labels_list), dtype=torch.long)
        
        # Prepare metadata
        metadata = {
            'video_name': video_name,
            'num_clips': num_clips,
            'clip_length': self.clip_length,
            'stride': self.stride,
            'original_path': str(video_path),
        }
        
        if self.return_video_path:
            metadata['video_path'] = video_path
        
        # Convert clips: (num_clips, clip_length, H, W, C) -> (num_clips, clip_length, C, H, W)
        if isinstance(clips, np.ndarray):
            clips = torch.from_numpy(clips).float()
            if clips.dim() == 5 and clips.shape[-1] == 3:
                clips = clips.permute(0, 1, 4, 2, 3)
        
        return clips, clip_labels, metadata
    
    def _extract_clips_from_video(self, video_path: Path) -> np.ndarray:
        """
        Extract clips from a video file using sliding window.
        """
        clips = extract_frames_sliding_window(
            video_path=video_path,
            clip_length=self.clip_length,
            stride=self.stride,
            include_remainder=self.include_remainder,
        )
        return clips
    
    def get_video_info(self, idx: int) -> Dict[str, Any]:
        """
        Get metadata about a specific video.
        """
        video_path = self.video_paths[idx]
        
        info = {
            'index': idx,
            'path': str(video_path),
            'name': video_path.stem,
            'split': self.split,
        }
        
        # Add video metadata
        try:
            metadata = get_video_metadata(video_path)
            info.update(metadata)
        except Exception as e:
            print(f"Warning: Failed to get metadata for {video_path}: {e}")
        
        # Add label info if available
        if video_path.stem in self.labels:
            labels = self.labels[video_path.stem]
            info['has_labels'] = True
            info['num_anomalous_frames'] = int(labels.sum())
            info['total_frames'] = len(labels)
            info['anomaly_ratio'] = float(labels.sum() / len(labels))
        else:
            info['has_labels'] = False
        
        return info
    
    def get_all_video_names(self) -> List[str]:
        """Get list of all video names in the dataset."""
        return [p.stem for p in self.video_paths]


def video_collate_fn(batch):
    """
    Custom collate function for video DataLoader.
    """
    # batch is a list with one item: (clips, labels, metadata)
    clips, labels, metadata = batch[0]
    return clips, labels, metadata


def create_dataloader(
    root_dir: str,
    split: str = "test",
    batch_size: int = 1,
    num_workers: int = 0,
    shuffle: bool = False,
    prefetch_factor: int = 2,
    pin_memory: bool = True,
    use_custom_collate: bool = True,
    **dataset_kwargs
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for ShanghaiTech dataset.
    """
    dataset = CUHKAvenueDataset(root_dir=root_dir, split=split, **dataset_kwargs)
    
    # Configure collate function
    collate_fn = video_collate_fn if use_custom_collate and batch_size == 1 else None
    
    # Configure DataLoader kwargs
    loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'collate_fn': collate_fn,
        'pin_memory': pin_memory if num_workers > 0 else False,
    }
    
    # Only add prefetch_factor if using workers
    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = prefetch_factor
    
    dataloader = torch.utils.data.DataLoader(dataset, **loader_kwargs)
    
    return dataloader
