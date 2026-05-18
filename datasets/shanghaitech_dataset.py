"""
ShanghaiTech Dataset Preparation for Video Anomaly Detection

This module provides a PyTorch Dataset class for loading and preprocessing
the ShanghaiTech dataset for use with InternVL3.5-8B model.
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


class ShanghaiTechDataset(Dataset):
    """
    PyTorch Dataset for ShanghaiTech video anomaly detection dataset.
    
    The ShanghaiTech dataset structure is expected to be:
    root/
        training/
            videos/
                01_0001.avi
                01_0002.avi
                ...
        testing/
            frames/
                01_0001/
                    001.jpg
                    002.jpg
                    ...
                ...
            test_frame_mask/
                01_0001.npy (anomaly labels)
                ...
    
    This class supports both training and testing splits and can work with
    either video files or pre-extracted frames.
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
        Initialize ShanghaiTech dataset with sliding window frame extraction.

        Args:
            root_dir: Root directory of the dataset (training or testing folder)
            split: Dataset split ('train' or 'test')
            clip_length: Number of consecutive frames per clip. If None, use CONFIG.CLIP_LENGTH
            stride: Stride between clips. If None, use CONFIG.STRIDE
            transform: Optional transform to apply to frames
            load_labels: Whether to load anomaly labels (only available for test set)
            return_video_path: Whether to return video path in __getitem__
            include_remainder: If True, add one extra clip for leftover frames
                (padded to clip_length by repeating the last frame)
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
        
        # Find all videos/frame directories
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
        Scan directory for video files or frame directories.
        
        Returns:
            List of paths to videos or frame directories
        """
        video_paths = []
        
        # Check for video files
        video_dir = self.root_dir / "videos"
        if video_dir.exists():
            # Look for common video formats
            for ext in ['*.avi', '*.mp4', '*.mov', '*.mkv']:
                video_paths.extend(sorted(video_dir.glob(ext)))
        
        # Check for frame directories (pre-extracted frames)
        frames_dir = self.root_dir / "frames"
        if frames_dir.exists() and len(video_paths) == 0:
            # Each subdirectory is a video
            video_paths = sorted([d for d in frames_dir.iterdir() if d.is_dir()])
        
        # If neither found, check root directory directly
        if len(video_paths) == 0:
            for ext in ['*.avi', '*.mp4', '*.mov', '*.mkv']:
                video_paths.extend(sorted(self.root_dir.glob(ext)))
        
        return video_paths
    
    def _load_labels(self):
        """
        Load anomaly labels for test set.
        
        Labels are typically stored as .npy files with frame-level annotations
        (0 = normal, 1 = anomaly).
        """
        label_dir = self.root_dir / "test_frame_mask"
        
        if not label_dir.exists():
            print(f"Warning: Label directory not found at {label_dir}")
            return
        
        for video_path in self.video_paths:
            # Get corresponding label file
            video_name = video_path.stem
            label_path = label_dir / f"{video_name}.npy"
            
            if label_path.exists():
                try:
                    labels = np.load(str(label_path))
                    self.labels[video_name] = labels
                except Exception as e:
                    print(f"Warning: Failed to load labels for {video_name}: {e}")
            else:
                print(f"Warning: No labels found for {video_name}")
    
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
                  For a video with 64 frames: (4, 16, 3, H, W)
                - clip_labels: Tensor of clip-level labels (if available)
                  Each clip label is 1 if any frame in the clip is anomalous
                - metadata: Dictionary with video metadata
        """
        video_path = self.video_paths[idx]
        video_name = video_path.stem
        
        # Extract frames using sliding window
        if video_path.is_file():
            # Video file - extract clips
            clips = self._extract_clips_from_video(video_path)
        else:
            # Directory of frames - load them with sliding window
            clips = self._load_clips_from_directory(video_path)
        
        # Apply transform if provided
        if self.transform:
            # Transform each clip separately
            transformed_clips = []
            for clip in clips:
                transformed_clips.append(self.transform(clip))
            clips = np.array(transformed_clips)
        
        num_clips = clips.shape[0]
        
        # Get labels if available - keep frame-level labels for each clip
        clip_labels = None
        if self.load_labels and video_name in self.labels:
            frame_labels = self.labels[video_name]
            total_frames = len(frame_labels)
            
            # Extract frame-level labels for each clip
            # Output shape: (num_clips, clip_length)
            clip_labels_list = []
            for i in range(num_clips):
                start_idx = i * self.stride
                end_idx = start_idx + self.clip_length
                
                # Get frame labels for this clip
                if end_idx <= total_frames:
                    clip_frame_labels = frame_labels[start_idx:end_idx]
                else:
                    # Handle last clip - pad with zeros if needed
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
        
        # Convert clips to tensor: (num_clips, clip_length, H, W, C) -> (num_clips, clip_length, C, H, W)
        if isinstance(clips, np.ndarray):
            clips = torch.from_numpy(clips).float()
            if clips.dim() == 5 and clips.shape[-1] == 3:
                clips = clips.permute(0, 1, 4, 2, 3)  # (N, T, H, W, C) -> (N, T, C, H, W)
        
        # Always return 3 elements for consistency
        return clips, clip_labels, metadata
    
    def _extract_clips_from_video(self, video_path: Path) -> np.ndarray:
        """
        Extract clips from a video file using sliding window.

        Args:
            video_path: Path to video file

        Returns:
            Array of clips with shape (num_clips, clip_length, H, W, C)
        """
        clips = extract_frames_sliding_window(
            video_path=video_path,
            clip_length=self.clip_length,
            stride=self.stride,
            include_remainder=self.include_remainder,
        )
        return clips
    
    def _load_clips_from_directory(self, frames_dir: Path) -> np.ndarray:
        """
        Load pre-extracted frames from a directory using sliding window.
        
        Args:
            frames_dir: Directory containing frame images
            
        Returns:
            Array of clips with shape (num_clips, clip_length, H, W, C)
        """
        import cv2
        
        # Get sorted list of frame files
        frame_files = sorted(frames_dir.glob("*.jpg"))
        if len(frame_files) == 0:
            frame_files = sorted(frames_dir.glob("*.png"))
        
        if len(frame_files) == 0:
            raise ValueError(f"No frames found in {frames_dir}")
        
        # Load all frames first
        all_frames = []
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            if frame is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                all_frames.append(frame_rgb)
        
        if len(all_frames) == 0:
            raise ValueError(f"No valid frames found in {frames_dir}")
        
        # Handle videos shorter than clip_length by padding
        if len(all_frames) < self.clip_length:
            padding_needed = self.clip_length - len(all_frames)
            last_frame = all_frames[-1]
            all_frames.extend([last_frame] * padding_needed)
        
        # Calculate number of clips
        num_clips = (len(all_frames) - self.clip_length) // self.stride + 1
        
        if num_clips <= 0:
            num_clips = 1
        
        # Extract clips
        clips = []
        for i in range(num_clips):
            start_idx = i * self.stride
            end_idx = start_idx + self.clip_length
            
            if end_idx > len(all_frames):
                clip_frames = all_frames[-self.clip_length:]
            else:
                clip_frames = all_frames[start_idx:end_idx]
            
            clips.append(np.array(clip_frames))

        # Add remainder clip if there are leftover frames
        if self.include_remainder:
            last_clip_end = num_clips * self.stride
            if last_clip_end < len(all_frames):
                remainder_frames = all_frames[last_clip_end:]
                # Pad to clip_length by repeating the last frame
                while len(remainder_frames) < self.clip_length:
                    remainder_frames.append(remainder_frames[-1])
                clips.append(np.array(remainder_frames))

        return np.array(clips)
    
    def get_video_info(self, idx: int) -> Dict[str, Any]:
        """
        Get metadata about a specific video.
        
        Args:
            idx: Index of video
            
        Returns:
            Dictionary with video information
        """
        video_path = self.video_paths[idx]
        
        info = {
            'index': idx,
            'path': str(video_path),
            'name': video_path.stem,
            'split': self.split,
        }
        
        # Add video metadata if it's a video file
        if video_path.is_file() and video_path.suffix in ['.avi', '.mp4', '.mov', '.mkv']:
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
    
    def filter_by_anomaly(self, has_anomaly: bool = True) -> List[int]:
        """
        Get indices of videos with or without anomalies.
        
        Args:
            has_anomaly: If True, return videos with anomalies. If False, return normal videos.
            
        Returns:
            List of video indices
        """
        if not self.labels:
            raise ValueError("Labels not loaded. Set load_labels=True when creating dataset.")
        
        indices = []
        for idx, video_path in enumerate(self.video_paths):
            video_name = video_path.stem
            if video_name in self.labels:
                labels = self.labels[video_name]
                has_any_anomaly = labels.sum() > 0
                
                if has_anomaly and has_any_anomaly:
                    indices.append(idx)
                elif not has_anomaly and not has_any_anomaly:
                    indices.append(idx)
        
        return indices


def video_collate_fn(batch):
    """
    Custom collate function for video DataLoader.
    
    Since each video has different number of clips, we can't batch them together.
    This collate function handles batch_size=1 and returns unpacked items.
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
    
    Args:
        root_dir: Root directory of dataset
        split: Dataset split ('train' or 'test')
        batch_size: Batch size for DataLoader (use 1 for variable-length clips)
        num_workers: Number of worker processes for prefetching
        shuffle: Whether to shuffle data
        prefetch_factor: Number of batches to prefetch per worker
        pin_memory: Pin memory for faster GPU transfer
        use_custom_collate: Use custom collate function for single video processing
        **dataset_kwargs: Additional arguments for ShanghaiTechDataset
        
    Returns:
        DataLoader instance
    """
    dataset = ShanghaiTechDataset(root_dir=root_dir, split=split, **dataset_kwargs)
    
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


