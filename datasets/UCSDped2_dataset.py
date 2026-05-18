"""
UCSD Ped2 Dataset Preparation for Video Anomaly Detection

This module provides a PyTorch Dataset class for loading and preprocessing
the UCSD Ped2 dataset for use with InternVL3.5-8B model.
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
import cv2

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import CONFIG
from utils.video_utils import extract_frames_sliding_window, get_video_metadata


class UCSDped2Dataset(Dataset):
    """
    PyTorch Dataset for UCSD Ped2 video anomaly detection dataset.
    
    The UCSD Ped2 dataset structure is expected to be:
    root/
        Train/
            Train001/
                001.tif
                002.tif
                ...
            Train002/
                ...
        Test/
            Test001/
                001.tif
                002.tif
                ...
            Test001_gt/
                001.bmp (pixel level masks - not used for frame-level classification typically, but might be present)
                ...
            ...
    
    This class supports both training and testing splits. 
    UCSD Ped2 is usually provided as directories of frames (TIFF format).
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
        Initialize UCSD Ped2 dataset with sliding window frame extraction.

        Args:
            root_dir: Root directory of the dataset (Train or Test folder)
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
        self.include_remainder = include_remainder
        self.return_video_path = return_video_path
        
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset root directory not found: {self.root_dir}")
        
        # Find all video directories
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
        Scan directory for video directories (UCSD Ped2 is folders of frames).
        
        Returns:
            List of paths to video directories
        """
        video_paths = []
        
        # In UCSD Ped2, the root_dir (e.g. "Train" or "Test") contains subdirectories like "Train001", "Test001"
        if self.root_dir.exists():
            # Iterate over subdirectories
            for subdir in sorted(self.root_dir.iterdir()):
                if subdir.is_dir():
                    # Check if it looks like a video directory (e.g. contains .tif files)
                    # Exclude ground truth folders which usually end in _gt
                    if "_gt" in subdir.name:
                        continue
                        
                    tif_files = list(subdir.glob("*.tif"))
                    if len(tif_files) > 0:
                        video_paths.append(subdir)
        
        return video_paths
    
    def _load_labels(self):
        """
        Load anomaly labels for test set.
        
        For UCSD Ped2, frame-level labels are often needed.
        If pre-computed .npy labels exist (similar to ShanghaiTech structure), we load them.
        Otherwise, we might need to assume a different structure or users might need to generate them.
        
        For now, following ShanghaiTech pattern checking for 'test_frame_mask' directory or similar 
        in the parent of root_dir, or assuming labels are provided elsewhere.
        
        However, standard UCSD Ped2 download often comes with .m files or specific ground truth structure.
        To keep consistency with ShanghaiTech processing as requested:
        "inspect the shangaitech_dataset.py as I want the new ucsdped2 dataset to be processed in the same way"
        
        I will look for a `test_frame_mask` directory at the dataset root level (parent of Test/Train).
        """
        # Assuming structure:
        # UCSD_Ped2/
        #   Test/
        #   Train/
        #   test_frame_mask/  <-- Looking for this for consistency
        
        dataset_root = self.root_dir.parent
        label_dir = dataset_root / "test_frame_mask"
        
        if not label_dir.exists():
            print(f"Warning: Label directory not found at {label_dir}. Expecting .npy files for frame-level masks.")
            # Check if there's a ground truth folder inside root_dir (common in UCSD structure, e.g. Test/Test001_gt)
            # But converting pixel masks to frame labels on the fly is heavy. 
            # We'll just warn for now if the pre-processed .npy structure isn't there.
            return
        
        for video_path in self.video_paths:
            # video_name like "Test001"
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
                - clip_labels: Tensor of clip-level labels (if available)
                - metadata: Dictionary with video metadata
        """
        video_path = self.video_paths[idx]
        video_name = video_path.stem
        
        # Extract frames (UCSD Ped2 is always directory of frames)
        clips = self._load_clips_from_directory(video_path)
        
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
    
    def _load_clips_from_directory(self, frames_dir: Path) -> np.ndarray:
        """
        Load pre-extracted frames from a directory using sliding window.
        Adapted for UCSD Ped2 which uses .tif files.
        
        Args:
            frames_dir: Directory containing frame images
            
        Returns:
            Array of clips with shape (num_clips, clip_length, H, W, C)
        """
        # Get sorted list of frame files - UCSD Ped2 uses .tif
        frame_files = sorted(frames_dir.glob("*.tif"))
        
        if len(frame_files) == 0:
            # Fallback to other extensions just in case
            frame_files = sorted(frames_dir.glob("*.jpg")) + sorted(frames_dir.glob("*.png"))
        
        if len(frame_files) == 0:
            raise ValueError(f"No frames found in {frames_dir}")
        
        # Load all frames first
        all_frames = []
        for frame_file in frame_files:
            # cv2.imread handles tif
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
                while len(remainder_frames) < self.clip_length:
                    remainder_frames.append(remainder_frames[-1])
                clips.append(np.array(remainder_frames))

        return np.array(clips)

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
    Create a DataLoader for UCSD Ped2 dataset.
    """
    dataset = UCSDped2Dataset(root_dir=root_dir, split=split, **dataset_kwargs)
    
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
