"""
Video Processing Utilities for Video Anomaly Detection

This module provides utilities for video frame extraction using sliding window approach.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Union


def extract_frames_sliding_window(
    video_path: Union[str, Path],
    clip_length: int = 16,
    stride: int = 16,
    include_remainder: bool = False,
) -> np.ndarray:
    """
    Extract frames using sliding window approach.
    
    This function divides a video into non-overlapping or overlapping clips
    of consecutive frames, preserving temporal information.
    
    Args:
        video_path: Path to video file
        clip_length: Number of consecutive frames per clip (default: 16)
        stride: Stride between clips (default: 16, non-overlapping)
        include_remainder: If True, add one extra clip for leftover frames
            that don't fill a complete clip. The remainder is padded to
            clip_length by repeating the last frame. The padded frames
            should be discarded during evaluation (handled by validator).

    Returns:
        Array of clips with shape (num_clips, clip_length, H, W, C)
        For a video with 64 frames and clip_length=16, stride=16:
        returns shape (4, 16, H, W, C)
        
    Example:
        >>> clips = extract_frames_sliding_window("video.mp4", clip_length=16, stride=16)
        >>> print(clips.shape)  # (4, 16, 480, 640, 3) for a 64-frame video
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        raise ValueError(f"Video has no frames: {video_path}")
    
    # Read all frames first
    all_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        all_frames.append(frame_rgb)
    
    cap.release()
    
    if len(all_frames) == 0:
        raise ValueError(f"No frames extracted from video: {video_path}")
    
    # Handle videos shorter than clip_length by padding
    if len(all_frames) < clip_length:
        # Pad with last frame
        padding_needed = clip_length - len(all_frames)
        last_frame = all_frames[-1]
        all_frames.extend([last_frame] * padding_needed)
    
    # Calculate number of clips
    num_clips = (len(all_frames) - clip_length) // stride + 1
    
    if num_clips <= 0:
        num_clips = 1
    
    # Extract clips
    clips = []
    for i in range(num_clips):
        start_idx = i * stride
        end_idx = start_idx + clip_length
        
        # Ensure we don't go beyond available frames
        if end_idx > len(all_frames):
            # For the last clip, take the last clip_length frames
            clip_frames = all_frames[-clip_length:]
        else:
            clip_frames = all_frames[start_idx:end_idx]
        
        clips.append(np.array(clip_frames))

    # Add remainder clip if there are leftover frames
    if include_remainder:
        last_clip_end = num_clips * stride
        if last_clip_end < len(all_frames):
            remainder_frames = all_frames[last_clip_end:]
            # Pad to clip_length by repeating the last frame
            while len(remainder_frames) < clip_length:
                remainder_frames.append(remainder_frames[-1])
            clips.append(np.array(remainder_frames))

    return np.array(clips)


def get_video_metadata(video_path: Union[str, Path]) -> dict:
    """
    Extract metadata from a video file.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary containing video metadata:
            - 'width': Frame width in pixels
            - 'height': Frame height in pixels
            - 'fps': Frames per second
            - 'total_frames': Total number of frames
            - 'duration': Duration in seconds
            - 'codec': Video codec (fourcc code)
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    
    metadata = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'codec': int(cap.get(cv2.CAP_PROP_FOURCC)),
    }
    
    # Calculate duration
    if metadata['fps'] > 0:
        metadata['duration'] = metadata['total_frames'] / metadata['fps']
    else:
        metadata['duration'] = 0
    
    cap.release()
    
    return metadata


if __name__ == "__main__":
    print("Video Processing Utilities")
    print("=" * 50)
    print("Available functions:")
    print("- extract_frames_sliding_window()")
    print("- get_video_metadata()")
