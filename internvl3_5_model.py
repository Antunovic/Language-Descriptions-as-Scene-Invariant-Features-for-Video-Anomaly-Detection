"""
InternVL3.5-8B Model Wrapper for Video Anomaly Detection

This module provides a wrapper class for the InternVL3.5-8B vision-language model
to support video captioning and visual question answering tasks for anomaly detection.
"""

import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import numpy as np
from typing import List, Union, Optional, Dict, Any
import CONFIG


class InternVL3_5Model:
    """
    Wrapper class for InternVL3.5-8B model for video understanding tasks.
    
    This class handles model loading, frame processing, caption generation,
    and visual question answering for video anomaly detection.
    """
    
    def __init__(
        self,
        model_name: str = None,
        device: str = None,
        load_in_8bit: bool = None,
        load_in_4bit: bool = None,
    ):
        """
        Initialize the InternVL3.5 model.
        
        Args:
            model_name: HuggingFace model identifier. Defaults to CONFIG.INTERN_VL3_5_MODEL_NAME
            device: Device to load model on ('cuda' or 'cpu'). Defaults to CONFIG.INTERN_VL3_5_DEVICE
            load_in_8bit: Whether to load model in 8-bit mode for memory savings
            load_in_4bit: Whether to load model in 4-bit mode for maximum memory savings
        """
        self.model_name = model_name or CONFIG.INTERN_VL3_5_MODEL_NAME
        self.device = device or CONFIG.INTERN_VL3_5_DEVICE
        self.load_in_8bit = load_in_8bit if load_in_8bit is not None else CONFIG.INTERN_VL3_5_LOAD_IN_8BIT
        self.load_in_4bit = load_in_4bit if load_in_4bit is not None else CONFIG.INTERN_VL3_5_LOAD_IN_4BIT
        
        self.model = None
        self.tokenizer = None
        
        print(f"Initializing InternVL3.5 model: {self.model_name}")
        self.load_model()
    
    def load_model(self):
        """
        Load the InternVL3.5 model and tokenizer from HuggingFace.
        
        Supports optional 8-bit or 4-bit quantization for memory efficiency.
        """
        print(f"Loading model on device: {self.device}")
        
        # Suppress FlashAttention2 warning
        import warnings
        warnings.filterwarnings("ignore", message=".*FlashAttention.*")
        
        # Prepare loading kwargs
        model_kwargs = {
            "trust_remote_code": True,
            "dtype": torch.bfloat16,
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
        # Don't use device_map="auto" for full precision to avoid multi-GPU issues
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        # Load model (suppress FlashAttention message)
        print("Loading model (this may take a few minutes)...")
        import sys
        import io
        
        # Temporarily suppress stdout to hide "FlashAttention2 is not installed" message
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
        print("Model loaded successfully!")
    
    def preprocess_frames(
        self,
        frames: Union[List[np.ndarray], List[Image.Image], np.ndarray]
    ) -> List[Image.Image]:
        """
        Preprocess video frames for model input.
        
        Args:
            frames: List of frames as numpy arrays or PIL Images, or a single numpy array
            
        Returns:
            List of PIL Image objects ready for model input
        """
        processed_frames = []
        
        # Handle single numpy array (batch of frames)
        if isinstance(frames, np.ndarray):
            if len(frames.shape) == 4:  # (N, H, W, C)
                frames = [frames[i] for i in range(frames.shape[0])]
            else:
                frames = [frames]
        
        for frame in frames:
            if isinstance(frame, np.ndarray):
                # Convert numpy array to PIL Image
                # Handle different channel orders
                if frame.shape[-1] == 3:  # (H, W, C)
                    pil_frame = Image.fromarray(frame.astype('uint8'), 'RGB')
                elif len(frame.shape) == 2:  # (H, W) grayscale
                    pil_frame = Image.fromarray(frame.astype('uint8'), 'L').convert('RGB')
                else:
                    raise ValueError(f"Unexpected frame shape: {frame.shape}")
            elif isinstance(frame, Image.Image):
                pil_frame = frame.convert('RGB')
            else:
                raise TypeError(f"Unsupported frame type: {type(frame)}")
            
            processed_frames.append(pil_frame)
        
        return processed_frames
    
    def generate_caption(
        self,
        frames: Union[List[np.ndarray], List[Image.Image], np.ndarray],
        prompt: str = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        max_num: int = 12,
    ) -> str:
        """
        Generate a caption for video frames.
        
        Args:
            frames: Video frames (list of numpy arrays or PIL Images)
            prompt: Custom prompt for captioning
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature for generation
            
        Returns:
            Generated caption as string
        """
        if prompt is None:
            prompt = "Describe what is happening in this video clip. Is you see any unexpected events fo this walkway like riding a bycicle please emphasise that."
        
        # Preprocess frames - convert to PIL Images
        #List with 16 PIL images
        pil_frames = self.preprocess_frames(frames)
        
        # Process ALL frames for video understanding
        all_pixel_values = []
        all_pixel_values = []
        for frame in pil_frames:
            pv = self._load_image_from_pil(frame, max_num=max_num).to(torch.bfloat16)
            all_pixel_values.append(pv)
        
        # Concatenate all frames into single tensor
        pixel_values = torch.cat(all_pixel_values, dim=0)
        
        # Ensure pixel_values are on the same device as the model
        model_device = next(self.model.parameters()).device
        pixel_values = pixel_values.to(model_device)
        
        # Create num_patches_list for video input (one entry per frame)
        num_patches_list = [pv.shape[0] for pv in all_pixel_values]
        
        # Create video prompt with image tokens for each frame
        num_frames = len(pil_frames)
        video_prompt = "".join([f"Frame {i+1}: <image>\n" for i in range(num_frames)])
        video_prompt += prompt
        
        # Generate using the model's chat method
        generation_config = dict(
            max_new_tokens=max_new_tokens,
            do_sample=True if temperature > 0 else False,
            temperature=temperature if temperature > 0 else None,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        
        with torch.no_grad():
            response = self.model.chat(
                self.tokenizer,
                pixel_values,
                video_prompt,
                generation_config,
                num_patches_list=num_patches_list,
                history=None,
                return_history=False
            )
        
        return response
    
    def _load_image_from_pil(self, pil_image, input_size=448, max_num=12):
        """
        Preprocess PIL Image for InternVL3.5 model.
        Based on official InternVL3.5 preprocessing.
        """
        from torchvision import transforms
        from torchvision.transforms.functional import InterpolationMode
        
        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)
        
        def build_transform(input_size):
            MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
            transform = transforms.Compose([
                transforms.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
                transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=MEAN, std=STD)
            ])
            return transform
        
        def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
            orig_width, orig_height = image.size
            aspect_ratio = orig_width / orig_height
            
            target_ratios = set(
                (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                if i * j <= max_num and i * j >= min_num)
            target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
            
            # Find closest aspect ratio
            best_ratio = (1, 1)
            target_width = image_size
            target_height = image_size
            
            resized_img = image.resize((target_width, target_height))
            processed_images = [resized_img]
            
            if use_thumbnail and len(processed_images) != 1:
                thumbnail_img = image.resize((image_size, image_size))
                processed_images.append(thumbnail_img)
            
            return processed_images
        
        transform = build_transform(input_size=input_size)
        images = dynamic_preprocess(pil_image, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(img) for img in images]
        pixel_values = torch.stack(pixel_values)
        
        return pixel_values
    
    def visual_question_answering(
        self,
        frames: Union[List[np.ndarray], List[Image.Image], np.ndarray],
        question: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        """
        Perform visual question answering on video frames.
        
        Args:
            frames: Video frames (list of numpy arrays or PIL Images)
            question: Question to ask about the video
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature for generation
            
        Returns:
            Answer to the question as string
        """
        # VQA is essentially the same as captioning with a different prompt
        return self.generate_caption(
            frames=frames,
            prompt=question,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
    
    def batch_process_frames(
        self,
        frames_list: List[Union[List[np.ndarray], List[Image.Image]]],
        task: str = "caption",
        prompts: Optional[List[str]] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        max_num: int = 12,
    ) -> List[Union[str, Dict[str, Any]]]:
        """
        Process multiple videos/frame sequences in batch.
        
        Args:
            frames_list: List of frame sequences
            task: Task to perform ('caption', 'vqa')
            prompts: List of prompts (one per video). Required for 'vqa' task
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature for generation
            
        Returns:
            List of results (captions, VQA responses)
        """
        results = []
        
        for i, frames in enumerate(frames_list):
            prompt = prompts[i] if prompts else None
            
            if task == "caption":
                result = self.generate_caption(
                    frames=frames,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    max_num=max_num,
                )
            elif task == "vqa":
                if not prompts:
                    raise ValueError("Prompts required for VQA task")
                result = self.visual_question_answering(
                    frames=frames,
                    question=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
            else:
                raise ValueError(f"Unknown task: {task}")
            
            results.append(result)
        
        return results
