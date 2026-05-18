"""
Qwen3-Embedding-8B Model for generating sentence embeddings
"""

import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

import torch
import torch.nn.functional as F
from torch import Tensor
from typing import List, Optional, Union
import numpy as np


class Qwen3EmbeddingModel:
    """
    A wrapper class for generating sentence embeddings using Qwen3-Embedding-8B.
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-8B",
        device: str = "cuda",
        use_flash_attention: bool = True,
        embedding_dim: Optional[int] = None,  # None = use full 4096
        max_length: int = 8192,
    ):
        """
        Initialize the embedding model.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to load model on ('cuda' or 'cpu')
            use_flash_attention: Whether to use Flash Attention 2 for efficiency
            embedding_dim: Output embedding dimension (32-4096, None for full 4096)
            max_length: Maximum token length for input texts
        """
        self.model_name = model_name
        self.device = device
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.use_flash_attention = use_flash_attention
        
        self.model = None
        self.tokenizer = None
        
    def load_model(self):
        """Load the model and tokenizer."""
        from transformers import AutoTokenizer, AutoModel
        
        print(f"Loading Qwen3-Embedding-8B model...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            padding_side='left',
            trust_remote_code=True
        )
        
        self.model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True
        ).to(self.device)
            
        self.model.eval()
        print(f"Model loaded successfully on {self.device}")
        
    def _last_token_pool(
        self,
        last_hidden_states: Tensor,
        attention_mask: Tensor
    ) -> Tensor:
        """
        Pool embeddings using the last token strategy (recommended for Qwen3-Embedding).
        """
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device),
                sequence_lengths
            ]
    
    @torch.no_grad()
    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        batch_size: int = 8,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Encode text(s) into embeddings.
        
        Args:
            texts: Single text or list of texts to encode
            normalize: Whether to L2-normalize embeddings (recommended for cosine similarity)
            batch_size: Batch size for processing multiple texts
            show_progress: Whether to show progress bar
            
        Returns:
            numpy array of embeddings with shape (n_texts, embedding_dim)
        """
        if self.model is None:
            self.load_model()
            
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
            
        all_embeddings = []
        
        # Process in batches
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Encoding texts")
            
        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            batch_dict = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            batch_dict = {k: v.to(self.device) for k, v in batch_dict.items()}
            
            # Forward pass
            outputs = self.model(**batch_dict)
            
            # Pool embeddings using last token
            embeddings = self._last_token_pool(
                outputs.last_hidden_state,
                batch_dict['attention_mask']
            )
            
            # Normalize if requested
            if normalize:
                embeddings = F.normalize(embeddings, p=2, dim=1)
                
            # Truncate to desired dimension if specified
            if self.embedding_dim is not None:
                embeddings = embeddings[:, :self.embedding_dim]
                
            all_embeddings.append(embeddings.cpu())
            
        # Concatenate all batches
        all_embeddings = torch.cat(all_embeddings, dim=0)
        
        return all_embeddings.numpy()
