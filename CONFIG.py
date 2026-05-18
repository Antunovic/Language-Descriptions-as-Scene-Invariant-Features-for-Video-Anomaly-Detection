"""
Configuration file for Zero-Shot Video Anomaly Detection
"""

# ============================================================================
# DATASET PATHS
# ============================================================================

# ShanghaiTech Dataset
SHANGHAITECH_ROOT = r"D:\Istrazivanje\anomaly_detection\SST2026\shanghaitech"
SHANGHAITECH_TRAIN = r"D:\Istrazivanje\anomaly_detection\SST2026\shanghaitech\training"
SHANGHAITECH_TEST = r"D:\Istrazivanje\anomaly_detection\SST2026\shanghaitech\testing"

# UCSD Ped2 Dataset
UCSD_PED2_ROOT = r"D:\Istrazivanje\anomaly_detection\SST2026\UCSDped2"
UCSD_PED2_TRAIN = r"D:\Istrazivanje\anomaly_detection\SST2026\UCSDped2\Train"
UCSD_PED2_TEST = r"D:\Istrazivanje\anomaly_detection\SST2026\UCSDped2\Test"

# CUHK Avenue Dataset
CUHK_AVENUE_ROOT = r"D:\Istrazivanje\anomaly_detection\SST2026\CUHK_Avenue"
CUHK_AVENUE_TRAIN = r"D:\Istrazivanje\anomaly_detection\SST2026\CUHK_Avenue\training_videos"
CUHK_AVENUE_TEST = r"D:\Istrazivanje\anomaly_detection\SST2026\CUHK_Avenue\testing_videos"

# ============================================================================
# OUTPUT DIRECTORIES
# ============================================================================

CHECKPOINT_DIR = "./checkpoints"
RESULTS_DIR = "./results"
LOGS_DIR = "./logs"

# Embedding Output Paths
# Visual embeddings: visual_32 = 32-frame coarse clips, visual_8 = 8-frame fine clips
# Textual embeddings: textual_prompt2 = 32-frame coarse clips, textual_prompt_2_8_frames = 8-frame fine clips
# Both modalities now support two-stage scoring (coarse 32-frame + fine 8-frame).

# --- ShanghaiTech ---
SHANGHAITECH_VISUAL_TEST_EMBEDDINGS_PATH = "./embeddings/shangaitech/visual_32/shanghaitech_visual_test_embeddings.parquet"
SHANGHAITECH_VISUAL_TRAIN_EMBEDDINGS_PATH = "./embeddings/shangaitech/visual_32/shanghaitech_visual_train_embeddings.parquet"
SHANGHAITECH_VISUAL_TEST_8F_EMBEDDINGS_PATH = "./embeddings/shangaitech/visual_8/shanghaitech_visual_test_embeddings.parquet"
SHANGHAITECH_VISUAL_TRAIN_8F_EMBEDDINGS_PATH = "./embeddings/shangaitech/visual_8/shanghaitech_visual_train_embeddings.parquet"
SHANGHAITECH_TEXTUAL_TEST_EMBEDDINGS_PATH = "./embeddings/shangaitech/textual_prompt2/shanghaitech_textual_test_embeddings.parquet"
SHANGHAITECH_TEXTUAL_TRAIN_EMBEDDINGS_PATH = "./embeddings/shangaitech/textual_prompt2/shanghaitech_textual_train_embeddings.parquet"
SHANGHAITECH_TEXTUAL_TEST_8F_EMBEDDINGS_PATH = "./embeddings/shangaitech/textual_prompt_2_8_frames/shanghaitech_textual_test_embeddings.parquet"

# --- UCSD Ped2 ---
UCSD_PED2_VISUAL_TEST_EMBEDDINGS_PATH = "./embeddings/ucsdped2/visual_32/ucsd_ped2_visual_test_embeddings.parquet"
UCSD_PED2_VISUAL_TRAIN_EMBEDDINGS_PATH = "./embeddings/ucsdped2/visual_32/ucsd_ped2_visual_train_embeddings.parquet"
UCSD_PED2_VISUAL_TEST_8F_EMBEDDINGS_PATH = "./embeddings/ucsdped2/visual_8/ucsd_ped2_visual_test_embeddings.parquet"
UCSD_PED2_VISUAL_TRAIN_8F_EMBEDDINGS_PATH = "./embeddings/ucsdped2/visual_8/ucsd_ped2_visual_train_embeddings.parquet"
UCSD_PED2_TEXTUAL_TEST_EMBEDDINGS_PATH = "./embeddings/ucsdped2/textual_prompt2/ucsd_ped2_textual_test_embeddings.parquet"
UCSD_PED2_TEXTUAL_TRAIN_EMBEDDINGS_PATH = "./embeddings/ucsdped2/textual_prompt2/ucsd_ped2_textual_train_embeddings.parquet"
UCSD_PED2_TEXTUAL_TEST_8F_EMBEDDINGS_PATH = "./embeddings/ucsdped2/textual_prompt_2_8_frames/ucsd_ped2_textual_test_embeddings.parquet"

# --- CUHK Avenue ---
CUHK_AVENUE_VISUAL_TEST_EMBEDDINGS_PATH = "./embeddings/cuhkavenue/visual_32/cuhk_avenue_visual_test_embeddings.parquet"
CUHK_AVENUE_VISUAL_TRAIN_EMBEDDINGS_PATH = "./embeddings/cuhkavenue/visual_32/cuhk_avenue_visual_train_embeddings.parquet"
CUHK_AVENUE_VISUAL_TEST_8F_EMBEDDINGS_PATH = "./embeddings/cuhkavenue/visual_8/cuhk_avenue_visual_test_embeddings.parquet"
CUHK_AVENUE_VISUAL_TRAIN_8F_EMBEDDINGS_PATH = "./embeddings/cuhkavenue/visual_8/cuhk_avenue_visual_train_embeddings.parquet"
CUHK_AVENUE_TEXTUAL_TEST_EMBEDDINGS_PATH = "./embeddings/cuhkavenue/textual_prompt2/cuhk_avenue_textual_test_embeddings.parquet"
CUHK_AVENUE_TEXTUAL_TRAIN_EMBEDDINGS_PATH = "./embeddings/cuhkavenue/textual_prompt2/cuhk_avenue_textual_train_embeddings.parquet"
CUHK_AVENUE_TEXTUAL_TEST_8F_EMBEDDINGS_PATH = "./embeddings/cuhkavenue/textual_prompt_2_8_frames/cuhk_avenue_textual_test_embeddings.parquet"

# ============================================================================
# MODEL PARAMETERS
# ============================================================================

MODEL_NAME = "zero_shot_vad"
DEVICE = "cuda"  # or "cpu"

# InternVL3.5-8B Configuration
INTERN_VL3_5_MODEL_NAME = "OpenGVLab/InternVL3_5-4B"
INTERN_VL3_5_DEVICE = "cuda"  
INTERN_VL3_5_LOAD_IN_8BIT = False  
INTERN_VL3_5_LOAD_IN_4BIT = False  

# Qwen3-Embedding-8B Configuration (for sentence embeddings)
QWEN3_EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
QWEN3_EMBEDDING_DEVICE = "cuda"
QWEN3_EMBEDDING_DIM = None  # None = full 4096 dimensions, or set 128/256/512/1024/2048
QWEN3_EMBEDDING_MAX_LENGTH = 8192  # Maximum token length for captions
QWEN3_USE_FLASH_ATTENTION = True  # Set False if flash_attn not installed

# Anomaly Detection Parameters
ANOMALY_SCORE_THRESHOLD = 0.3  # Threshold for classifying as anomaly (0-1)
ANOMALY_SCORING_METHOD = "min_distance"  # Options: 'min_distance', 'avg_distance', 'knn'  

# Sliding Window Parameters
CLIP_LENGTH = 32  # Number of consecutive frames per clip
STRIDE = 128  # Stride between clips (32 = non-overlapping)


# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================

BATCH_SIZE = 4
NUM_EPOCHS = 50
LEARNING_RATE = 0.001

# ============================================================================
# INFERENCE PARAMETERS
# ============================================================================

THRESHOLD = 0.5
SAVE_VISUALIZATIONS = True
