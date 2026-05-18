# Language Descriptions as Scene-Invariant Features for Video Anomaly Detection

## Overview
This repository contains the implementation of a zero-shot anomaly detection method for video analysis using chain-of-thought reasoning.

## Project Structure
```

├── models/         # Model implementations
├── utils/          # Utility functions
├── experiments/    # Experimental scripts
└── README.md       # This file
```

## Setup

### Requirements
- Python 3.8+
- PyTorch
- Other dependencies (to be specified)

### Installation
```bash
# Clone the repository
git clone <your-repo-url>
cd "Zero-Shot Video Anomaly Detection via Chain-of-Thought Reasoning"

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Quick Start with InternVL3.5-8B

Run the demo script to test the setup:

```bash
python demo_internvl3_5.py
```

This will:
1. Load the InternVL3.5-8B vision-language model
2. Load the ShanghaiTech dataset
3. Generate captions for sample videos
4. Perform anomaly detection using VQA

### Using the Model

```python
from internvl3_5_model import InternVL3_5Model
from datasets import ShanghaiTechDataset
import CONFIG

# Load model
model = InternVL3_5Model()

# Load dataset
dataset = ShanghaiTechDataset(
    root_dir=CONFIG.SHANGHAITECH_TEST,
    split="test",
    load_labels=True
)

# Get a video sample
frames, labels, metadata = dataset[0]

# Convert frames for model input
frames_np = frames.permute(0, 2, 3, 1).numpy().astype('uint8')

# Generate caption
caption = model.generate_caption(frames_np)

# Detect anomalies
result = model.detect_anomaly(frames_np)
print(f"Anomaly detected: {result['is_anomalous']}")
print(f"Response: {result['response']}")
```

### Configuration

Edit `CONFIG.py` to adjust:
- Dataset paths
- Model settings (quantization, device)
- Frame sampling parameters
- VQA prompts for anomaly detection

### Supported Datasets

- **ShanghaiTech**: Configure paths in `CONFIG.SHANGHAITECH_*`
- **UCSD Ped2**: Configure paths in `CONFIG.UCSD_PED2_*`
- **CUHK Avenue**: Configure paths in `CONFIG.CUHK_AVENUE_*`

## License
(To be specified)

## Citation
(To be specified)
