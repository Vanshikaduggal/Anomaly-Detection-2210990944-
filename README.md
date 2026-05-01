# cDDPM + Mahalanobis Distance for MRI Artifact Detection

## Project Information

- **Name**: Vanshika
- **Roll Number**: 2210990944
- **Project Title**: Anomaly Detection
- **Team Details**: Individual
- **Current Status**: Research paper in submission progress

---

Implementation of the paper: **"Mahalanobis Distance for Unsupervised Brain MRI Anomaly Detection"** adapted for detecting image quality artifacts in brain MRI scans.

## Overview

This project uses conditional Denoising Diffusion Probabilistic Models (cDDPM) combined with Mahalanobis distance to detect image quality artifacts (blur, noise, motion) in brain MRI images. The approach is unsupervised - it learns from normal/clean images and identifies artifacts as anomalies.

## Methodology

### 1. Training Phase
- Train cDDPM on normal/clean MRI images
- The model learns to reconstruct healthy brain anatomy

### 2. Testing Phase
- Generate **pseudo-healthy distributions** by sampling multiple reconstructions from the cDDPM
- For each test image with artifacts, create N reconstructions with different noise samples

### 3. Anomaly Scoring
Three components are computed:

1. **SSIM (Structural Similarity)**: Compute pixel-wise SSIM between input and mean reconstruction
   - Formula: `Smean(x,μ) = 1 - SSIM(x,μ)`

2. **Mahalanobis Distance (MHD)**: Quantify how much each pixel deviates from the pseudo-healthy distribution
   - Diagonal covariance: `MHDdiag(x) = sqrt((x-μ)ᵀ Σ⁻¹_diag (x-μ))`
   - Full covariance: `MHDfull(x) = sqrt((x-μ)ᵀ Σ⁻¹_full (x-μ))`

3. **Final Anomaly Map**: Combine SSIM and MHD
   - Formula: `S = Smean · MHD`

## Dataset Structure

```
anomalib/
├── GAN-Training Images/           # Normal training images
├── kaggle_mri_dataset_brain/
│   ├── BT-MRI Dataset/
│   │   └── BT-MRI Dataset/
│   │       ├── Training/          # Normal training images
│   │       │   ├── Glioma/
│   │       │   ├── Meningioma/
│   │       │   ├── No-tumor/
│   │       │   └── Pituitary/
│   │       └── Testing/
│   └── Challenging Datasets/      # Test images with artifacts
│       └── Challenging Datasets/
│           ├── Blurred Dataset/
│           ├── Noisy Dataset/
│           └── Patient Motion Artifact Dataset/
├── src/                           # Implementation files
├── checkpoints/                   # Model checkpoints
└── results/                       # Evaluation results
```

## Implementation Files

### Core Modules (`src/`)

1. **`dataloader.py`**: Data loading for training and testing
   - `get_train_dataloader()`: Loads normal images from GAN-Training and BT-MRI Training
   - `get_test_dataloader()`: Loads artifact images from Challenging Datasets

2. **`cddpm_model.py`**: Conditional DDPM implementation
   - `SimpleUNet`: U-Net architecture for denoising
   - `ConditionalDDPM`: Main cDDPM class with forward/reverse diffusion

3. **`mahalanobis_distance.py`**: Mahalanobis distance computation
   - `compute_mahalanobis_distance()`: Compute pixel-wise MHD
   - `compute_anomaly_score_with_mahalanobis()`: Combine SSIM and MHD

4. **`ssim_scoring.py`**: SSIM-based anomaly scoring
   - `ssim_anomaly_score()`: Compute SSIM between input and reconstruction
   - `ssim_anomaly_score_from_distribution()`: Use mean of multiple reconstructions

### Main Notebook

**`cDDPM_Mahalanobis.ipynb`**: Complete pipeline from training to evaluation
- Model training
- Pseudo-healthy distribution generation
- Anomaly scoring and visualization
- Results analysis by artifact type

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure PyTorch is installed with GPU support (if available):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Usage

### Quick Start

1. Open the Jupyter notebook:
```bash
jupyter notebook cDDPM_Mahalanobis.ipynb
```

2. Run all cells to:
   - Load the dataset
   - Train the cDDPM model
   - Evaluate on test set with artifacts
   - Visualize anomaly maps

### Configuration

Edit the `CONFIG` dictionary in the notebook to adjust:

```python
CONFIG = {
    # Model
    'image_size': 256,
    'base_dim': 64,
    'timesteps': 1000,
    'cond_dim': 128,
    
    # Training
    'batch_size': 16,
    'num_epochs': 100,
    'learning_rate': 1e-4,
    
    # Evaluation
    't_test': 500,          # Noise level (T/2)
    'num_samples': 10,      # Number of reconstructions
    'use_full_cov': False,  # Diagonal vs full covariance
    'gaussian_sigma': 1.0,  # Smoothing for MHD map
}
```

### Training

The model trains on all normal images from:
- `GAN-Training Images/`
- `BT-MRI Dataset/BT-MRI Dataset/Training/`

Training typically takes 50-100 epochs (adjust based on your GPU).

### Evaluation

The model is evaluated on artifact images from:
- `Challenging Datasets/Blurred Dataset/`
- `Challenging Datasets/Noisy Dataset/`
- `Challenging Datasets/Patient Motion Artifact Dataset/`

For each test image:
1. Generate 10 reconstructions (pseudo-healthy distribution)
2. Compute SSIM anomaly map
3. Compute Mahalanobis distance map
4. Combine for final anomaly score

## Results

The notebook generates:

1. **Anomaly Maps**: Visual representation of detected artifacts
2. **Anomaly Scores**: Quantitative scores for each artifact type
3. **Distribution Plots**: Compare scores across artifact types
4. **Overlay Visualizations**: Anomaly maps overlaid on original images

### Expected Behavior

- **Normal images**: Low anomaly scores (baseline)
- **Blurred images**: Higher scores in blurred regions
- **Noisy images**: Distributed high scores across image
- **Motion artifacts**: High scores in motion-affected areas

## Key Parameters

### Model Architecture
- **U-Net base dimension**: 64 (controls model capacity)
- **Conditioning dimension**: 128 (feature extraction)
- **Timesteps (T)**: 1000 (diffusion steps)

### Evaluation
- **t_test**: 500 (T/2) - noise level during testing
- **N samples**: 10 - number of reconstructions for pseudo-healthy distribution
- **Covariance type**: Diagonal (faster) or Full (more accurate)
- **Gaussian smoothing**: σ=1.0 for MHD map

## Paper Reference

Based on:
```
F. Behrendt et al., "Mahalanobis Distance for Unsupervised Brain MRI Anomaly Detection"
```

### Key Differences from Original Paper
1. **Target**: Image quality artifacts (blur, noise, motion) instead of pathological anomalies
2. **Dataset**: Custom MRI dataset with artifact variations
3. **Simplified architecture**: Lighter U-Net for faster training

## Tips

1. **GPU Memory**: Reduce `batch_size` or `base_dim` if OOM errors occur
2. **Training Time**: Start with 50 epochs, increase if needed
3. **Num Samples**: 10 samples balances quality and speed
4. **Quick Testing**: Set `num_samples_to_show=5` to visualize fewer examples

## Troubleshooting

### Common Issues

1. **CUDA out of memory**:
   - Reduce `batch_size` to 8 or 4
   - Reduce `base_dim` to 32
   - Use CPU (slower but works)

2. **Training not converging**:
   - Increase `num_epochs` to 100-200
   - Adjust `learning_rate` (try 5e-5 or 2e-4)

3. **Low artifact detection**:
   - Increase `num_samples` to 20
   - Try `use_full_cov=True` (slower but more accurate)
   - Adjust `t_test` (try 400 or 600)

## License

This implementation is for educational and research purposes. Please cite the original paper if you use this code in your research.

## Contact

For questions or issues, please open an issue in the repository.
