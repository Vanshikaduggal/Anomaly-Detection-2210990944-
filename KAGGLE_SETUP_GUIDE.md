# Kaggle Setup Guide - cDDPM Mahalanobis Anomaly Detection

## Quick Start

### 1. Upload Notebook to Kaggle
- Go to https://www.kaggle.com/code
- Click "New Notebook" → "Upload Notebook"
- Select `Kaggle_cDDPM_Mahalanobis.ipynb`

### 2. Add Required Datasets

Click "Add Data" button and add these 3 datasets:

#### Dataset 1: brain-gan-training-images
- **Search for**: `brain-gan-training-images`
- **Path**: `/kaggle/input/brain-gan-training-images/GAN-Traning Images`
- **Purpose**: Normal MRI images for training
- **Contains**: ~1000+ normal brain MRI scans

#### Dataset 2: mri-brain-tumor-dataset-4-class-7023-images
- **Search for**: `mri-brain-tumor-dataset-4-class-7023-images`
- **Path**: `/kaggle/input/mri-brain-tumor-dataset-4-class-7023-images/`
- **Purpose**: Additional normal MRI images for training
- **Contains**: 
  - `BT-MRI Dataset/BT-MRI Dataset/Training/` (NORMAL - use for training)
    - Glioma/
    - Meningioma/
    - No-tumor/
    - Pituitary/
  - `BT-MRI Dataset/BT-MRI Dataset/Testing/` (NORMAL - use for training)
    - Glioma/
    - Meningioma/
    - No-tumor/
    - Pituitary/
- **Important**: Both Training AND Testing folders contain normal images - we use BOTH for training!

#### Dataset 3: Challenging Datasets (Upload Your Own)
- **Upload as**: `challenging-datasets` (or your preferred name)
- **Path**: `/kaggle/input/challenging-datasets/Challenging Datasets/Challenging Datasets/`
- **Purpose**: Anomalous images for testing
- **Contains**:
  - `Blurred Dataset/` - Images with blur artifacts
  - `Noisy Dataset/` - Images with noise artifacts
  - `Patient Motion Artifact Dataset/` - Images with motion artifacts

**Note**: If you name dataset 3 differently, update the path in the notebook:
```python
'test_dir': '/kaggle/input/YOUR-DATASET-NAME/Challenging Datasets/Challenging Datasets'
```

### 3. Enable GPU Acceleration
- Settings (right panel) → Accelerator → **GPU T4 x2**
- This is REQUIRED for reasonable training time

### 4. Run the Notebook
- Click "Run All" or run cells sequentially
- Training takes ~2-4 hours for 50 epochs
- Results will display automatically

## Dataset Structure in Kaggle

```
/kaggle/input/
├── brain-gan-training-images/
│   └── GAN-Traning Images/
│       └── *.jpg, *.jpeg (NORMAL - Training)
│
├── mri-brain-tumor-dataset-4-class-7023-images/
│   └── BT-MRI Dataset/
│       └── BT-MRI Dataset/
│           ├── Training/
│           │   ├── Glioma/*.jpg (NORMAL - Training)
│           │   ├── Meningioma/*.jpg (NORMAL - Training)
│           │   ├── No-tumor/*.jpg (NORMAL - Training)
│           │   └── Pituitary/*.jpg (NORMAL - Training)
│           └── Testing/
│               ├── Glioma/*.jpg (NORMAL - Training)
│               ├── Meningioma/*.jpg (NORMAL - Training)
│               ├── No-tumor/*.jpg (NORMAL - Training)
│               └── Pituitary/*.jpg (NORMAL - Training)
│
└── challenging-datasets/
    └── Challenging Datasets/
        └── Challenging Datasets/
            ├── Blurred Dataset/
            │   ├── Glioma/*.jpg (ANOMALOUS - Testing)
            │   ├── Meningioma/*.jpg (ANOMALOUS - Testing)
            │   ├── No-tumor/*.jpg (ANOMALOUS - Testing)
            │   └── Pituitary/*.jpg (ANOMALOUS - Testing)
            ├── Noisy Dataset/
            │   └── ... (ANOMALOUS - Testing)
            └── Patient Motion Artifact Dataset/
                └── ... (ANOMALOUS - Testing)
```

## Training vs Testing Data

### Training (Normal Images)
- **Source**: Datasets 1 & 2 above (including BOTH Training AND Testing folders from BT-MRI)
- **Total**: ~7000+ images (all normal)
- **Purpose**: Learn to reconstruct normal brain MRI
- **Label**: All considered "normal/healthy"
- **Note**: BT-MRI "Testing" folder is NOT for anomaly testing - it's just normal validation data, so we use it for training too!

### Testing (Anomalous Images)
- **Source**: Dataset 3 (Challenging Datasets)
- **Total**: Varies (all images in Challenging Datasets folder)
- **Purpose**: Detect artifacts as anomalies
- **Types**: Blur, Noise, Motion artifacts

## Expected Output

### Training Phase
- Loss curve showing decreasing reconstruction error
- Checkpoints saved every 10 epochs
- Best model saved as `cddpm_best.pth`

### Evaluation Phase
For each test image, you'll see:
1. **Input Image** - Original with artifacts
2. **Mean Reconstruction** - Pseudo-healthy version
3. **SSIM Map** - Structural similarity (1 - SSIM)
4. **Mahalanobis Distance Map** - Statistical deviation
5. **Final Anomaly Map** - SSIM × MHD (multiplication)
6. **Overlay** - Anomaly map on original

### Results Analysis
- Histograms by artifact type
- Box plots comparing anomaly scores
- Statistics (mean, std, min, max) per artifact type

**Expected**: Artifact regions should have HIGH anomaly scores (red/yellow in heatmap)

## Troubleshooting

### "No training images found!"
- Check dataset paths are correct
- Ensure datasets are added to notebook (see "Add Data" button)
- Verify folder structure matches expected paths

### "Out of memory" error
- Reduce `batch_size` from 16 to 8 or 4
- Reduce `num_samples` from 10 to 5
- Reduce `image_size` from 256 to 128

### Training takes too long
- Reduce `num_epochs` from 50 to 30
- Use smaller subset of data for quick testing
- Ensure GPU is enabled (not CPU)

### Test directory not found
- Check if dataset 3 is uploaded correctly
- Verify the folder structure: `Challenging Datasets/Challenging Datasets/`
- Update `test_dir` path if you named it differently

## Key Configuration Parameters

```python
CONFIG = {
    'batch_size': 16,      # Reduce if OOM error
    'num_epochs': 50,      # Increase for better results (100+)
    'learning_rate': 1e-4, # Standard DDPM learning rate
    't_test': 500,         # Noise level (T/2)
    'num_samples': 10,     # Reconstructions per image
    'use_full_cov': False, # False = faster (diagonal cov)
    'gaussian_sigma': 1.0, # MHD map smoothing
}
```

## Kaggle Resource Limits

- **GPU**: 30 hours/week (T4 x2)
- **Session**: 12 hours max
- **Storage**: 20GB temp, 100GB datasets
- **Internet**: Enabled for pip installs

## Paper Reference

Behrendt et al. (2024)  
**"Leveraging the Mahalanobis Distance to enhance Unsupervised Brain MRI Anomaly Detection"**  
MICCAI 2024

## Support

If you encounter issues:
1. Check dataset paths in cell output
2. Verify all 3 datasets are added
3. Ensure GPU is enabled
4. Check Kaggle logs for specific errors
