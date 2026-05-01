# Dataset Clarification - BT-MRI Testing Folder

## Important Update!

### The Confusion:
The BT-MRI dataset has a "Testing" folder, but this is **NOT for anomaly testing**!

### What Each Folder Contains:

#### BT-MRI Dataset/Training/ ✅ NORMAL
- Glioma/*.jpg - Normal brain scans
- Meningioma/*.jpg - Normal brain scans  
- No-tumor/*.jpg - Normal brain scans
- Pituitary/*.jpg - Normal brain scans
- **Purpose**: Train the model to reconstruct normal images

#### BT-MRI Dataset/Testing/ ✅ ALSO NORMAL!
- Glioma/*.jpg - Normal brain scans
- Meningioma/*.jpg - Normal brain scans
- No-tumor/*.jpg - Normal brain scans
- Pituitary/*.jpg - Normal brain scans
- **Purpose**: Originally for validation, but they're still NORMAL images
- **Our Use**: Include in training for more normal data

#### Challenging Datasets/ ❌ ANOMALOUS
- Blurred Dataset/ - Images WITH blur artifacts
- Noisy Dataset/ - Images WITH noise artifacts
- Patient Motion Artifact Dataset/ - Images WITH motion artifacts
- **Purpose**: Test if model can detect artifacts as anomalies

## The Logic:

### Training Phase (Unsupervised):
```
Input: ALL normal images (GAN-Training + BT-MRI Training + BT-MRI Testing)
Goal: Learn what "normal" looks like
Output: Model that can reconstruct normal brain MRI
```

### Testing Phase (Anomaly Detection):
```
Input: Images WITH artifacts (Challenging Datasets)
Process: 
  1. Generate pseudo-healthy reconstructions
  2. Compare with input using SSIM
  3. Compute Mahalanobis distance from distribution
  4. SSIM × MHD = Anomaly Score
Output: High scores where artifacts are present
```

## Why Use BT-MRI Testing for Training?

1. **They're normal images** - No artifacts, clean scans
2. **More training data** - Increases model's understanding of normal variation
3. **Better generalization** - More examples = better learned distribution
4. **Paper methodology** - Unsupervised learning uses ALL normal data available

## Updated Paths:

### Kaggle:
```python
'train_dirs': [
    '/kaggle/input/brain-gan-training-images/GAN-Traning Images',
    '/kaggle/input/mri-brain-tumor-dataset-4-class-7023-images/BT-MRI Dataset/BT-MRI Dataset/Training',
    '/kaggle/input/mri-brain-tumor-dataset-4-class-7023-images/BT-MRI Dataset/BT-MRI Dataset/Testing'  # ← Added!
],
'test_dir': '/kaggle/input/challenging-datasets/Challenging Datasets/Challenging Datasets'
```

### Local:
```python
train_paths = [
    r"c:\Projects\anomalib\GAN-Traning Images",
    r"c:\Projects\anomalib\kaggle_mri_dataset_brain\BT-MRI Dataset\BT-MRI Dataset\Training",
    r"c:\Projects\anomalib\kaggle_mri_dataset_brain\BT-MRI Dataset\BT-MRI Dataset\Testing"  # ← Added!
]
```

## Expected Counts:

- **Training Images**: ~7000+ (all normal)
  - GAN-Training: ~1000+
  - BT-MRI Training: ~5700+
  - BT-MRI Testing: ~1300+
  
- **Testing Images**: Varies (all have artifacts)
  - Blurred Dataset: varies
  - Noisy Dataset: varies
  - Motion Artifact Dataset: varies

## Key Takeaway:

**BT-MRI "Testing" folder = Normal images (use for training)**  
**Challenging Datasets = Anomalous images (use for testing)**

The naming is confusing, but "Testing" in BT-MRI context means "held-out validation data", not "data with defects to test on"!
