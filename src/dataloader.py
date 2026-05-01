"""
Data loader for Brain MRI datasets for artifact detection
Training: All images from GAN-Training Images + BT-MRI Training Dataset (all normal images)
Testing: Challenging Datasets (images with artifacts - blur, noise, patient motion)
"""

import os
import glob
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class BrainMRIDataset(Dataset):
    """
    Dataset for Brain MRI images
    For training: loads normal/clean images
    For testing: loads images with artifacts (blur, noise, motion)
    """
    def __init__(self, data_paths, image_size=256, is_train=True):
        """
        Args:
            data_paths (list): List of directories containing images
            image_size (int): Size to resize images to
            is_train (bool): Whether this is for training (normal images) or testing (artifacts)
        """
        self.image_size = image_size
        self.is_train = is_train
        self.image_paths = []
        
        # Collect all image paths from the provided directories
        for data_path in data_paths:
            if os.path.isdir(data_path):
                # Recursively find all jpg images
                image_files = glob.glob(os.path.join(data_path, '**', '*.jpg'), recursive=True)
                self.image_paths.extend(image_files)
        
        print(f"{'Training' if is_train else 'Testing'} dataset: Found {len(self.image_paths)} images")
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1]
        ])
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Load image and convert to grayscale
        image = Image.open(img_path).convert('L')  # Convert to grayscale
        
        # Apply transforms
        image = self.transform(image)
        
        # Extract artifact type from path for testing
        artifact_type = "normal"
        if not self.is_train:
            if "Blurred" in img_path:
                artifact_type = "blur"
            elif "Noisy" in img_path:
                artifact_type = "noise"
            elif "Motion" in img_path or "Patient Motion" in img_path:
                artifact_type = "motion"
        
        return {
            'image': image,
            'path': img_path,
            'artifact_type': artifact_type
        }


def get_train_dataloader(batch_size=32, image_size=256, num_workers=4):
    """
    Create dataloader for training with normal images
    Includes: GAN-Training Images + BT-MRI Training + BT-MRI Testing (all normal)
    """
    # Training data paths (all normal images)
    train_paths = [
        r"D:\anomalib\anomalib\GAN-Traning Images",
        r"D:\anomalib\anomalib\kaggle_mri_dataset_brain\BT-MRI Dataset\BT-MRI Dataset\Training",
        r"D:\anomalib\anomalib\kaggle_mri_dataset_brain\BT-MRI Dataset\BT-MRI Dataset\Testing"
    ]
    
    dataset = BrainMRIDataset(train_paths, image_size=image_size, is_train=True)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader


def get_test_dataloader(batch_size=1, image_size=256, num_workers=4):
    """
    Create dataloader for testing with artifact images
    """
    # Testing data paths (images with artifacts)
    test_paths = [
        r"D:\anomalib\anomalib\kaggle_mri_dataset_brain\Challenging Datasets\Challenging Datasets"
    ]
    
    dataset = BrainMRIDataset(test_paths, image_size=image_size, is_train=False)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader


if __name__ == "__main__":
    # Test the dataloaders
    print("Testing Training Dataloader:")
    train_loader = get_train_dataloader(batch_size=8)
    for batch in train_loader:
        print(f"Batch shape: {batch['image'].shape}")
        print(f"Artifact types: {batch['artifact_type']}")
        break
    
    print("\nTesting Test Dataloader:")
    test_loader = get_test_dataloader(batch_size=1)
    for batch in test_loader:
        print(f"Batch shape: {batch['image'].shape}")
        print(f"Artifact type: {batch['artifact_type']}")
        print(f"Path: {batch['path'][0]}")
        break
