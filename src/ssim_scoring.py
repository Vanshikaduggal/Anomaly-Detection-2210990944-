"""
SSIM-based anomaly scoring for reconstruction-based anomaly detection
"""

import torch
import torch.nn.functional as F
from pytorch_msssim import ssim, ms_ssim
import numpy as np


def ssim_anomaly_score(input_image, reconstruction, window_size=11, sigma=1.5):
    """
    Compute SSIM-based anomaly score between input and reconstruction.
    Anomaly score = 1 - SSIM (higher values indicate more anomalous regions)
    
    Args:
        input_image: Original image [1, C, H, W] or [B, C, H, W]
        reconstruction: Reconstructed image [1, C, H, W] or [B, C, H, W]
        window_size: Size of the Gaussian window (default: 11)
        sigma: Standard deviation of Gaussian kernel (default: 1.5)
    
    Returns:
        anomaly_map: Pixel-wise anomaly map [H, W] or [B, H, W]
        mean_score: Average anomaly score
    """
    # Ensure images are in range [0, 1] for SSIM computation
    input_image = (input_image + 1) / 2  # From [-1, 1] to [0, 1]
    reconstruction = (reconstruction + 1) / 2
    
    # Compute SSIM index map
    ssim_map = ssim(input_image, reconstruction, 
                    data_range=1.0, 
                    size_average=False,
                    win_size=window_size,
                    win_sigma=sigma)
    
    # Convert to anomaly score (1 - SSIM)
    anomaly_map = 1 - ssim_map
    
    # Squeeze to get [H, W] if batch size is 1
    if anomaly_map.shape[0] == 1:
        anomaly_map = anomaly_map.squeeze(0).squeeze(0)
    
    mean_score = anomaly_map.mean().item()
    
    return anomaly_map, mean_score


def compute_mean_reconstruction(reconstructions):
    """
    Compute mean of multiple reconstructions.
    
    Args:
        reconstructions: Multiple reconstructions [N, C, H, W]
    
    Returns:
        mean_reconstruction: Average reconstruction [1, C, H, W]
    """
    return reconstructions.mean(dim=0, keepdim=True)


def ssim_anomaly_score_from_distribution(input_image, reconstructions, window_size=11, sigma=1.5):
    """
    Compute SSIM anomaly score using the mean of multiple reconstructions.
    
    Args:
        input_image: Original image [1, C, H, W]
        reconstructions: Multiple reconstructions [N, C, H, W]
        window_size: Size of the Gaussian window
        sigma: Standard deviation of Gaussian kernel
    
    Returns:
        anomaly_map: SSIM-based anomaly map [H, W]
        mean_score: Average anomaly score
    """
    # Compute mean reconstruction
    mean_reconstruction = compute_mean_reconstruction(reconstructions)
    
    # Compute SSIM anomaly score
    anomaly_map, mean_score = ssim_anomaly_score(input_image, mean_reconstruction, 
                                                   window_size, sigma)
    
    return anomaly_map, mean_score


def compute_pixelwise_ssim(input_image, reconstruction, window_size=11, sigma=1.5):
    """
    Compute pixel-wise SSIM between input and reconstruction.
    
    Args:
        input_image: Original image [1, C, H, W]
        reconstruction: Reconstructed image [1, C, H, W]
        window_size: Size of the Gaussian window
        sigma: Standard deviation of Gaussian kernel
    
    Returns:
        ssim_map: Pixel-wise SSIM values [H, W]
    """
    # Ensure images are in range [0, 1]
    input_image = (input_image + 1) / 2
    reconstruction = (reconstruction + 1) / 2
    
    # Create Gaussian window
    from pytorch_msssim.ssim import _fspecial_gauss_1d
    
    # Create 1D Gaussian kernel
    gauss_kernel_1d = _fspecial_gauss_1d(window_size, sigma).to(input_image.device)
    
    # Create 2D Gaussian kernel
    gauss_kernel = gauss_kernel_1d[:, None] * gauss_kernel_1d[None, :]
    gauss_kernel = gauss_kernel[None, None, :, :]
    
    # Constants for SSIM
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # Apply Gaussian filtering
    mu1 = F.conv2d(input_image, gauss_kernel, padding=window_size//2)
    mu2 = F.conv2d(reconstruction, gauss_kernel, padding=window_size//2)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.conv2d(input_image * input_image, gauss_kernel, padding=window_size//2) - mu1_sq
    sigma2_sq = F.conv2d(reconstruction * reconstruction, gauss_kernel, padding=window_size//2) - mu2_sq
    sigma12 = F.conv2d(input_image * reconstruction, gauss_kernel, padding=window_size//2) - mu1_mu2
    
    # SSIM formula
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    # Squeeze to [H, W]
    ssim_map = ssim_map.squeeze(0).squeeze(0)
    
    return ssim_map


if __name__ == "__main__":
    # Test SSIM functions
    print("Testing SSIM anomaly scoring...")
    
    # Create dummy data
    H, W = 256, 256
    input_img = torch.randn(1, 1, H, W)
    
    # Create reconstruction with some noise
    reconstruction = input_img * 0.9 + torch.randn(1, 1, H, W) * 0.1
    
    # Test SSIM anomaly score
    anomaly_map, mean_score = ssim_anomaly_score(input_img, reconstruction)
    print(f"Anomaly map shape: {anomaly_map.shape}")
    print(f"Mean anomaly score: {mean_score:.4f}")
    print(f"Anomaly map range: [{anomaly_map.min():.4f}, {anomaly_map.max():.4f}]")
    
    # Test with distribution
    reconstructions = torch.randn(10, 1, H, W) * 0.1 + input_img * 0.9
    anomaly_map_dist, mean_score_dist = ssim_anomaly_score_from_distribution(
        input_img, reconstructions
    )
    print(f"\nWith distribution:")
    print(f"Anomaly map shape: {anomaly_map_dist.shape}")
    print(f"Mean anomaly score: {mean_score_dist:.4f}")
    
    print("\n✓ SSIM anomaly scoring works!")
