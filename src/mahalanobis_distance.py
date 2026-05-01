"""
Mahalanobis Distance computation for anomaly detection
Based on the paper implementation
"""

import torch
import torch.nn.functional as F
import numpy as np
from scipy import ndimage


def compute_mahalanobis_distance(input_image, reconstructions, use_full_cov=False, regularization=1e-5):
    """
    Compute pixel-wise Mahalanobis Distance between input image and reconstruction distribution.
    
    Args:
        input_image: Original image [1, C, H, W] or [C, H, W]
        reconstructions: Multiple reconstructions [N, C, H, W] where N is number of samples
        use_full_cov: If True, use full covariance matrix. If False, use diagonal covariance.
        regularization: Regularization term for numerical stability
    
    Returns:
        md_map: Mahalanobis distance map [H, W]
    """
    device = input_image.device
    
    # Handle batch dimension
    if input_image.dim() == 4:
        input_image = input_image.squeeze(0)  # Remove batch dim if present
    if input_image.dim() == 3:
        input_image = input_image.squeeze(0)  # Remove channel dim for grayscale
    
    # Ensure reconstructions are [N, H, W]
    if reconstructions.dim() == 4:
        reconstructions = reconstructions.squeeze(1)  # Remove channel dim
    
    N, H, W = reconstructions.shape
    
    # Flatten images for covariance calculation
    reconstructions_flat = reconstructions.view(N, -1)  # [N, H*W]
    input_flat = input_image.view(-1)  # [H*W]
    
    # Compute mean and difference
    mean_reconstruction = torch.mean(reconstructions_flat, dim=0)  # [H*W]
    difference = input_flat - mean_reconstruction  # [H*W]
    
    # Center reconstructions
    reconstructions_centered = reconstructions_flat - mean_reconstruction  # [N, H*W]
    
    # Compute covariance matrix
    if use_full_cov:
        # Full covariance matrix [H*W, H*W]
        covariance = (reconstructions_centered.t() @ reconstructions_centered) / (N - 1)
        
        # Add regularization
        reg_term = regularization * torch.eye(covariance.shape[0], device=device)
        covariance = covariance + reg_term
        
        # Compute inverse
        try:
            inv_cov = torch.inverse(covariance.float())
        except:
            # If inversion fails, add more regularization
            covariance = covariance + 1e-3 * torch.eye(covariance.shape[0], device=device)
            inv_cov = torch.inverse(covariance.float())
        
        # Compute Mahalanobis distance: sqrt((x - μ)^T Σ^(-1) (x - μ))
        # Element-wise: (x - μ) @ Σ^(-1) * (x - μ)
        md_values_flat = difference.float() @ inv_cov * difference.float()
        md_map = md_values_flat.sqrt().view(H, W)
    else:
        # Diagonal covariance (variance per pixel) - more efficient and stable
        variance = torch.var(reconstructions_flat, dim=0, unbiased=True) + regularization  # [H*W]
        
        # Compute Mahalanobis distance with diagonal covariance
        md_values = (difference.float() ** 2) / variance.float()
        md_map = md_values.sqrt().view(H, W)
    
    return md_map


def compute_anomaly_score_with_mahalanobis(input_image, reconstructions, ssim_map, 
                                             use_full_cov=False, gaussian_sigma=1.0):
    """
    Compute final anomaly score by combining SSIM and Mahalanobis distance.
    Following the paper: anomaly_score = SSIM_residual * MHD (element-wise multiplication)
    
    Args:
        input_image: Original image [1, C, H, W] or [C, H, W]
        reconstructions: Multiple reconstructions [N, C, H, W]
        ssim_map: SSIM-based anomaly map [H, W] (should be 1 - SSIM)
        use_full_cov: Whether to use full or diagonal covariance
        gaussian_sigma: Standard deviation for Gaussian smoothing of MHD map
    
    Returns:
        anomaly_map: Final anomaly score map [H, W]
        md_map: Mahalanobis distance map [H, W] (normalized)
    """
    # Compute Mahalanobis distance
    md_map = compute_mahalanobis_distance(input_image, reconstructions, use_full_cov=use_full_cov)
    
    # Replace NaN and Inf with 0 (numerical stability)
    md_map = torch.nan_to_num(md_map, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Apply Gaussian filtering to MHD map (before normalization, as per paper)
    if gaussian_sigma > 0:
        md_map_np = md_map.cpu().numpy()
        md_map_filtered = ndimage.gaussian_filter(md_map_np, sigma=gaussian_sigma)
        md_map = torch.from_numpy(md_map_filtered).to(input_image.device)
    
    # Min-max normalization of MHD map (as per paper line 212-213)
    md_min = md_map.min()
    md_max = md_map.max()
    if md_max > md_min:
        md_map = (md_map - md_min) / (md_max - md_min)
    else:
        md_map = torch.zeros_like(md_map)
    
    # Combine SSIM and MHD: MULTIPLY element-wise (as per paper line 39: diff_volume * cam)
    anomaly_map = ssim_map * md_map
    
    return anomaly_map, md_map


def generate_pseudo_healthy_distribution(model, input_image, num_samples=10, noise_level=500):
    """
    Generate pseudo-healthy distribution by running cDDPM multiple times.
    
    Args:
        model: Trained cDDPM model
        input_image: Input image [1, C, H, W]
        num_samples: Number of reconstruction samples to generate
        noise_level: Noise level t_test (typically T/2 = 500 for T=1000)
    
    Returns:
        reconstructions: Tensor of reconstructions [num_samples, C, H, W]
    """
    model.eval()
    reconstructions = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            # Generate reconstruction with different noise samples
            reconstruction = model.sample(input_image, t_test=noise_level)
            reconstructions.append(reconstruction.squeeze(0))
    
    reconstructions = torch.stack(reconstructions, dim=0)
    return reconstructions


if __name__ == "__main__":
    # Test the functions
    print("Testing Mahalanobis Distance computation...")
    
    # Create dummy data
    H, W = 256, 256
    input_img = torch.randn(1, 1, H, W)
    reconstructions = torch.randn(10, 1, H, W) * 0.9 + input_img * 0.1  # Similar to input
    
    # Test diagonal covariance
    md_map_diag = compute_mahalanobis_distance(input_img, reconstructions, use_full_cov=False)
    print(f"Diagonal MHD map shape: {md_map_diag.shape}")
    print(f"Diagonal MHD range: [{md_map_diag.min():.4f}, {md_map_diag.max():.4f}]")
    
    # Test with SSIM map
    ssim_map = torch.rand(H, W)
    anomaly_map, md_map = compute_anomaly_score_with_mahalanobis(
        input_img, reconstructions, ssim_map, use_full_cov=False
    )
    print(f"Anomaly map shape: {anomaly_map.shape}")
    print(f"Anomaly map range: [{anomaly_map.min():.4f}, {anomaly_map.max():.4f}]")
    
    print("✓ Mahalanobis distance computation works!")
