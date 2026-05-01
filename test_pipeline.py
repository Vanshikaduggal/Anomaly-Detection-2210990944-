"""
Quick start script to test the implementation without training
This script loads a few samples and demonstrates the full pipeline
"""

import sys
# ensure our local src directory is in the path
sys.path.append(r'D:\anomalib\anomalib\src')

import torch
import matplotlib.pyplot as plt
from dataloader import get_train_dataloader, get_test_dataloader
from cddpm_model import ConditionalDDPM
from mahalanobis_distance import compute_anomaly_score_with_mahalanobis
from ssim_scoring import ssim_anomaly_score_from_distribution

def test_pipeline():
    """Test the complete pipeline with dummy model (for structure verification)"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # 1. Test Data Loading
    print("=" * 50)
    print("1. Testing Data Loading")
    print("=" * 50)
    
    train_loader = get_train_dataloader(batch_size=8, image_size=256, num_workers=0)
    test_loader = get_test_dataloader(batch_size=1, image_size=256, num_workers=0)
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Test samples: {len(test_loader)}")
    
    # Show training sample
    train_batch = next(iter(train_loader))
    print(f"\nTraining batch shape: {train_batch['image'].shape}")
    
    # Show test sample
    test_batch = next(iter(test_loader))
    print(f"Test batch shape: {test_batch['image'].shape}")
    print(f"Artifact type: {test_batch['artifact_type'][0]}")
    
    # 2. Test Model Creation
    print("\n" + "=" * 50)
    print("2. Testing Model Creation")
    print("=" * 50)
    
    model = ConditionalDDPM(
        image_size=256,
        in_channels=1,
        base_dim=32,  # smaller for quick testing
        timesteps=20,  # very few timesteps for speed
        beta_schedule='linear',
        cond_dim=64  # match smaller base_dim
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # 3. Test Forward Pass
    print("\n" + "=" * 50)
    print("3. Testing Forward Pass (Training)")
    print("=" * 50)
    
    test_img = train_batch['image'][:2].to(device)
    loss = model(test_img)
    print(f"Forward pass successful! Loss: {loss.item():.4f}")
    
    # 4. Test Sampling
    print("\n" + "=" * 50)
    print("4. Testing Sampling (Inference)")
    print("=" * 50)
    
    model.eval()
    test_img_single = test_batch['image'].to(device)
    
    print("Generating pseudo-healthy distribution (5 samples)...")
    # sample with very few timesteps for speed
    reconstructions = model.sample(test_img_single, t_start=5, num_samples=2)
    # model.sample returns [num_samples, batch(=1), channels(=1), H, W]
    # squeeze the redundant dims for scoring functions
    reconstructions = reconstructions.squeeze(1)  # now [num_samples, 1, H, W]
    print(f"Reconstructions shape: {reconstructions.shape}")
    
    # 5. Test SSIM Scoring
    print("\n" + "=" * 50)
    print("5. Testing SSIM Anomaly Scoring")
    print("=" * 50)
    
    ssim_map, ssim_score = ssim_anomaly_score_from_distribution(
        test_img_single, reconstructions
    )
    print(f"SSIM map shape: {ssim_map.shape}")
    print(f"SSIM anomaly score: {ssim_score:.4f}")
    
    # 6. Test Mahalanobis Distance
    print("\n" + "=" * 50)
    print("6. Testing Mahalanobis Distance")
    print("=" * 50)
    
    anomaly_map, md_map = compute_anomaly_score_with_mahalanobis(
        test_img_single,
        reconstructions,
        ssim_map,
        use_full_cov=False
    )
    print(f"MHD map shape: {md_map.shape}")
    print(f"Final anomaly map shape: {anomaly_map.shape}")
    print(f"Final anomaly score: {anomaly_map.mean().item():.4f}")
    
    # 7. Visualize Results
    print("\n" + "=" * 50)
    print("7. Visualizing Results")
    print("=" * 50)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original
    img = test_img_single.squeeze().cpu().numpy()
    axes[0, 0].imshow(img, cmap='gray')
    axes[0, 0].set_title(f'Input ({test_batch["artifact_type"][0]})')
    axes[0, 0].axis('off')
    
    # Mean reconstruction
    mean_recon = reconstructions.mean(0).squeeze().cpu().numpy()
    axes[0, 1].imshow(mean_recon, cmap='gray')
    axes[0, 1].set_title('Mean Reconstruction')
    axes[0, 1].axis('off')
    
    # SSIM map
    ssim_np = ssim_map.cpu().numpy()
    if ssim_np.ndim == 2:
        im1 = axes[0, 2].imshow(ssim_np, cmap='hot')
        axes[0, 2].set_title(f'SSIM Map (Score: {ssim_score:.4f})')
        axes[0, 2].axis('off')
        plt.colorbar(im1, ax=axes[0, 2], fraction=0.046)
    else:
        axes[0, 2].text(0.5, 0.5, 'SSIM map invalid', ha='center')
        axes[0, 2].axis('off')
    
    # MHD map
    im2 = axes[1, 0].imshow(md_map.cpu().numpy(), cmap='hot')
    axes[1, 0].set_title('Mahalanobis Distance')
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046)
    
    # Final anomaly map
    im3 = axes[1, 1].imshow(anomaly_map.cpu().numpy(), cmap='hot')
    axes[1, 1].set_title(f'Final Anomaly Map\nScore: {anomaly_map.mean().item():.4f}')
    axes[1, 1].axis('off')
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046)
    
    # Overlay
    axes[1, 2].imshow(img, cmap='gray', alpha=0.7)
    axes[1, 2].imshow(anomaly_map.cpu().numpy(), cmap='hot', alpha=0.5)
    axes[1, 2].set_title('Overlay')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('test_pipeline_result.png', dpi=150, bbox_inches='tight')
    print("Saved result to: test_pipeline_result.png")
    plt.show()
    
    # 8. Summary
    print("\n" + "=" * 50)
    print("PIPELINE TEST COMPLETE!")
    print("=" * 50)
    print("\n✓ All components working correctly!")
    print("\nNext steps:")
    print("1. Open cDDPM_Mahalanobis.ipynb in Jupyter")
    print("2. Train the model on full dataset")
    print("3. Evaluate on test set")
    print("\nNote: This test used a small model and few samples.")
    print("      For production, use the full configuration in the notebook.")


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("cDDPM + Mahalanobis Distance Pipeline Test")
    print("=" * 50)
    print("\nThis script tests all components without full training.")
    print("It demonstrates the complete pipeline structure.\n")
    
    try:
        test_pipeline()
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        print("\nPlease check:")
        print("1. All dependencies are installed (pip install -r requirements.txt)")
        print("2. Dataset paths are correct")
        print("3. CUDA is available if using GPU")
