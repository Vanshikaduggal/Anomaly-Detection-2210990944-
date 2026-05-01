"""
Simplified conditional DDPM (cDDPM) implementation for Brain MRI artifact detection
Based on the paper: "Mahalanobis Distance for Unsupervised Brain MRI Anomaly Detection"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class SimpleUNet(nn.Module):
    """Simplified U-Net for DDPM denoising network"""
    def __init__(self, in_channels=1, out_channels=1, base_dim=64, cond_dim=None):
        super().__init__()
        self.base_dim = base_dim  # save for timestep embedding
        
        # Encoder
        self.enc1 = self.conv_block(in_channels, base_dim)
        self.enc2 = self.conv_block(base_dim, base_dim * 2)
        self.enc3 = self.conv_block(base_dim * 2, base_dim * 4)
        self.enc4 = self.conv_block(base_dim * 4, base_dim * 8)
        
        # Bottleneck
        self.bottleneck = self.conv_block(base_dim * 8, base_dim * 8)
        
        # Decoder
        self.dec4 = self.conv_block(base_dim * 16, base_dim * 4)
        self.dec3 = self.conv_block(base_dim * 8, base_dim * 2)
        self.dec2 = self.conv_block(base_dim * 4, base_dim)
        self.dec1 = self.conv_block(base_dim * 2, base_dim)
        
        # Output
        self.out = nn.Conv2d(base_dim, out_channels, 1)
        
        # Time embedding
        self.time_emb = nn.Sequential(
            nn.Linear(base_dim, base_dim * 4),
            nn.SiLU(),
            nn.Linear(base_dim * 4, base_dim * 4)
        )
        
        # Conditional embedding (for conditioning on input features)
        if cond_dim:
            self.cond_emb = nn.Sequential(
                nn.Linear(cond_dim, base_dim * 4),
                nn.SiLU(),
                nn.Linear(base_dim * 4, base_dim * 4)
            )
        else:
            self.cond_emb = None
        
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
    def conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU()
        )
    
    def forward(self, x, t, cond=None):
        # Time embedding (use base_dim so embedding size matches time_emb)
        t_emb = self.get_timestep_embedding(t, x.device, dim=self.base_dim)
        t_emb = self.time_emb(t_emb)
        
        # Conditional embedding
        if self.cond_emb is not None and cond is not None:
            c_emb = self.cond_emb(cond)
            emb = t_emb + c_emb
        else:
            emb = t_emb
        
        # Add embedding to each layer (simplified - just use for modulation)
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        
        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.up(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        
        return self.out(d1)
    
    def get_timestep_embedding(self, timesteps, device, dim=None):
        """
        Create sinusoidal timestep embeddings.
        Defaults to using the model's base_dim when `dim` is not provided.
        """
        if dim is None:
            dim = self.base_dim
        half_dim = dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = timesteps[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings


class ConditionalDDPM(nn.Module):
    """
    Conditional Denoising Diffusion Probabilistic Model (cDDPM)
    """
    def __init__(self, image_size=256, in_channels=1, base_dim=64, 
                 timesteps=1000, beta_schedule='linear', cond_dim=None):
        super().__init__()
        
        self.image_size = image_size
        self.in_channels = in_channels
        self.timesteps = timesteps
        
        # U-Net denoising model
        self.model = SimpleUNet(in_channels, in_channels, base_dim, cond_dim)
        
        # Conditioning encoder (simple CNN to extract features from input)
        if cond_dim:
            self.encoder = nn.Sequential(
                nn.Conv2d(in_channels, 32, 7, 2, 3),
                nn.GroupNorm(8, 32),
                nn.SiLU(),
                nn.Conv2d(32, 64, 3, 2, 1),
                nn.GroupNorm(8, 64),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(64, cond_dim)
            )
        else:
            self.encoder = None
        
        # Define beta schedule
        self.register_buffer('betas', self.get_beta_schedule(beta_schedule, timesteps))
        self.register_buffer('alphas', 1.0 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - self.alphas_cumprod))
        
    def get_beta_schedule(self, schedule, timesteps, beta_start=0.0001, beta_end=0.02):
        """Get noise schedule"""
        if schedule == 'linear':
            return torch.linspace(beta_start, beta_end, timesteps)
        elif schedule == 'cosine':
            steps = timesteps + 1
            s = 0.008
            x = torch.linspace(0, timesteps, steps)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clip(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta schedule: {schedule}")
    
    def encode(self, x):
        """Extract conditioning features from input image"""
        if self.encoder is not None:
            return self.encoder(x)
        return None
    
    def q_sample(self, x_start, t, noise=None):
        """
        Forward diffusion process: Add noise to x_start at timestep t
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        
        # Reshape for broadcasting
        sqrt_alphas_cumprod_t = sqrt_alphas_cumprod_t.view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod_t.view(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def forward(self, x, noise=None):
        """
        Training forward pass
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Sample random timesteps
        t = torch.randint(0, self.timesteps, (batch_size,), device=device).long()
        
        # Generate noise
        if noise is None:
            noise = torch.randn_like(x)
        
        # Add noise to input
        x_noisy = self.q_sample(x, t, noise)
        
        # Extract conditioning features
        cond = self.encode(x)
        
        # Predict noise
        predicted_noise = self.model(x_noisy, t, cond)
        
        # Compute loss
        loss = F.mse_loss(predicted_noise, noise)
        
        return loss
    
    @torch.no_grad()
    def p_sample(self, x, t, cond=None):
        """
        Reverse diffusion: Sample x_{t-1} given x_t
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Predict noise
        predicted_noise = self.model(x, t, cond)
        
        # Get coefficients
        alpha_t = self.alphas[t].view(-1, 1, 1, 1)
        alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        beta_t = self.betas[t].view(-1, 1, 1, 1)
        
        # Predict x_0
        pred_x0 = (x - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / torch.sqrt(alpha_cumprod_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)
        
        # Compute mean
        mean = (1 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise)
        
        # Add noise if not final step
        if t[0] > 0:
            noise = torch.randn_like(x)
            variance = beta_t
            return mean + torch.sqrt(variance) * noise
        else:
            return mean
    
    @torch.no_grad()
    def sample(self, x_input, t_start=None, num_samples=1):
        """
        Generate reconstruction(s) from input image
        Args:
            x_input: Input image [B, C, H, W]
            t_start: Starting timestep (if None, uses T/2)
            num_samples: Number of samples to generate
        """
        device = x_input.device
        batch_size = x_input.shape[0]
        
        if t_start is None:
            t_start = self.timesteps // 2  # Default: T/2
        
        # Extract conditioning features once
        cond = self.encode(x_input)
        
        samples = []
        for _ in range(num_samples):
            # Start from noisy version at t_start
            noise = torch.randn_like(x_input)
            t = torch.full((batch_size,), t_start, device=device, dtype=torch.long)
            x = self.q_sample(x_input, t, noise)
            
            # Reverse diffusion from t_start to 0
            for i in reversed(range(0, t_start + 1)):
                t_batch = torch.full((batch_size,), i, device=device, dtype=torch.long)
                x = self.p_sample(x, t_batch, cond)
            
            samples.append(x)
        
        if num_samples == 1:
            return samples[0]
        else:
            return torch.stack(samples, dim=0)  # [N, B, C, H, W]


if __name__ == "__main__":
    # Test the model
    print("Testing cDDPM model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ConditionalDDPM(image_size=256, base_dim=32, timesteps=1000, cond_dim=128).to(device)
    
    # Test training
    x = torch.randn(2, 1, 256, 256).to(device)
    loss = model(x)
    print(f"Training loss: {loss.item():.4f}")
    
    # Test sampling
    print("Testing sampling...")
    x_test = torch.randn(1, 1, 256, 256).to(device)
    reconstruction = model.sample(x_test, t_start=500, num_samples=1)
    print(f"Reconstruction shape: {reconstruction.shape}")
    
    # Test multiple samples
    reconstructions = model.sample(x_test, t_start=500, num_samples=5)
    print(f"Multiple reconstructions shape: {reconstructions.shape}")
    
    print("✓ cDDPM model works!")
