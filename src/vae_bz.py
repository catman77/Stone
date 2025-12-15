"""
β-VAE Encoder for BZ Patterns
=============================

Variational Autoencoder with β coefficient for learning disentangled
latent representations of Belousov-Zhabotinsky reaction patterns.

The encoder maps (U, V) concentration fields to a latent vector z_BZ,
which captures the "semantic" features of the pattern (spirals, spots,
stripes, etc.).

β-VAE loss:
    L = E[log p(x|z)] - β * KL(q(z|x) || p(z))

Where β > 1 encourages more disentangled representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Dict, Optional
import numpy as np


class Encoder(nn.Module):
    """
    CNN encoder for BZ patterns.
    
    Maps (U, V) fields to latent distribution parameters (μ, log σ²).
    """
    
    def __init__(
        self,
        in_channels: int = 2,  # U and V
        latent_dim: int = 32,
        base_channels: int = 32,
        num_layers: int = 4
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # Build convolutional layers
        layers = []
        channels = [in_channels] + [base_channels * (2 ** i) for i in range(num_layers)]
        
        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(channels[i], channels[i + 1], 4, stride=2, padding=1),
                nn.BatchNorm2d(channels[i + 1]),
                nn.LeakyReLU(0.2, inplace=True)
            ])
        
        self.conv = nn.Sequential(*layers)
        
        # Final channel count
        self.final_channels = channels[-1]
        
        # We'll compute the flattened size in forward pass lazily
        self._flatten_size = None
        
        # Linear layers for μ and log σ²
        self.fc_mu = None
        self.fc_logvar = None
        
    def _init_fc(self, flatten_size: int):
        """Initialize fully connected layers after first forward pass."""
        self.fc_mu = nn.Linear(flatten_size, self.latent_dim)
        self.fc_logvar = nn.Linear(flatten_size, self.latent_dim)
        
        # Move to same device as conv layers
        device = next(self.conv.parameters()).device
        self.fc_mu = self.fc_mu.to(device)
        self.fc_logvar = self.fc_logvar.to(device)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input to latent distribution parameters.
        
        Args:
            x: Input tensor of shape (B, 2, H, W) containing U and V fields
            
        Returns:
            Tuple of (μ, log σ²), each of shape (B, latent_dim)
        """
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        
        # Initialize FC layers on first forward pass
        if self.fc_mu is None:
            self._flatten_size = h.size(1)
            self._init_fc(self._flatten_size)
        
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar


class Decoder(nn.Module):
    """
    CNN decoder for BZ patterns.
    
    Maps latent vector z to reconstructed (U, V) fields.
    """
    
    def __init__(
        self,
        out_channels: int = 2,
        latent_dim: int = 32,
        base_channels: int = 32,
        num_layers: int = 4,
        output_size: Tuple[int, int] = (64, 64)
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.output_size = output_size
        self.num_layers = num_layers
        
        # Compute initial spatial size (after all upsampling)
        self.init_h = output_size[0] // (2 ** num_layers)
        self.init_w = output_size[1] // (2 ** num_layers)
        
        # Channel progression (reverse of encoder)
        channels = [base_channels * (2 ** i) for i in range(num_layers)][::-1]
        channels.append(out_channels)
        
        self.init_channels = channels[0]
        
        # Linear layer to initial spatial feature map
        self.fc = nn.Linear(latent_dim, self.init_channels * self.init_h * self.init_w)
        
        # Build transposed convolutional layers
        layers = []
        for i in range(num_layers):
            if i < num_layers - 1:
                layers.extend([
                    nn.ConvTranspose2d(channels[i], channels[i + 1], 4, stride=2, padding=1),
                    nn.BatchNorm2d(channels[i + 1]),
                    nn.ReLU(inplace=True)
                ])
            else:
                # Last layer: no batch norm, sigmoid activation for [0, 1] output
                layers.extend([
                    nn.ConvTranspose2d(channels[i], channels[i + 1], 4, stride=2, padding=1),
                    nn.Sigmoid()
                ])
        
        self.deconv = nn.Sequential(*layers)
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to reconstructed pattern.
        
        Args:
            z: Latent vector of shape (B, latent_dim)
            
        Returns:
            Reconstructed pattern of shape (B, 2, H, W)
        """
        h = self.fc(z)
        h = h.view(-1, self.init_channels, self.init_h, self.init_w)
        x_recon = self.deconv(h)
        return x_recon


class BetaVAE(nn.Module):
    """
    β-VAE for BZ patterns.
    
    Combines encoder and decoder with reparameterization trick.
    """
    
    def __init__(
        self,
        latent_dim: int = 32,
        beta: float = 4.0,
        base_channels: int = 32,
        num_layers: int = 4,
        input_size: Tuple[int, int] = (64, 64)
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.beta = beta
        self.input_size = input_size
        
        self.encoder = Encoder(
            in_channels=2,
            latent_dim=latent_dim,
            base_channels=base_channels,
            num_layers=num_layers
        )
        
        self.decoder = Decoder(
            out_channels=2,
            latent_dim=latent_dim,
            base_channels=base_channels,
            num_layers=num_layers,
            output_size=input_size
        )
        
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = μ + σ * ε, where ε ~ N(0, I).
        
        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            
        Returns:
            Sampled latent vector
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            # During inference, use mean (no sampling)
            return mu
    
    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through VAE.
        
        Args:
            x: Input tensor of shape (B, 2, H, W)
            
        Returns:
            Tuple of (reconstructed x, z, μ, log σ²)
        """
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, z, mu, logvar
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to latent vector (mean).
        
        Args:
            x: Input tensor of shape (B, 2, H, W)
            
        Returns:
            Latent vector z of shape (B, latent_dim)
        """
        mu, _ = self.encoder(x)
        return mu
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to pattern.
        
        Args:
            z: Latent vector of shape (B, latent_dim)
            
        Returns:
            Reconstructed pattern of shape (B, 2, H, W)
        """
        return self.decoder(z)
    
    def loss_function(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute β-VAE loss.
        
        Loss = Reconstruction Loss + β * KL Divergence
        
        Args:
            x: Original input
            x_recon: Reconstructed input
            mu: Latent mean
            logvar: Latent log variance
            
        Returns:
            Dictionary with loss components
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(x_recon, x, reduction='sum') / x.size(0)
        
        # KL divergence: KL(q(z|x) || N(0, I))
        # = -0.5 * sum(1 + log(σ²) - μ² - σ²)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        
        # Total loss with β weighting
        total_loss = recon_loss + self.beta * kl_loss
        
        return {
            'loss': total_loss,
            'recon_loss': recon_loss,
            'kl_loss': kl_loss
        }


class BZEncoderTrainer:
    """
    Trainer for the β-VAE encoder on BZ patterns.
    """
    
    def __init__(
        self,
        config: dict,
        vae: Optional[BetaVAE] = None
    ):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary
            vae: Optional pre-initialized VAE model
        """
        self.config = config
        vae_cfg = config['vae_bz']
        bz_cfg = config['bz']
        
        self.device = torch.device(
            config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu'
        )
        
        # Initialize VAE
        if vae is None:
            self.vae = BetaVAE(
                latent_dim=vae_cfg['latent_dim'],
                beta=vae_cfg['beta'],
                base_channels=vae_cfg['encoder_channels'][0],
                num_layers=len(vae_cfg['encoder_channels']),
                input_size=(bz_cfg['height'], bz_cfg['width'])
            ).to(self.device)
        else:
            self.vae = vae.to(self.device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.vae.parameters(),
            lr=vae_cfg['learning_rate']
        )
        
        # Training config
        self.batch_size = vae_cfg['batch_size']
        self.num_epochs = vae_cfg['num_epochs']
        
    def train_step(self, batch: torch.Tensor) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            batch: Batch of BZ patterns, shape (B, 2, H, W)
            
        Returns:
            Dictionary of loss values
        """
        self.vae.train()
        self.optimizer.zero_grad()
        
        batch = batch.to(self.device)
        x_recon, z, mu, logvar = self.vae(batch)
        
        losses = self.vae.loss_function(batch, x_recon, mu, logvar)
        losses['loss'].backward()
        
        self.optimizer.step()
        
        return {k: v.item() for k, v in losses.items()}
    
    def train_epoch(self, dataset: torch.Tensor) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            dataset: Full dataset of shape (N, 2, H, W)
            
        Returns:
            Average losses for the epoch
        """
        n_samples = dataset.size(0)
        n_batches = (n_samples + self.batch_size - 1) // self.batch_size
        
        # Shuffle
        perm = torch.randperm(n_samples)
        dataset = dataset[perm]
        
        epoch_losses = {'loss': 0.0, 'recon_loss': 0.0, 'kl_loss': 0.0}
        
        for i in range(n_batches):
            start = i * self.batch_size
            end = min(start + self.batch_size, n_samples)
            batch = dataset[start:end]
            
            losses = self.train_step(batch)
            for k in epoch_losses:
                epoch_losses[k] += losses[k]
        
        # Average
        for k in epoch_losses:
            epoch_losses[k] /= n_batches
        
        return epoch_losses
    
    def train(
        self,
        dataset: torch.Tensor,
        verbose: bool = True
    ) -> BetaVAE:
        """
        Full training loop.
        
        Args:
            dataset: Training data of shape (N, 2, H, W)
            verbose: Whether to print progress
            
        Returns:
            Trained VAE model
        """
        for epoch in range(self.num_epochs):
            losses = self.train_epoch(dataset)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.num_epochs}: "
                      f"Loss={losses['loss']:.4f}, "
                      f"Recon={losses['recon_loss']:.4f}, "
                      f"KL={losses['kl_loss']:.4f}")
        
        return self.vae


def prepare_bz_dataset(
    bz_generator,
    num_samples: int,
    device: str = "cuda",
    batch_size: int = 32
) -> torch.Tensor:
    """
    Generate a dataset of BZ patterns for VAE training.
    
    Uses batch generation for much faster dataset creation!
    
    Args:
        bz_generator: BZPatternGenerator instance
        num_samples: Number of patterns to generate
        device: Device to store dataset on
        batch_size: Batch size for parallel generation
        
    Returns:
        Dataset tensor of shape (N, 2, H, W)
    """
    from tqdm import tqdm
    
    patterns = []
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    print(f"Generating {num_samples} BZ patterns for VAE training (batch_size={batch_size})...")
    
    for i in tqdm(range(num_batches), desc="Generating batches"):
        current_batch_size = min(batch_size, num_samples - i * batch_size)
        U, V = bz_generator.generate_batch(current_batch_size)
        # Stack U and V as channels: (B, 2, H, W)
        pattern = torch.cat([U, V], dim=1)
        patterns.append(pattern)
    
    dataset = torch.cat(patterns, dim=0)[:num_samples]  # Trim to exact size
    return dataset


if __name__ == "__main__":
    # Quick test
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create a small test VAE
    vae = BetaVAE(
        latent_dim=32,
        beta=4.0,
        base_channels=32,
        num_layers=4,
        input_size=(64, 64)
    ).to(device)
    
    # Test forward pass with random input
    x = torch.randn(4, 2, 64, 64, device=device)
    x_recon, z, mu, logvar = vae(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Reconstruction shape: {x_recon.shape}")
    print(f"Latent shape: {z.shape}")
    print(f"Mu shape: {mu.shape}")
    
    # Test loss
    losses = vae.loss_function(x, x_recon, mu, logvar)
    print(f"Loss: {losses['loss'].item():.4f}")
    print(f"Recon loss: {losses['recon_loss'].item():.4f}")
    print(f"KL loss: {losses['kl_loss'].item():.4f}")
