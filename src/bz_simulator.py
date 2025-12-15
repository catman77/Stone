"""
Gray-Scott Reaction-Diffusion Simulator
=======================================

GPU-accelerated simulation of the Gray-Scott model, which produces
patterns similar to the Belousov-Zhabotinsky reaction.

The model equations:
    ∂U/∂t = Du·∇²U - U·V² + F·(1-U)
    ∂V/∂t = Dv·∇²V + U·V² - (F+k)·V

Where:
    U, V: concentrations of two chemical species
    Du, Dv: diffusion coefficients
    F: feed rate (replenishment of U)
    k: kill rate (removal of V)

Different (F, k) values produce different pattern types:
    - Mitosis: F=0.0367, k=0.0649
    - Coral: F=0.0545, k=0.062
    - Spirals: F=0.018, k=0.051
    - Spots: F=0.03, k=0.062
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional, List
import numpy as np


class GrayScottSimulator:
    """
    GPU-accelerated Gray-Scott reaction-diffusion simulator.
    
    Uses convolution-based Laplacian for efficient GPU computation.
    Supports batch simulation for multiple patterns simultaneously.
    """
    
    def __init__(
        self,
        height: int = 64,
        width: int = 64,
        Du: float = 0.16,
        Dv: float = 0.08,
        F_rate: float = 0.0367,
        k_rate: float = 0.0649,
        dt: float = 1.0,
        device: str = "cuda",
        batch_size: int = 1
    ):
        """
        Initialize the simulator.
        
        Args:
            height: Grid height
            width: Grid width
            Du: Diffusion coefficient for U
            Dv: Diffusion coefficient for V
            F_rate: Feed rate
            k_rate: Kill rate
            dt: Time step
            device: 'cuda' or 'cpu'
            batch_size: Number of patterns to simulate in parallel
        """
        self.height = height
        self.width = width
        self.Du = Du
        self.Dv = Dv
        self.F = F_rate
        self.k = k_rate
        self.dt = dt
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        
        # Laplacian kernel for discrete approximation of ∇²
        # Using 5-point stencil: [-1, 4, -1] cross pattern
        laplacian_kernel = torch.tensor([
            [0.0, 1.0, 0.0],
            [1.0, -4.0, 1.0],
            [0.0, 1.0, 0.0]
        ], dtype=torch.float32, device=self.device)
        
        # Reshape for conv2d: (out_channels, in_channels, H, W)
        self.laplacian_kernel = laplacian_kernel.view(1, 1, 3, 3)
        
        # Initialize state
        self.U: Optional[torch.Tensor] = None
        self.V: Optional[torch.Tensor] = None
        
    def _laplacian(self, field: torch.Tensor) -> torch.Tensor:
        """
        Compute discrete Laplacian using convolution.
        Uses circular padding for periodic boundary conditions.
        
        Args:
            field: Tensor of shape (B, 1, H, W)
            
        Returns:
            Laplacian of the field, same shape as input
        """
        # Circular padding for periodic boundaries
        padded = F.pad(field, (1, 1, 1, 1), mode='circular')
        # Use groups=batch_size for parallel processing
        batch = field.size(0)
        if batch > 1:
            # Expand kernel for batched conv
            kernel = self.laplacian_kernel.expand(batch, 1, 3, 3)
            return F.conv2d(padded, self.laplacian_kernel)
        return F.conv2d(padded, self.laplacian_kernel)
    
    def initialize(
        self,
        perturbation_kernels: Optional[torch.Tensor] = None,
        perturbation_amplitudes: Optional[torch.Tensor] = None,
        noise_scale: float = 0.05,
        batch_size: int = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize the concentration fields.
        
        Default initialization:
        - U = 1 everywhere (equilibrium)
        - V = 0 everywhere (no reactant)
        - Add localized perturbations to seed pattern formation
        
        Args:
            perturbation_kernels: Pre-defined 2D Gaussian kernels, shape (K, H, W)
            perturbation_amplitudes: Amplitudes for each kernel:
                - shape (K,) for single pattern
                - shape (B, K) for batch of patterns
            noise_scale: Scale of random noise to add
            batch_size: Override batch size (default: self.batch_size)
            
        Returns:
            Tuple of (U, V) tensors, each shape (B, 1, H, W)
        """
        B = batch_size or self.batch_size
        
        # Base state: U=1, V=0 (uniform equilibrium)
        self.U = torch.ones(B, 1, self.height, self.width, device=self.device)
        self.V = torch.zeros(B, 1, self.height, self.width, device=self.device)
        
        # Add small random noise
        self.U = self.U + noise_scale * torch.randn_like(self.U)
        self.V = self.V + noise_scale * torch.randn_like(self.V) * 0.5
        
        # Add localized perturbations (seeds for pattern formation)
        if perturbation_kernels is not None and perturbation_amplitudes is not None:
            if perturbation_amplitudes.dim() == 1:
                # Single set of amplitudes - broadcast to batch
                for kernel, amp in zip(perturbation_kernels, perturbation_amplitudes):
                    self.V = self.V + amp * kernel.view(1, 1, self.height, self.width)
            else:
                # Batch of amplitudes: (B, K)
                for k, kernel in enumerate(perturbation_kernels):
                    amp = perturbation_amplitudes[:, k].view(B, 1, 1, 1)
                    self.V = self.V + amp * kernel.view(1, 1, self.height, self.width)
        else:
            # Default: central square perturbation
            center_h, center_w = self.height // 2, self.width // 2
            size = max(4, self.height // 8)
            h_start = center_h - size // 2
            h_end = center_h + size // 2
            w_start = center_w - size // 2
            w_end = center_w + size // 2
            
            self.U[:, :, h_start:h_end, w_start:w_end] = 0.5
            self.V[:, :, h_start:h_end, w_start:w_end] = 0.25
        
        # Clamp to valid range
        self.U = torch.clamp(self.U, 0.0, 1.0)
        self.V = torch.clamp(self.V, 0.0, 1.0)
        
        return self.U.clone(), self.V.clone()
    
    def step(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform one time step of the simulation.
        
        Uses forward Euler integration:
            U_new = U + dt * (Du*∇²U - U*V² + F*(1-U))
            V_new = V + dt * (Dv*∇²V + U*V² - (F+k)*V)
        
        Returns:
            Tuple of (U, V) tensors after the step
        """
        if self.U is None or self.V is None:
            raise RuntimeError("Simulator not initialized. Call initialize() first.")
        
        # Compute Laplacians
        lap_U = self._laplacian(self.U)
        lap_V = self._laplacian(self.V)
        
        # Reaction term: U*V²
        UVV = self.U * self.V * self.V
        
        # Update equations
        dU = self.Du * lap_U - UVV + self.F * (1.0 - self.U)
        dV = self.Dv * lap_V + UVV - (self.F + self.k) * self.V
        
        # Forward Euler step
        self.U = self.U + self.dt * dU
        self.V = self.V + self.dt * dV
        
        # Clamp to valid range (optional, for numerical stability)
        self.U = torch.clamp(self.U, 0.0, 1.0)
        self.V = torch.clamp(self.V, 0.0, 1.0)
        
        return self.U, self.V
    
    def simulate(
        self,
        steps: int,
        save_interval: int = 1
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Run simulation for multiple steps.
        
        Args:
            steps: Number of simulation steps
            save_interval: Save state every N steps
            
        Returns:
            List of (U, V) tuples at saved intervals
        """
        trajectory = []
        
        for i in range(steps):
            self.step()
            
            if (i + 1) % save_interval == 0:
                trajectory.append((self.U.clone(), self.V.clone()))
        
        return trajectory
    
    def get_state(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get current (U, V) state."""
        if self.U is None or self.V is None:
            raise RuntimeError("Simulator not initialized.")
        return self.U.clone(), self.V.clone()
    
    def set_state(self, U: torch.Tensor, V: torch.Tensor):
        """Set (U, V) state."""
        self.U = U.to(self.device)
        self.V = V.to(self.device)


def create_perturbation_kernels(
    height: int,
    width: int,
    num_kernels: int,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Create a set of Gaussian perturbation kernels at random positions.
    
    Args:
        height: Grid height
        width: Grid width
        num_kernels: Number of kernels to create
        device: Device to create tensors on
        
    Returns:
        Tensor of shape (num_kernels, height, width)
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    kernels = torch.zeros(num_kernels, height, width, device=device)
    
    # Create coordinate grids
    y = torch.arange(height, device=device).float()
    x = torch.arange(width, device=device).float()
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    for i in range(num_kernels):
        # Random center position
        cy = np.random.randint(height // 4, 3 * height // 4)
        cx = np.random.randint(width // 4, 3 * width // 4)
        
        # Random sigma (size)
        sigma = np.random.uniform(height / 20, height / 8)
        
        # Gaussian kernel
        gaussian = torch.exp(-((yy - cy)**2 + (xx - cx)**2) / (2 * sigma**2))
        kernels[i] = gaussian / gaussian.max()
    
    return kernels


def generate_bz_pattern(
    config: dict,
    perturbation_amplitudes: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a single BZ pattern with given or random perturbations.
    
    Args:
        config: Configuration dictionary with BZ parameters
        perturbation_amplitudes: If provided, use these amplitudes.
                                 If None, sample random amplitudes.
    
    Returns:
        Final (U, V) state tuple, each tensor shape (1, 1, H, W)
    """
    bz_cfg = config['bz']
    device = config.get('device', 'cuda')
    
    # Create simulator
    sim = GrayScottSimulator(
        height=bz_cfg['height'],
        width=bz_cfg['width'],
        Du=bz_cfg['Du'],
        Dv=bz_cfg['Dv'],
        F_rate=bz_cfg['F'],
        k_rate=bz_cfg['k'],
        dt=bz_cfg['dt'],
        device=device
    )
    
    # Create perturbation kernels
    kernels = create_perturbation_kernels(
        bz_cfg['height'],
        bz_cfg['width'],
        bz_cfg['num_perturbation_kernels'],
        device=device
    )
    
    # Sample or use provided amplitudes
    if perturbation_amplitudes is None:
        perturbation_amplitudes = torch.rand(
            bz_cfg['num_perturbation_kernels'],
            device=device
        ) * 0.5 - 0.25  # Range [-0.25, 0.25]
    
    # Initialize with perturbations
    sim.initialize(
        perturbation_kernels=kernels,
        perturbation_amplitudes=perturbation_amplitudes,
        noise_scale=bz_cfg['init_noise_scale']
    )
    
    # Run simulation
    total_steps = bz_cfg['steps_per_frame'] * bz_cfg['total_frames']
    sim.simulate(total_steps)
    
    return sim.get_state()


class BZPatternGenerator:
    """
    Generator for batches of BZ patterns.
    
    Manages perturbation kernels and provides efficient batch generation.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the generator.
        
        Args:
            config: Full configuration dictionary
        """
        self.config = config
        self.bz_cfg = config['bz']
        self.device = torch.device(
            config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu'
        )
        
        # Create fixed set of perturbation kernels
        self.kernels = create_perturbation_kernels(
            self.bz_cfg['height'],
            self.bz_cfg['width'],
            self.bz_cfg['num_perturbation_kernels'],
            device=self.device
        )
        
        # Create simulator instance
        self.sim = GrayScottSimulator(
            height=self.bz_cfg['height'],
            width=self.bz_cfg['width'],
            Du=self.bz_cfg['Du'],
            Dv=self.bz_cfg['Dv'],
            F_rate=self.bz_cfg['F'],
            k_rate=self.bz_cfg['k'],
            dt=self.bz_cfg['dt'],
            device=self.device
        )
    
    def generate(
        self,
        amplitudes: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a single BZ pattern.
        
        Args:
            amplitudes: Optional tensor of shape (num_kernels,) for perturbation
                       amplitudes. If None, random amplitudes are sampled.
        
        Returns:
            Tuple of (U, V) tensors, each shape (1, 1, H, W)
        """
        if amplitudes is None:
            amplitudes = torch.rand(
                self.bz_cfg['num_perturbation_kernels'],
                device=self.device
            ) * 0.5 - 0.25
        
        # Initialize and run
        self.sim.initialize(
            perturbation_kernels=self.kernels,
            perturbation_amplitudes=amplitudes,
            noise_scale=self.bz_cfg['init_noise_scale']
        )
        
        total_steps = self.bz_cfg['steps_per_frame'] * self.bz_cfg['total_frames']
        self.sim.simulate(total_steps)
        
        return self.sim.get_state()
    
    def generate_batch(
        self,
        batch_size: int,
        amplitudes_batch: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a batch of BZ patterns using TRUE PARALLEL simulation.
        
        This is much faster than sequential generation!
        
        Args:
            batch_size: Number of patterns to generate
            amplitudes_batch: Optional tensor of shape (B, num_kernels)
            
        Returns:
            Tuple of (U, V) tensors, each shape (B, 1, H, W)
        """
        # Generate batch of random amplitudes if not provided
        if amplitudes_batch is None:
            amplitudes_batch = torch.rand(
                batch_size,
                self.bz_cfg['num_perturbation_kernels'],
                device=self.device
            ) * 0.5 - 0.25
        
        # Create batch simulator
        batch_sim = GrayScottSimulator(
            height=self.bz_cfg['height'],
            width=self.bz_cfg['width'],
            Du=self.bz_cfg['Du'],
            Dv=self.bz_cfg['Dv'],
            F_rate=self.bz_cfg['F'],
            k_rate=self.bz_cfg['k'],
            dt=self.bz_cfg['dt'],
            device=self.device,
            batch_size=batch_size
        )
        
        # Initialize with batch amplitudes
        batch_sim.initialize(
            perturbation_kernels=self.kernels,
            perturbation_amplitudes=amplitudes_batch,
            noise_scale=self.bz_cfg['init_noise_scale'],
            batch_size=batch_size
        )
        
        # Run simulation
        total_steps = self.bz_cfg['steps_per_frame'] * self.bz_cfg['total_frames']
        batch_sim.simulate(total_steps)
        
        return batch_sim.get_state()


if __name__ == "__main__":
    # Quick test
    import time
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create simulator
    sim = GrayScottSimulator(
        height=64,
        width=64,
        device=device
    )
    
    # Initialize
    sim.initialize()
    
    # Time the simulation
    start = time.time()
    trajectory = sim.simulate(steps=5000, save_interval=100)
    elapsed = time.time() - start
    
    print(f"Simulated 5000 steps in {elapsed:.2f}s")
    print(f"Saved {len(trajectory)} frames")
    print(f"Final U range: [{trajectory[-1][0].min():.4f}, {trajectory[-1][0].max():.4f}]")
    print(f"Final V range: [{trajectory[-1][1].min():.4f}, {trajectory[-1][1].max():.4f}]")
