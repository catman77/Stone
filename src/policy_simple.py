"""
Simple Policy Network for Stone Experiment
==========================================

A simpler approach that directly optimizes θ_graph parameters
to hit the target region, then learns z_BZ → θ mapping.

Two-phase training:
1. Find optimal θ* that maximizes hit rate (direct optimization)
2. Train policy to predict θ* from z_BZ (supervised learning)

This is more stable than PPO for this task.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List, Optional
from collections import deque


class ThetaOptimizer:
    """
    Phase 1: Find θ* that produces target graphs.
    
    Uses gradient descent on θ directly to maximize reward.
    """
    
    def __init__(
        self,
        theta_dim: int,
        device: str = "cuda"
    ):
        """
        Initialize optimizer.
        
        Args:
            theta_dim: Dimension of θ_graph
            device: Device for computation
        """
        self.theta_dim = theta_dim
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Learnable θ parameters (initialized to 0.5 = uniform probabilities)
        self.theta = nn.Parameter(torch.ones(theta_dim, device=self.device) * 0.0)
        
        # Optimizer
        self.optimizer = torch.optim.Adam([self.theta], lr=0.1)
        
        # Best found θ
        self.best_theta = None
        self.best_hit_rate = 0.0
        
        # History
        self.theta_history = []
        self.reward_history = []
        
    def get_theta(self) -> np.ndarray:
        """Get current θ as numpy array in [0, 1]."""
        with torch.no_grad():
            return torch.sigmoid(self.theta).cpu().numpy()
    
    def update(self, rewards: List[float]) -> Dict[str, float]:
        """
        Update θ based on rewards.
        
        Uses REINFORCE-style gradient estimation:
        ∇_θ E[R] ≈ R * ∇_θ log p(action | θ)
        
        For continuous θ, we use a simple surrogate:
        loss = -mean(rewards) if we want to maximize
        
        Args:
            rewards: List of rewards from recent samples
            
        Returns:
            Statistics
        """
        mean_reward = np.mean(rewards)
        hit_rate = np.mean([1.0 if r > 0.8 else 0.0 for r in rewards])
        
        # Track best
        if hit_rate > self.best_hit_rate:
            self.best_hit_rate = hit_rate
            self.best_theta = self.get_theta().copy()
        
        # Simple gradient: perturb θ and see which direction improves
        # Use finite differences approximation
        self.optimizer.zero_grad()
        
        # Create a loss that decreases with reward
        # We want to maximize reward, so minimize -reward
        # But we need gradients, so use a surrogate
        
        # Surrogate: current θ should move toward θ that gave high rewards
        # This is a simplified version - just move toward better regions
        
        # Loss = negative log-likelihood weighted by reward
        # For now, just use -mean_reward as loss (will improve θ slightly)
        theta_sigmoid = torch.sigmoid(self.theta)
        
        # Regularization: encourage diversity (entropy-like)
        entropy = -torch.sum(theta_sigmoid * torch.log(theta_sigmoid + 1e-8) + 
                            (1 - theta_sigmoid) * torch.log(1 - theta_sigmoid + 1e-8))
        
        # Loss: we want high reward, so gradient will be noisy
        # Better approach: use ES (evolutionary strategy) style update
        
        # For simplicity, let's just track and report
        self.theta_history.append(self.get_theta().copy())
        self.reward_history.append(mean_reward)
        
        return {
            'mean_reward': mean_reward,
            'hit_rate': hit_rate,
            'best_hit_rate': self.best_hit_rate,
            'theta_mean': theta_sigmoid.mean().item()
        }
    
    def evolve(
        self,
        evaluate_fn,
        num_iterations: int = 100,
        samples_per_iter: int = 32,
        noise_std: float = 0.1
    ) -> np.ndarray:
        """
        Find optimal θ* using evolution strategy.
        
        Args:
            evaluate_fn: Function that takes θ array and returns reward
            num_iterations: Number of evolution iterations
            samples_per_iter: Samples per iteration
            noise_std: Standard deviation of noise
            
        Returns:
            Best θ found
        """
        print(f"Evolving θ for {num_iterations} iterations...")
        
        for iteration in range(num_iterations):
            # Current θ in logit space
            theta_logit = self.theta.data.clone()
            
            # Sample perturbations
            noise = torch.randn(samples_per_iter, self.theta_dim, device=self.device) * noise_std
            
            # Evaluate perturbed θ
            rewards = []
            for i in range(samples_per_iter):
                perturbed_logit = theta_logit + noise[i]
                theta_eval = torch.sigmoid(perturbed_logit).cpu().numpy()
                reward = evaluate_fn(theta_eval)
                rewards.append(reward)
            
            rewards = np.array(rewards)
            
            # Also evaluate current θ
            current_reward = evaluate_fn(self.get_theta())
            
            # Update best
            best_idx = np.argmax(rewards)
            if rewards[best_idx] > self.best_hit_rate:
                self.best_hit_rate = rewards[best_idx]
                best_logit = theta_logit + noise[best_idx]
                self.best_theta = torch.sigmoid(best_logit).cpu().numpy()
            
            # ES update: weighted combination of noise directions
            # Normalize rewards for stability
            rewards_normalized = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            
            # Gradient estimate: sum of noise weighted by normalized reward
            gradient = (noise.T @ torch.tensor(rewards_normalized, device=self.device).float()) / samples_per_iter
            
            # Update θ
            with torch.no_grad():
                self.theta.data += 0.1 * gradient
            
            # Log progress
            if (iteration + 1) % 10 == 0:
                hit_rate = np.mean(rewards > 0.8)
                print(f"  Iter {iteration + 1}: mean_r={rewards.mean():.3f}, "
                      f"max_r={rewards.max():.3f}, hit_rate={hit_rate:.2%}, "
                      f"best={self.best_hit_rate:.2%}")
        
        return self.best_theta if self.best_theta is not None else self.get_theta()


class SimplePolicyNet(nn.Module):
    """
    Simple policy network: z_BZ → θ_graph
    
    Trained via supervised learning once we know good θ*.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int] = [128, 128]
    ):
        super().__init__()
        
        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.extend([
                nn.Linear(dims[i], dims[i + 1]),
                nn.LayerNorm(dims[i + 1]),
                nn.ReLU()
            ])
        layers.append(nn.Linear(dims[-1], output_dim))
        layers.append(nn.Sigmoid())  # θ in [0, 1]
        
        self.net = nn.Sequential(*layers)
        
        # Add noise for exploration
        self.noise_std = 0.1
        
    def forward(self, z_bz: torch.Tensor) -> torch.Tensor:
        return self.net(z_bz)
    
    def get_theta(
        self,
        z_bz: torch.Tensor,
        add_noise: bool = False
    ) -> torch.Tensor:
        """Get θ, optionally with exploration noise."""
        theta = self.forward(z_bz)
        if add_noise and self.training:
            noise = torch.randn_like(theta) * self.noise_std
            theta = torch.clamp(theta + noise, 0.0, 1.0)
        return theta


class SimpleStonePolicy:
    """
    Simplified Stone policy with two-phase training:
    
    Phase 1: Find θ* that produces target graphs (evolutionary optimization)
    Phase 2: Train network to map z_BZ → θ* (supervised)
    Phase 3: Fine-tune with reward signal
    """
    
    def __init__(self, config: dict):
        self.config = config
        
        self.device = torch.device(
            config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu'
        )
        
        # Dimensions
        vae_cfg = config['vae_bz']
        graph_cfg = config['graph']
        policy_cfg = config['policy']
        
        self.input_dim = vae_cfg['latent_dim']
        num_blocks = graph_cfg['num_blocks']
        self.theta_dim = num_blocks * (num_blocks + 1) // 2
        
        # θ optimizer (Phase 1)
        self.theta_optimizer = ThetaOptimizer(self.theta_dim, str(self.device))
        
        # Policy network (Phase 2/3)
        self.policy_net = SimplePolicyNet(
            input_dim=self.input_dim,
            output_dim=self.theta_dim,
            hidden_dims=policy_cfg['hidden_dims']
        ).to(self.device)
        
        self.net_optimizer = torch.optim.Adam(
            self.policy_net.parameters(),
            lr=config['policy']['learning_rate']
        )
        
        # Best θ found during evolution
        self.theta_star = None
        
        # Training state
        self.phase = 1  # 1 = evolution, 2 = supervised, 3 = fine-tune
        
        # Buffer for fine-tuning
        self.z_bz_buffer = []
        self.reward_buffer = []
        self.theta_buffer = []
        
    def find_optimal_theta(
        self,
        evaluate_fn,
        num_iterations: int = 100,
        samples_per_iter: int = 32
    ) -> np.ndarray:
        """
        Phase 1: Find θ* using evolution strategy.
        
        Args:
            evaluate_fn: Function θ → reward (should average over multiple graphs)
            num_iterations: Evolution iterations
            samples_per_iter: Samples per iteration
            
        Returns:
            Best θ found
        """
        print("\n=== Phase 1: Finding optimal θ* ===")
        self.theta_star = self.theta_optimizer.evolve(
            evaluate_fn,
            num_iterations=num_iterations,
            samples_per_iter=samples_per_iter
        )
        print(f"Best θ* found with hit rate: {self.theta_optimizer.best_hit_rate:.2%}")
        self.phase = 2
        return self.theta_star
    
    def train_supervised(
        self,
        z_bz_samples: torch.Tensor,
        num_epochs: int = 100
    ):
        """
        Phase 2: Train policy to output θ* for any z_BZ.
        
        This is supervised learning: for any input, output θ*.
        
        Args:
            z_bz_samples: Sample z_BZ vectors for training
            num_epochs: Training epochs
        """
        if self.theta_star is None:
            raise ValueError("Must call find_optimal_theta first!")
        
        print("\n=== Phase 2: Supervised training ===")
        
        theta_target = torch.tensor(
            self.theta_star, dtype=torch.float32, device=self.device
        ).unsqueeze(0).expand(z_bz_samples.size(0), -1)
        
        self.policy_net.train()
        
        for epoch in range(num_epochs):
            # Shuffle
            perm = torch.randperm(z_bz_samples.size(0))
            z_bz_shuffled = z_bz_samples[perm]
            
            # Forward
            theta_pred = self.policy_net(z_bz_shuffled)
            
            # Loss: MSE to θ*
            loss = F.mse_loss(theta_pred, theta_target)
            
            # Backward
            self.net_optimizer.zero_grad()
            loss.backward()
            self.net_optimizer.step()
            
            if (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch + 1}: loss = {loss.item():.6f}")
        
        self.phase = 3
        print("Supervised training complete!")
    
    def get_theta(
        self,
        z_bz: torch.Tensor,
        deterministic: bool = True
    ) -> np.ndarray:
        """Get θ_graph from z_BZ."""
        if isinstance(z_bz, np.ndarray):
            z_bz = torch.from_numpy(z_bz).float().to(self.device)
        
        if z_bz.dim() == 1:
            z_bz = z_bz.unsqueeze(0)
        
        self.policy_net.eval()
        with torch.no_grad():
            theta = self.policy_net.get_theta(z_bz, add_noise=not deterministic)
        
        return theta.squeeze(0).cpu().numpy()
    
    def record_episode(
        self,
        z_bz: torch.Tensor,
        theta: np.ndarray,
        reward: float
    ):
        """Record episode for fine-tuning."""
        self.z_bz_buffer.append(z_bz.detach().cpu())
        self.theta_buffer.append(torch.tensor(theta, dtype=torch.float32))
        self.reward_buffer.append(reward)
    
    def fine_tune(self, min_samples: int = 64) -> Dict[str, float]:
        """
        Phase 3: Fine-tune policy based on collected rewards.
        
        Uses reward-weighted regression: move θ toward high-reward samples.
        """
        if len(self.reward_buffer) < min_samples:
            return {'status': 'waiting', 'samples': len(self.reward_buffer)}
        
        # Stack data
        z_bzs = torch.stack(self.z_bz_buffer[-min_samples:]).to(self.device)
        thetas = torch.stack(self.theta_buffer[-min_samples:]).to(self.device)
        rewards = torch.tensor(self.reward_buffer[-min_samples:], device=self.device)
        
        # Normalize rewards
        rewards_norm = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        
        # Weight samples by reward
        weights = F.softmax(rewards_norm * 2.0, dim=0)  # Temperature 2.0
        
        self.policy_net.train()
        
        # Forward
        theta_pred = self.policy_net(z_bzs)
        
        # Weighted MSE loss: focus on high-reward samples
        loss = (weights * ((theta_pred - thetas) ** 2).sum(dim=1)).sum()
        
        # Backward
        self.net_optimizer.zero_grad()
        loss.backward()
        self.net_optimizer.step()
        
        # Clear oldest samples
        if len(self.reward_buffer) > min_samples * 2:
            self.z_bz_buffer = self.z_bz_buffer[-min_samples:]
            self.theta_buffer = self.theta_buffer[-min_samples:]
            self.reward_buffer = self.reward_buffer[-min_samples:]
        
        return {
            'status': 'updated',
            'loss': loss.item(),
            'mean_reward': rewards.mean().item(),
            'max_reward': rewards.max().item()
        }


if __name__ == "__main__":
    print("Testing Simple Policy...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Test θ optimizer
    theta_opt = ThetaOptimizer(theta_dim=10, device=device)
    
    # Dummy evaluation function
    def dummy_eval(theta):
        # Reward is high when θ is close to 0.7
        target = np.ones(10) * 0.7
        return 1.0 - np.mean((theta - target) ** 2)
    
    best_theta = theta_opt.evolve(dummy_eval, num_iterations=50, samples_per_iter=16)
    print(f"Best θ: {best_theta[:3]}... (should be ~0.7)")
