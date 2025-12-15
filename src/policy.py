"""
PPO Policy Network - The Philosophical Stone
=============================================

Policy network π_Φ that maps BZ pattern embeddings z_BZ to
graph generation parameters θ_graph.

This is the "Stone" - the learned mapping that transforms
stochastic patterns from one domain (BZ reaction) into
controlled probability distributions in another domain (graphs).

Uses Proximal Policy Optimization (PPO) for stable training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from typing import Dict, Tuple, List, Optional
from collections import deque


class ActorCritic(nn.Module):
    """
    Combined Actor-Critic network for PPO.
    
    Actor: π_Φ(θ_graph | z_BZ) - policy for graph generation parameters
    Critic: V(z_BZ) - value function for baseline
    """
    
    def __init__(
        self,
        input_dim: int,      # z_BZ dimension
        output_dim: int,     # θ_graph dimension
        hidden_dims: List[int] = [128, 128],
        log_std_init: float = -0.5
    ):
        """
        Initialize the network.
        
        Args:
            input_dim: Dimension of input (z_BZ)
            output_dim: Dimension of output (θ_graph)
            hidden_dims: List of hidden layer dimensions
            log_std_init: Initial value for log standard deviation
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Shared feature extractor
        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.extend([
                nn.Linear(dims[i], dims[i + 1]),
                nn.LayerNorm(dims[i + 1]),
                nn.ReLU()
            ])
        self.shared = nn.Sequential(*layers)
        
        # Actor head: outputs mean of action distribution
        self.actor_mean = nn.Linear(hidden_dims[-1], output_dim)
        
        # Learnable log standard deviation (state-independent)
        self.actor_log_std = nn.Parameter(
            torch.ones(output_dim) * log_std_init
        )
        
        # Critic head: outputs state value
        self.critic = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1] // 2),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1] // 2, 1)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        
        # Smaller initialization for output layers
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        
    def forward(
        self,
        z_bz: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            z_bz: BZ pattern embedding of shape (B, input_dim)
            
        Returns:
            Tuple of (action_mean, action_log_std, value)
        """
        features = self.shared(z_bz)
        
        # Actor outputs
        action_mean = self.actor_mean(features)
        # Apply sigmoid to keep means in [0, 1] for probabilities
        action_mean = torch.sigmoid(action_mean)
        
        # Expand log_std to batch size
        action_log_std = self.actor_log_std.expand_as(action_mean)
        
        # Critic output
        value = self.critic(features)
        
        return action_mean, action_log_std, value
    
    def get_action(
        self,
        z_bz: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.
        
        Args:
            z_bz: BZ pattern embedding
            deterministic: If True, return mean action
            
        Returns:
            Tuple of (action, log_prob, value)
        """
        action_mean, action_log_std, value = self.forward(z_bz)
        
        if deterministic:
            action = action_mean
            # Log prob for deterministic action (point mass)
            log_prob = torch.zeros(z_bz.size(0), device=z_bz.device)
        else:
            # Sample from Gaussian
            std = torch.exp(action_log_std)
            dist = Normal(action_mean, std)
            action = dist.sample()
            
            # Clamp action to [0, 1]
            action = torch.clamp(action, 0.0, 1.0)
            
            # Log probability
            log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, value.squeeze(-1)
    
    def evaluate_action(
        self,
        z_bz: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate action under current policy.
        
        Args:
            z_bz: BZ pattern embedding
            action: Action to evaluate
            
        Returns:
            Tuple of (log_prob, value, entropy)
        """
        action_mean, action_log_std, value = self.forward(z_bz)
        
        std = torch.exp(action_log_std)
        dist = Normal(action_mean, std)
        
        # Log probability
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        # Entropy
        entropy = dist.entropy().sum(dim=-1)
        
        return log_prob, value.squeeze(-1), entropy


class RolloutBuffer:
    """
    Buffer for storing rollout data for PPO training.
    """
    
    def __init__(self, buffer_size: int, device: str = "cuda"):
        """
        Initialize buffer.
        
        Args:
            buffer_size: Maximum number of transitions to store
            device: Device to store tensors on
        """
        self.buffer_size = buffer_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        self.z_bzs = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        
        self.position = 0
        
    def add(
        self,
        z_bz: torch.Tensor,
        action: torch.Tensor,
        reward: float,
        value: float,
        log_prob: float,
        done: bool = True  # Each episode is single step
    ):
        """Add a transition to the buffer."""
        self.z_bzs.append(z_bz.detach())
        self.actions.append(action.detach())
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
        self.position += 1
    
    def clear(self):
        """Clear the buffer."""
        self.z_bzs = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        self.position = 0
    
    def compute_returns_and_advantages(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        last_value: float = 0.0
    ):
        """
        Compute returns and GAE advantages.
        
        Args:
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            last_value: Value of last state (for incomplete episodes)
        """
        n = len(self.rewards)
        
        self.returns = []
        self.advantages = []
        
        # GAE calculation
        gae = 0
        for t in reversed(range(n)):
            if t == n - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]
            
            delta = self.rewards[t] + gamma * next_value * (1 - self.dones[t]) - self.values[t]
            gae = delta + gamma * gae_lambda * (1 - self.dones[t]) * gae
            
            self.returns.insert(0, gae + self.values[t])
            self.advantages.insert(0, gae)
        
        # Convert to tensors
        self.returns = torch.tensor(self.returns, dtype=torch.float32, device=self.device)
        self.advantages = torch.tensor(self.advantages, dtype=torch.float32, device=self.device)
        
        # Normalize advantages
        if len(self.advantages) > 1:
            self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)
    
    def get_batches(
        self,
        batch_size: int
    ):
        """
        Generate random mini-batches.
        
        Args:
            batch_size: Size of each batch
            
        Yields:
            Dictionary with batch data
        """
        n = len(self.rewards)
        indices = np.random.permutation(n)
        
        # Stack all data
        z_bzs = torch.stack(self.z_bzs)
        actions = torch.stack(self.actions)
        old_log_probs = torch.tensor(self.log_probs, dtype=torch.float32, device=self.device)
        
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_indices = indices[start:end]
            
            yield {
                'z_bz': z_bzs[batch_indices],
                'action': actions[batch_indices],
                'old_log_prob': old_log_probs[batch_indices],
                'return': self.returns[batch_indices],
                'advantage': self.advantages[batch_indices]
            }


class PPOTrainer:
    """
    PPO trainer for the Stone policy.
    """
    
    def __init__(
        self,
        config: dict,
        actor_critic: Optional[ActorCritic] = None
    ):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary
            actor_critic: Optional pre-initialized network
        """
        self.config = config
        policy_cfg = config['policy']
        vae_cfg = config['vae_bz']
        graph_cfg = config['graph']
        
        self.device = torch.device(
            config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu'
        )
        
        # Compute dimensions
        input_dim = vae_cfg['latent_dim']  # z_BZ dimension
        num_blocks = graph_cfg['num_blocks']
        output_dim = num_blocks * (num_blocks + 1) // 2  # θ_graph dimension
        
        if actor_critic is None:
            self.actor_critic = ActorCritic(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dims=policy_cfg['hidden_dims']
            ).to(self.device)
        else:
            self.actor_critic = actor_critic.to(self.device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.actor_critic.parameters(),
            lr=policy_cfg['learning_rate']
        )
        
        # PPO hyperparameters
        self.gamma = policy_cfg['gamma']
        self.gae_lambda = policy_cfg['gae_lambda']
        self.clip_epsilon = policy_cfg['clip_epsilon']
        self.value_coef = policy_cfg['value_coef']
        self.entropy_coef = policy_cfg['entropy_coef']
        self.num_epochs = policy_cfg['num_epochs_per_update']
        self.batch_size = policy_cfg['batch_size']
        self.max_grad_norm = policy_cfg['max_grad_norm']
        
        # Rollout buffer
        self.buffer = RolloutBuffer(buffer_size=1000, device=self.device)
        
        # Training statistics
        self.stats = {
            'policy_loss': deque(maxlen=100),
            'value_loss': deque(maxlen=100),
            'entropy': deque(maxlen=100),
            'kl_div': deque(maxlen=100)
        }
    
    def select_action(
        self,
        z_bz: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, float, float]:
        """
        Select action using current policy.
        
        Args:
            z_bz: BZ pattern embedding
            deterministic: Whether to use deterministic action
            
        Returns:
            Tuple of (action, log_prob, value)
        """
        self.actor_critic.eval()
        with torch.no_grad():
            if z_bz.dim() == 1:
                z_bz = z_bz.unsqueeze(0)
            
            action, log_prob, value = self.actor_critic.get_action(z_bz, deterministic)
        
        return action.squeeze(0), log_prob.item(), value.item()
    
    def store_transition(
        self,
        z_bz: torch.Tensor,
        action: torch.Tensor,
        reward: float,
        value: float,
        log_prob: float
    ):
        """Store a transition in the buffer."""
        self.buffer.add(z_bz, action, reward, value, log_prob)
    
    def update(self) -> Dict[str, float]:
        """
        Perform PPO update using collected rollouts.
        
        Returns:
            Dictionary of training statistics
        """
        self.actor_critic.train()
        
        # Compute returns and advantages
        self.buffer.compute_returns_and_advantages(
            gamma=self.gamma,
            gae_lambda=self.gae_lambda
        )
        
        # Training epochs
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        n_updates = 0
        
        for _ in range(self.num_epochs):
            for batch in self.buffer.get_batches(self.batch_size):
                # Evaluate actions under current policy
                new_log_prob, value, entropy = self.actor_critic.evaluate_action(
                    batch['z_bz'],
                    batch['action']
                )
                
                # Policy loss with clipping
                ratio = torch.exp(new_log_prob - batch['old_log_prob'])
                surr1 = ratio * batch['advantage']
                surr2 = torch.clamp(
                    ratio,
                    1 - self.clip_epsilon,
                    1 + self.clip_epsilon
                ) * batch['advantage']
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(value, batch['return'])
                
                # Entropy loss (negative because we want to maximize entropy)
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )
                
                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(),
                    self.max_grad_norm
                )
                self.optimizer.step()
                
                # Track KL divergence for early stopping
                with torch.no_grad():
                    kl = (batch['old_log_prob'] - new_log_prob).mean()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                total_kl += kl.item()
                n_updates += 1
        
        # Clear buffer
        self.buffer.clear()
        
        # Compute averages
        stats = {
            'policy_loss': total_policy_loss / max(n_updates, 1),
            'value_loss': total_value_loss / max(n_updates, 1),
            'entropy': total_entropy / max(n_updates, 1),
            'kl_div': total_kl / max(n_updates, 1)
        }
        
        # Update running statistics
        for key, value in stats.items():
            self.stats[key].append(value)
        
        return stats
    
    def get_policy(self) -> ActorCritic:
        """Get the trained policy network."""
        return self.actor_critic
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'actor_critic': self.actor_critic.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.config
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint['actor_critic'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])


class StonePolicy:
    """
    High-level interface for the Stone policy.
    
    Wraps the PPO trainer and provides methods for:
    - Generating θ_graph from z_BZ
    - Training the policy
    - Evaluating performance
    """
    
    def __init__(self, config: dict):
        """
        Initialize the Stone policy.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.trainer = PPOTrainer(config)
        self.device = self.trainer.device
        
    def get_theta(
        self,
        z_bz: torch.Tensor,
        deterministic: bool = False
    ) -> np.ndarray:
        """
        Get graph generation parameters from BZ embedding.
        
        Args:
            z_bz: BZ pattern embedding
            deterministic: Whether to use deterministic policy
            
        Returns:
            θ_graph as numpy array
        """
        if isinstance(z_bz, np.ndarray):
            z_bz = torch.from_numpy(z_bz).float().to(self.device)
        
        action, _, _ = self.trainer.select_action(z_bz, deterministic)
        return action.cpu().numpy()
    
    def step(
        self,
        z_bz: torch.Tensor,
        reward: float
    ):
        """
        Perform one training step.
        
        Args:
            z_bz: BZ pattern embedding
            reward: Reward received
        """
        action, log_prob, value = self.trainer.select_action(z_bz)
        self.trainer.store_transition(z_bz, action, reward, value, log_prob)
    
    def update(self) -> Dict[str, float]:
        """Perform PPO update."""
        return self.trainer.update()
    
    def save(self, path: str):
        """Save policy."""
        self.trainer.save(path)
    
    def load(self, path: str):
        """Load policy."""
        self.trainer.load(path)


if __name__ == "__main__":
    # Quick test
    print("Testing PPO Policy...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create network
    network = ActorCritic(
        input_dim=32,   # z_BZ dimension
        output_dim=10,  # θ_graph dimension (4*(4+1)/2 = 10 for 4 blocks)
        hidden_dims=[128, 128]
    ).to(device)
    
    # Test forward pass
    z_bz = torch.randn(4, 32, device=device)
    action_mean, action_log_std, value = network(z_bz)
    
    print(f"Input shape: {z_bz.shape}")
    print(f"Action mean shape: {action_mean.shape}")
    print(f"Action mean range: [{action_mean.min().item():.4f}, {action_mean.max().item():.4f}]")
    print(f"Value shape: {value.shape}")
    
    # Test action sampling
    action, log_prob, value = network.get_action(z_bz)
    print(f"Sampled action shape: {action.shape}")
    print(f"Log prob shape: {log_prob.shape}")
    
    # Test action evaluation
    log_prob_eval, value_eval, entropy = network.evaluate_action(z_bz, action)
    print(f"Evaluated log prob shape: {log_prob_eval.shape}")
    print(f"Entropy shape: {entropy.shape}")
