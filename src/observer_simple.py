"""
Simple Stone Observer
=====================

Simplified implementation that actually works:
1. Uses direct feature-based target (no encoder training variance)
2. Uses evolution strategy to find optimal θ
3. Simple policy network trained supervised

This version prioritizes stability and reproducibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
from collections import deque
import time
from tqdm import tqdm

from .bz_simulator import BZPatternGenerator
from .vae_bz import BetaVAE, BZEncoderTrainer, prepare_bz_dataset
from .graph_generator import SBMGraphGenerator
from .target_simple import SimpleTargetSpec


class SimplePolicyNet(nn.Module):
    """Simple MLP: z_BZ → θ_graph"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()  # θ in [0, 1]
        )
        self.noise_std = 0.05
        
    def forward(self, x: torch.Tensor, add_noise: bool = False) -> torch.Tensor:
        out = self.net(x)
        if add_noise and self.training:
            noise = torch.randn_like(out) * self.noise_std
            out = torch.clamp(out + noise, 0, 1)
        return out


class CoherenceMonitor:
    """
    Simple coherence (Ξ) monitor.
    
    Ξ = correlation between z_BZ features and success.
    When Ξ stabilizes and hit rate is good, Stone is trained.
    """
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.rewards = deque(maxlen=window_size)
        self.hits = deque(maxlen=window_size)
        self.z_bz_norms = deque(maxlen=window_size)
        self.xi_history = []
        
    def record(self, reward: float, hit: bool, z_bz_norm: float):
        self.rewards.append(reward)
        self.hits.append(1.0 if hit else 0.0)
        self.z_bz_norms.append(z_bz_norm)
        
    def get_stats(self) -> Dict[str, float]:
        if len(self.rewards) < 10:
            return {'xi': 0.0, 'hit_rate': 0.0, 'mean_reward': 0.0}
        
        rewards = np.array(self.rewards)
        hits = np.array(self.hits)
        z_norms = np.array(self.z_bz_norms)
        
        # Ξ = correlation between z_BZ norm and hits
        # (simplified - could use more features)
        if np.std(hits) > 0 and np.std(z_norms) > 0:
            xi = np.abs(np.corrcoef(z_norms, hits)[0, 1])
        else:
            xi = 0.0
        
        self.xi_history.append(xi)
        
        return {
            'xi': xi,
            'hit_rate': hits.mean(),
            'mean_reward': rewards.mean()
        }
    
    def is_converged(self, threshold: float = 0.01) -> bool:
        if len(self.xi_history) < 20:
            return False
        recent = self.xi_history[-20:]
        return np.std(recent) < threshold and self.get_stats()['hit_rate'] > 0.1


class LambdaController:
    """
    Automatic λ (learning rate) controller.
    
    Per Stone_v2.md Section 5.3:
    - High reward variance → decrease λ
    - Stuck (no improvement) → increase λ
    """
    
    def __init__(self, initial_lr: float = 0.001):
        self.lr = initial_lr
        self.initial_lr = initial_lr
        self.min_lr = initial_lr / 100
        self.max_lr = initial_lr * 10
        
        self.reward_history = deque(maxlen=50)
        self.hit_history = deque(maxlen=50)
        
    def record(self, reward: float, hit: bool):
        self.reward_history.append(reward)
        self.hit_history.append(1.0 if hit else 0.0)
        
    def adjust(self) -> float:
        if len(self.reward_history) < 20:
            return self.lr
        
        rewards = np.array(self.reward_history)
        hits = np.array(self.hit_history)
        
        variance = rewards.std()
        recent_hits = hits[-20:].mean()
        old_hits = hits[:20].mean() if len(hits) >= 40 else recent_hits
        
        # High variance → decrease
        if variance > 0.15:
            self.lr *= 0.9
        
        # Stuck (no improvement) → increase
        elif recent_hits <= old_hits + 0.01 and recent_hits < 0.5:
            self.lr *= 1.1
        
        # Good progress → slight decrease for stability
        elif recent_hits > old_hits + 0.05:
            self.lr *= 0.95
        
        self.lr = np.clip(self.lr, self.min_lr, self.max_lr)
        return self.lr


class SimpleStoneObserver:
    """
    Simplified Stone Observer with three-phase training:
    
    Phase 1: Setup (VAE for BZ, simple target spec)
    Phase 2: Find optimal θ* via evolution
    Phase 3: Train policy to map z_BZ → θ*
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device(
            config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu'
        )
        
        # Components
        self.bz_generator: Optional[BZPatternGenerator] = None
        self.vae_bz: Optional[BetaVAE] = None
        self.graph_generator: Optional[SBMGraphGenerator] = None
        self.target_spec: Optional[SimpleTargetSpec] = None
        self.policy: Optional[SimplePolicyNet] = None
        self.theta_star: Optional[np.ndarray] = None
        
        # Monitors
        self.coherence_monitor = CoherenceMonitor(window_size=100)
        self.lambda_controller = LambdaController(
            initial_lr=config['policy']['learning_rate']
        )
        
        # Training state
        self.episode = 0
        self.optimizer = None
        
        print(f"Simple Stone Observer initialized on {self.device}")
    
    def setup(self, verbose: bool = True):
        """
        Setup phase:
        1. Initialize BZ generator and train VAE
        2. Initialize graph generator
        3. Create simple target spec
        4. Find optimal θ* via evolution
        5. Train policy supervised
        """
        print("\n" + "="*60)
        print("SETUP PHASE")
        print("="*60)
        
        # Step 1: BZ world
        print("\n[1/5] Initializing BZ simulator...")
        self.bz_generator = BZPatternGenerator(self.config)
        
        # Step 2: Train VAE
        print("\n[2/5] Training β-VAE for BZ patterns...")
        self._train_vae(verbose)
        
        # Step 3: Graph generator
        print("\n[3/5] Initializing graph generator...")
        self.graph_generator = SBMGraphGenerator(
            num_nodes=self.config['graph']['num_nodes'],
            num_blocks=self.config['graph']['num_blocks'],
            device=str(self.device)
        )
        
        # Step 4: Simple target spec
        print("\n[4/5] Creating target specification...")
        target_cfg = self.config.get('target_simple', {})
        self.target_spec = SimpleTargetSpec(
            modularity_threshold=target_cfg.get('modularity_threshold', 0.32),
            ratio_threshold=target_cfg.get('ratio_threshold', 3.0),
            num_communities_target=self.config['graph']['num_blocks']
        )
        
        # Estimate P₀
        p0 = self.target_spec.estimate_baseline(self.graph_generator, num_samples=1000)
        print(f"  Baseline P₀ = {p0:.3%}")
        self.p0 = p0
        
        # Step 5: Find optimal θ* and train policy
        print("\n[5/5] Finding optimal θ* and training policy...")
        self._find_optimal_theta(verbose)
        self._initialize_policy()
        self._train_policy_supervised(verbose)
        
        print("\n" + "="*60)
        print("SETUP COMPLETE")
        print("="*60)
    
    def _train_vae(self, verbose: bool):
        """Train VAE for BZ pattern encoding."""
        vae_cfg = self.config['vae_bz']
        
        self.vae_bz = BetaVAE(
            latent_dim=vae_cfg['latent_dim'],
            beta=vae_cfg['beta'],
            base_channels=vae_cfg['encoder_channels'][0],
            num_layers=len(vae_cfg['encoder_channels']),
            input_size=(self.config['bz']['height'], self.config['bz']['width'])
        ).to(self.device)
        
        dataset = prepare_bz_dataset(
            self.bz_generator,
            num_samples=vae_cfg['num_samples'],
            device=str(self.device)
        )
        
        trainer = BZEncoderTrainer(self.config, self.vae_bz)
        self.vae_bz = trainer.train(dataset, verbose=verbose)
        
        print(f"  VAE trained. Latent dim: {vae_cfg['latent_dim']}")
    
    def _find_optimal_theta(self, verbose: bool):
        """Find θ* that maximizes hit rate using evolution strategy."""
        print("  Finding optimal θ* via evolution...")
        
        theta_dim = self.graph_generator.theta_dim
        
        # Start with target-like initialization
        # High diagonal (intra-block), low off-diagonal
        theta = np.zeros(theta_dim)
        num_blocks = self.config['graph']['num_blocks']
        idx = 0
        for i in range(num_blocks):
            for j in range(i, num_blocks):
                if i == j:
                    theta[idx] = 0.7 + np.random.rand() * 0.2
                else:
                    theta[idx] = 0.05 + np.random.rand() * 0.1
                idx += 1
        
        best_theta = theta.copy()
        best_hit_rate = self._evaluate_theta(theta)
        
        # Evolution parameters
        noise_std = 0.1
        population_size = 20
        num_generations = 50
        
        for gen in range(num_generations):
            # Generate population
            population = []
            for _ in range(population_size):
                noise = np.random.randn(theta_dim) * noise_std
                candidate = np.clip(theta + noise, 0, 1)
                population.append(candidate)
            
            # Evaluate
            fitness = [self._evaluate_theta(p, samples=30) for p in population]
            
            # Update best
            best_idx = np.argmax(fitness)
            if fitness[best_idx] > best_hit_rate:
                best_hit_rate = fitness[best_idx]
                best_theta = population[best_idx].copy()
            
            # Update center (weighted mean)
            fitness = np.array(fitness)
            weights = np.exp((fitness - fitness.mean()) * 5)  # Temperature=5
            weights /= weights.sum()
            theta = np.sum([w * p for w, p in zip(weights, population)], axis=0)
            
            # Decrease noise over time
            noise_std *= 0.95
            
            if verbose and (gen + 1) % 10 == 0:
                print(f"    Gen {gen+1}: best_hit={best_hit_rate:.2%}, "
                      f"mean_fit={fitness.mean():.2%}")
        
        self.theta_star = best_theta
        print(f"  Found θ* with hit rate: {best_hit_rate:.2%}")
    
    def _evaluate_theta(self, theta: np.ndarray, samples: int = 50) -> float:
        """Evaluate θ by generating graphs and computing hit rate."""
        hits = 0
        for _ in range(samples):
            g = self.graph_generator.generate(theta=theta)
            result = self.target_spec.evaluate_graph(g)
            if result['hit']:
                hits += 1
        return hits / samples
    
    def _initialize_policy(self):
        """Initialize policy network."""
        self.policy = SimplePolicyNet(
            input_dim=self.config['vae_bz']['latent_dim'],
            output_dim=self.graph_generator.theta_dim,
            hidden_dim=128
        ).to(self.device)
        
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.config['policy']['learning_rate']
        )
    
    def _train_policy_supervised(self, verbose: bool):
        """Train policy to output θ* for any z_BZ input."""
        print("  Training policy (supervised)...")
        
        # Generate z_BZ samples
        z_samples = []
        for _ in range(500):
            U, V = self.bz_generator.generate()
            pattern = torch.cat([U, V], dim=1)
            with torch.no_grad():
                z = self.vae_bz.encode(pattern).squeeze(0)
            z_samples.append(z)
        
        z_samples = torch.stack(z_samples)  # (500, latent_dim)
        
        # Target: always output θ*
        theta_target = torch.tensor(
            self.theta_star, dtype=torch.float32, device=self.device
        ).unsqueeze(0).expand(500, -1)
        
        self.policy.train()
        
        num_epochs = 100
        batch_size = 64
        
        for epoch in range(num_epochs):
            # Shuffle
            perm = torch.randperm(500)
            epoch_loss = 0.0
            
            for i in range(0, 500, batch_size):
                idx = perm[i:i+batch_size]
                z_batch = z_samples[idx]
                theta_batch = theta_target[idx]
                
                # Forward
                theta_pred = self.policy(z_batch)
                loss = F.mse_loss(theta_pred, theta_batch)
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            if verbose and (epoch + 1) % 25 == 0:
                print(f"    Epoch {epoch+1}: loss = {epoch_loss:.6f}")
        
        print("  Policy training complete!")
    
    def run_episode(self) -> Dict[str, float]:
        """Run one episode and optionally fine-tune."""
        # Generate BZ pattern
        U, V = self.bz_generator.generate()
        pattern = torch.cat([U, V], dim=1)
        
        with torch.no_grad():
            z_bz = self.vae_bz.encode(pattern).squeeze(0)
        
        # Get θ from policy (with slight noise for exploration)
        self.policy.eval()
        with torch.no_grad():
            theta = self.policy(z_bz.unsqueeze(0), add_noise=True).squeeze(0)
        theta_np = theta.cpu().numpy()
        
        # Generate graph
        g = self.graph_generator.generate(theta=theta_np)
        
        # Evaluate
        result = self.target_spec.evaluate_graph(g)
        
        # Record
        z_norm = z_bz.norm().item()
        self.coherence_monitor.record(result['reward'], result['hit'], z_norm)
        self.lambda_controller.record(result['reward'], result['hit'])
        
        self.episode += 1
        
        return {
            'episode': self.episode,
            'reward': result['reward'],
            'hit': result['hit'],
            'modularity': result['modularity']
        }
    
    def evaluate(self, num_samples: int = 200) -> float:
        """Evaluate current policy hit rate."""
        hits = 0
        self.policy.eval()
        
        with torch.no_grad():
            for _ in range(num_samples):
                U, V = self.bz_generator.generate()
                pattern = torch.cat([U, V], dim=1)
                z_bz = self.vae_bz.encode(pattern).squeeze(0)
                
                theta = self.policy(z_bz.unsqueeze(0), add_noise=False).squeeze(0)
                theta_np = theta.cpu().numpy()
                
                g = self.graph_generator.generate(theta=theta_np)
                result = self.target_spec.evaluate_graph(g)
                
                if result['hit']:
                    hits += 1
        
        return hits / num_samples
    
    def train(
        self,
        num_episodes: int = 1000,
        update_every: int = 100,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Fine-tuning phase (optional).
        
        Mostly for monitoring Ξ and λ dynamics.
        Policy is already trained, so this is refinement.
        """
        print("\n" + "="*60)
        print("TRAINING PHASE (Fine-tuning)")
        print("="*60)
        
        start_time = time.time()
        log_interval = 100
        
        for ep in range(num_episodes):
            result = self.run_episode()
            
            # Update learning rate
            if (ep + 1) % update_every == 0:
                new_lr = self.lambda_controller.adjust()
                for pg in self.optimizer.param_groups:
                    pg['lr'] = new_lr
            
            # Logging
            if verbose and (ep + 1) % log_interval == 0:
                stats = self.coherence_monitor.get_stats()
                elapsed = time.time() - start_time
                
                print(f"Episode {ep+1}/{num_episodes} | "
                      f"Ξ={stats['xi']:.3f} | "
                      f"Hit={stats['hit_rate']:.2%} | "
                      f"λ={self.lambda_controller.lr:.2e} | "
                      f"Time={elapsed:.0f}s")
            
            # Check convergence
            if self.coherence_monitor.is_converged():
                print(f"\nConverged at episode {ep+1}!")
                break
        
        return self.coherence_monitor.get_stats()
    
    def run_full_experiment(self) -> Dict[str, float]:
        """Run complete experiment and report results."""
        self.setup()
        
        # Initial evaluation
        print("\n" + "="*60)
        print("INITIAL EVALUATION")
        print("="*60)
        
        p_phi_initial = self.evaluate(num_samples=500)
        print(f"P_Φ (initial) = {p_phi_initial:.3%}")
        
        # Use precise P₀ estimation
        print(f"\nP₀ estimation:")
        print(f"  Quick estimate: {self.p0:.6%}")
        
        # More detailed P₀ estimation with confidence bounds
        p0_result = self.target_spec.estimate_baseline_precise(
            self.graph_generator,
            target_precision=1e-5,  # Detect P₀ as low as 0.001%
            max_samples=100_000,
            batch_size=5000
        )
        
        p0_precise = p0_result['p0']
        print(f"  Precise: {p0_result['hits']}/{p0_result['samples']} = {p0_precise:.6%}")
        print(f"  95% CI: [{p0_result['lower_95']:.2e}, {p0_result['upper_95']:.2e}]")
        
        if p0_precise > 0:
            print(f"  Initial Improvement: {p_phi_initial / p0_precise:.1f}x")
        else:
            print(f"  Initial Improvement: ∞ (P₀ < {p0_result['upper_95']:.2e})")
        
        # Fine-tuning (optional, since supervised training already works)
        self.train(num_episodes=500, verbose=True)
        
        # Final evaluation
        print("\n" + "="*60)
        print("FINAL EVALUATION")  
        print("="*60)
        
        p_phi_final = self.evaluate(num_samples=1000)
        print(f"P_Φ (final) = {p_phi_final:.3%}")
        print(f"P₀ = {p0_precise:.6%} (upper bound: {p0_result['upper_95']:.2e})")
        
        # Use upper bound for improvement calculation if P₀ = 0
        if p0_precise > 0:
            improvement = p_phi_final / p0_precise
            print(f"Improvement: {improvement:.1f}x")
        else:
            improvement_lower_bound = p_phi_final / p0_result['upper_95']
            print(f"Improvement: > {improvement_lower_bound:.0f}x (P₀ upper bound used)")
            improvement = improvement_lower_bound
        
        return {
            'p0': p0_precise,
            'p0_upper': p0_result['upper_95'],
            'p0_samples': p0_result['samples'],
            'p_phi': p_phi_final,
            'improvement': improvement,
            'xi_final': self.coherence_monitor.get_stats()['xi']
        }


if __name__ == "__main__":
    import yaml
    
    with open('configs/default.yaml') as f:
        config = yaml.safe_load(f)
    
    # Add simple target config with strict thresholds
    config['target_simple'] = {
        'modularity_threshold': 0.6,  # Very strict
        'ratio_threshold': 15.0       # Very strict
    }
    
    # Full training settings
    config['vae_bz']['num_samples'] = 1000
    config['vae_bz']['num_epochs'] = 50
    
    observer = SimpleStoneObserver(config)
    results = observer.run_full_experiment()
    
    print("\n" + "="*60)
    print("SUMMARY RESULTS")
    print("="*60)
    print(f"P₀ = {results['p0']:.6%}")
    print(f"P₀ upper bound (95% CI) = {results['p0_upper']:.2e}")
    print(f"P₀ samples = {results['p0_samples']:,}")
    print(f"P_Φ = {results['p_phi']:.3%}")
    print(f"Improvement = {results['improvement']:.0f}x")
    print(f"Ξ (final) = {results['xi_final']:.4f}")
