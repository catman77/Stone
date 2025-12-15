"""
O_AI Observer - Automated Experiment Controller
===============================================

The O_AI observer automates the entire experimental pipeline:
1. Interprets target specification from human input
2. Builds semantic spaces S_BZ and S_graph
3. Trains the Stone policy π_Φ
4. Monitors coherence Ξ(t) and adapts λ (learning rate)
5. Evaluates P₀ vs P_Φ

This replaces the human observer in the Eτ-O-M-S loop.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque
import time
import os
from tqdm import tqdm

# Local imports
from .bz_simulator import BZPatternGenerator
from .vae_bz import BetaVAE, BZEncoderTrainer, prepare_bz_dataset
from .graph_generator import SBMGraphGenerator, TargetGraphGenerator
from .graph_encoder import GraphEncoder, GraphEncoderTrainer, TargetSpec, extract_graph_features
from .policy_simple import SimpleStonePolicy


class CoherenceMonitor:
    """
    Monitors the coherence Ξ(t) between BZ patterns and graph generation.
    
    According to Stone_v2.md Section 5.4:
    - Ξ = mutual information I(z_BZ; z_graph ∈ окрестности σ_target)
    - Or correlation between BZ pattern parameters and success in reaching target
    
    When Ξ(t) becomes stationary (dΞ/dt ≈ 0) AND reward is stably high,
    O_AI registers "collapse point of invariant" — Stone is trained.
    
    Key insight: Ξ measures how well z_BZ PREDICTS success (hitting target),
    not just the success rate itself.
    """
    
    def __init__(self, window_size: int = 100):
        """
        Initialize monitor.
        
        Args:
            window_size: Window for computing statistics
        """
        self.window_size = window_size
        
        # Track z_BZ vectors and corresponding outcomes for MI/correlation
        self.z_bz_history = deque(maxlen=window_size)
        self.outcomes = deque(maxlen=window_size)  # 1 for hit, 0 for miss
        
        # Also track simple stats for logging
        self.rewards = deque(maxlen=window_size)
        self.hits = deque(maxlen=window_size)
        self.distances = deque(maxlen=window_size)
        
        # Track Ξ over time
        self.xi_history = []
        
    def record(self, reward: float, hit: bool, distance: float, z_bz: np.ndarray = None):
        """
        Record an episode result.
        
        Args:
            reward: Episode reward
            hit: Whether target was hit
            distance: Distance to target
            z_bz: The BZ latent vector (required for computing Ξ)
        """
        self.rewards.append(reward)
        self.hits.append(float(hit))
        self.distances.append(distance)
        
        if z_bz is not None:
            self.z_bz_history.append(z_bz)
            self.outcomes.append(float(hit))
    
    def compute_xi(self) -> float:
        """
        Compute current coherence Ξ.
        
        According to Stone_v2.md:
        - Ξ = I(z_BZ; success) — how well z_BZ predicts hitting target
        - Or correlation between z_BZ features and outcome
        
        We compute this as the predictability of outcome from z_BZ:
        - How much information does z_BZ carry about whether we hit target?
        
        Special case: when all outcomes are the same (all 0 or all 1),
        correlation is undefined. In this case:
        - If all hits (1s): Ξ = 1.0 (perfect coherence, everything works)
        - If all misses (0s): Ξ = 0.0 (no coherence established yet)
        
        Returns:
            Coherence value in [0, 1]
        """
        if len(self.z_bz_history) < 20:
            return 0.0
        
        # Convert to arrays
        z_bz_array = np.array(list(self.z_bz_history))  # (N, d)
        outcomes = np.array(list(self.outcomes))  # (N,)
        
        # Special case: all outcomes the same (no variance)
        outcome_std = np.std(outcomes)
        if outcome_std < 1e-6:
            # All same outcome - correlation undefined
            if np.mean(outcomes) > 0.5:
                # All hits - perfect coherence achieved
                return 1.0
            else:
                # All misses - no hits yet, Ξ = 0
                # (we can't measure correlation between z_BZ and success if there are no successes)
                return 0.0
        
        # Normal case: compute correlation between z_BZ and outcome
        max_abs_correlation = 0.0
        correlations = []
        
        for dim in range(z_bz_array.shape[1]):
            dim_std = np.std(z_bz_array[:, dim])
            if dim_std > 1e-6:
                corr = np.corrcoef(z_bz_array[:, dim], outcomes)[0, 1]
                if not np.isnan(corr):
                    correlations.append(abs(corr))
                    max_abs_correlation = max(max_abs_correlation, abs(corr))
        
        mean_correlation = np.mean(correlations) if correlations else 0.0
        
        # Ξ = how predictable is success from z_BZ?
        xi = 0.5 * max_abs_correlation + 0.5 * mean_correlation
        
        self.xi_history.append(xi)
        return xi
    
    def compute_dxi_dt(self) -> float:
        """
        Compute rate of change of Ξ.
        
        Returns:
            dΞ/dt (positive = improving, negative = degrading)
        """
        if len(self.xi_history) < 2:
            return 0.0
        
        recent = self.xi_history[-10:] if len(self.xi_history) >= 10 else self.xi_history
        return np.mean(np.diff(recent))
    
    def is_converged(self, threshold: float = 0.01) -> bool:
        """
        Check if Stone is trained (convergence condition from Stone_v2.md).
        
        According to document:
        - Ξ(t) becomes stationary (dΞ/dt ≈ 0)
        - AND reward is stably high
        
        This is the "collapse point of invariant" — Stone is trained.
        
        Args:
            threshold: Threshold for |dΞ/dt|
            
        Returns:
            True if converged
        """
        if len(self.xi_history) < 50:
            return False
        
        # Check Ξ is stationary
        if abs(self.compute_dxi_dt()) >= threshold:
            return False
        
        # Check reward is stably high (from document: "reward стабильно высок")
        if len(self.rewards) < 20:
            return False
        recent_rewards = list(self.rewards)[-20:]
        mean_reward = np.mean(recent_rewards)
        reward_variance = np.var(recent_rewards)
        
        # Reward should be high and stable
        return mean_reward > 0.5 and reward_variance < 0.1
    
    def get_stats(self) -> Dict[str, float]:
        """Get current statistics."""
        return {
            'xi': self.compute_xi(),
            'dxi_dt': self.compute_dxi_dt(),
            'mean_reward': np.mean(self.rewards) if self.rewards else 0.0,
            'hit_rate': np.mean(self.hits) if self.hits else 0.0,
            'mean_distance': np.mean(self.distances) if self.distances else 0.0
        }


class LambdaController:
    """
    Learning rate (λ) controller for Stone policy.
    
    According to Stone_v2.md Section 5.3:
    
    O_AI manages λ automatically via meta-learning:
    - Monitors reward trajectory
    - When reward variance is too high → DECREASE learning rate
    - When stuck (reward flat and far from optimum) → INCREASE LR or restart
    
    Quote: "Эта автоматическая настройка — и есть управление λ 
           на уровне ИИ‑наблюдателя."
    
    This IS the automatic λ management that O_AI performs.
    """
    
    def __init__(
        self,
        initial_lr: float = 0.0003,
        min_lr: float = 1e-5,
        max_lr: float = 0.003,
        variance_threshold: float = 0.05,  # Lower threshold
        stagnation_threshold: float = 0.01
    ):
        """
        Initialize controller.
        
        Args:
            initial_lr: Starting learning rate (λ)
            min_lr: Minimum allowed λ
            max_lr: Maximum allowed λ
            variance_threshold: Threshold for "too high variance"
            stagnation_threshold: Threshold for "stuck/no improvement"
        """
        self.lr = initial_lr
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.variance_threshold = variance_threshold
        self.stagnation_threshold = stagnation_threshold
        
        self.reward_history = deque(maxlen=200)
        self.hit_history = deque(maxlen=200)  # Track hits too
        self.lr_history = [initial_lr]
        self.cooldown = 0
        
    def record_reward(self, reward: float, hit: bool = False):
        """Record a reward and hit for monitoring."""
        self.reward_history.append(reward)
        self.hit_history.append(float(hit))
    
    def get_lambda(self) -> float:
        """Get current λ value."""
        return self.lr
    
    def adjust(self) -> float:
        """
        Adjust λ based on reward and hit dynamics.
        
        From Stone_v2.md:
        - "при слишком высокой волатильности reward уменьшает шаг обучения"
        - "при застое — увеличивает или рестартует policy"
        
        Returns:
            New learning rate
        """
        if self.cooldown > 0:
            self.cooldown -= 1
            return self.lr
            
        if len(self.reward_history) < 100:
            return self.lr
        
        recent_rewards = list(self.reward_history)[-100:]
        recent_hits = list(self.hit_history)[-100:] if len(self.hit_history) >= 100 else None
        
        # Check variance (high variance = unstable, decrease λ)
        variance = np.var(recent_rewards)
        if variance > self.variance_threshold:
            self.lr = max(self.lr * 0.8, self.min_lr)
            self.lr_history.append(self.lr)
            self.cooldown = 30
            return self.lr
        
        # Check if stuck: use HIT RATE as primary metric (not reward)
        # Because reward can increase via distance improvement but still have 0 hits
        if recent_hits is not None:
            first_half_hits = np.mean(recent_hits[:50])
            second_half_hits = np.mean(recent_hits[50:])
            hit_improvement = second_half_hits - first_half_hits
            current_hit_rate = second_half_hits
            
            # Stuck = no improvement in hits AND low hit rate
            if hit_improvement < 0.01 and current_hit_rate < 0.1:
                self.lr = min(self.lr * 1.3, self.max_lr)
                self.lr_history.append(self.lr)
                self.cooldown = 50
                return self.lr
        
        return self.lr


class OAIObserver:
    """
    Automated AI Observer (O_AI).
    
    Orchestrates the entire Stone experiment:
    1. Setup: Build S_BZ and S_graph
    2. Training: Train policy with adaptive λ
    3. Evaluation: Compare P₀ vs P_Φ
    """
    
    def __init__(self, config: dict):
        """
        Initialize O_AI.
        
        Args:
            config: Full configuration dictionary
        """
        self.config = config
        self.device = torch.device(
            config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu'
        )
        
        print(f"O_AI Observer initialized on {self.device}")
        
        # Components (initialized during setup)
        self.bz_generator: Optional[BZPatternGenerator] = None
        self.vae_bz: Optional[BetaVAE] = None
        self.graph_generator: Optional[SBMGraphGenerator] = None
        self.graph_encoder: Optional[GraphEncoder] = None
        self.target_spec: Optional[TargetSpec] = None
        self.policy: Optional[SimpleStonePolicy] = None
        
        # Monitors
        self.coherence_monitor = CoherenceMonitor(
            window_size=config['observer']['xi_window_size']
        )
        # λ is automatically managed by O_AI (per Stone_v2.md Section 5.3)
        self.lambda_controller = LambdaController(
            initial_lr=config['policy']['learning_rate'],
            variance_threshold=config['observer'].get('reward_variance_threshold', 0.1),
            stagnation_threshold=config['observer'].get('stagnation_threshold', 0.005)
        )
        
        # Training state
        self.episode = 0
        self.setup_complete = False
    
    def save_checkpoint(self, path: str, include_policy: bool = True):
        """
        Save checkpoint with all trained components.
        
        Args:
            path: Path to save checkpoint
            include_policy: Whether to include policy weights
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        
        checkpoint = {
            'config': self.config,
            'episode': self.episode,
            'setup_complete': self.setup_complete,
        }
        
        # Save VAE
        if self.vae_bz is not None:
            checkpoint['vae_bz_state'] = self.vae_bz.state_dict()
        
        # Save graph encoder
        if self.graph_encoder is not None:
            checkpoint['graph_encoder_state'] = self.graph_encoder.state_dict()
        
        # Save target spec
        if self.target_spec is not None:
            checkpoint['target_centroid'] = self.target_spec.centroid
            checkpoint['target_radius'] = self.target_spec.radius
        
        # Save policy
        if include_policy and self.policy is not None:
            checkpoint['policy_state'] = self.policy.policy_net.state_dict()
            checkpoint['policy_optimizer_state'] = self.policy.net_optimizer.state_dict()
            checkpoint['theta_star'] = self.policy.theta_star
        
        # Save monitors state
        checkpoint['coherence_rewards'] = list(self.coherence_monitor.rewards)
        checkpoint['coherence_hits'] = list(self.coherence_monitor.hits)
        checkpoint['coherence_distances'] = list(self.coherence_monitor.distances)
        checkpoint['coherence_xi_history'] = self.coherence_monitor.xi_history
        checkpoint['lambda_lr'] = self.lambda_controller.lr
        checkpoint['lambda_reward_history'] = list(self.lambda_controller.reward_history)
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to: {path}")
    
    def load_checkpoint(self, path: str, load_policy: bool = True) -> bool:
        """
        Load checkpoint and restore all components.
        
        Args:
            path: Path to checkpoint
            load_policy: Whether to load policy weights
            
        Returns:
            True if loaded successfully
        """
        if not os.path.exists(path):
            print(f"Checkpoint not found: {path}")
            return False
        
        print(f"Loading checkpoint from: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        
        # Restore config (optional - may want to keep current config)
        # self.config = checkpoint['config']
        
        self.episode = checkpoint.get('episode', 0)
        self.setup_complete = checkpoint.get('setup_complete', False)
        
        # Initialize components if needed
        if self.bz_generator is None:
            self.bz_generator = BZPatternGenerator(self.config)
        
        if self.graph_generator is None:
            self.graph_generator = SBMGraphGenerator(
                num_nodes=self.config['graph']['num_nodes'],
                num_blocks=self.config['graph']['num_blocks'],
                device=str(self.device)
            )
        
        # Restore VAE
        if 'vae_bz_state' in checkpoint:
            vae_cfg = self.config['vae_bz']
            self.vae_bz = BetaVAE(
                latent_dim=vae_cfg['latent_dim'],
                beta=vae_cfg['beta'],
                base_channels=vae_cfg['encoder_channels'][0],
                num_layers=len(vae_cfg['encoder_channels']),
                input_size=(self.config['bz']['height'], self.config['bz']['width'])
            ).to(self.device)
            self.vae_bz.load_state_dict(checkpoint['vae_bz_state'])
            self.vae_bz.eval()
            print("  ✓ VAE restored")
        
        # Restore graph encoder
        if 'graph_encoder_state' in checkpoint:
            enc_cfg = self.config['graph_encoder']
            self.graph_encoder = GraphEncoder(
                feature_dim=enc_cfg['feature_dim'],
                latent_dim=enc_cfg['latent_dim'],
                hidden_dim=enc_cfg['hidden_dim']
            ).to(self.device)
            self.graph_encoder.load_state_dict(checkpoint['graph_encoder_state'])
            self.graph_encoder.eval()
            print("  ✓ Graph encoder restored")
        
        # Restore target spec
        if 'target_centroid' in checkpoint and 'target_radius' in checkpoint:
            self.target_spec = TargetSpec(
                centroid=checkpoint['target_centroid'],
                radius=checkpoint['target_radius'],
                encoder=self.graph_encoder,
                config=self.config
            )
            print(f"  ✓ Target spec restored (radius={checkpoint['target_radius']:.4f})")
        
        # Restore policy
        if load_policy and 'policy_state' in checkpoint:
            if self.policy is None:
                self.policy = SimpleStonePolicy(self.config)
            self.policy.policy_net.load_state_dict(checkpoint['policy_state'])
            if 'theta_star' in checkpoint:
                self.policy.theta_star = checkpoint['theta_star']
            print("  ✓ Policy restored")
        elif self.policy is None:
            self.policy = SimpleStonePolicy(self.config)
            print("  ✓ Policy initialized (fresh)")
        
        # Restore monitors
        if 'coherence_rewards' in checkpoint:
            self.coherence_monitor.rewards = deque(checkpoint['coherence_rewards'], 
                                                   maxlen=self.coherence_monitor.window_size)
            self.coherence_monitor.hits = deque(checkpoint['coherence_hits'],
                                                maxlen=self.coherence_monitor.window_size)
            self.coherence_monitor.distances = deque(checkpoint['coherence_distances'],
                                                     maxlen=self.coherence_monitor.window_size)
            self.coherence_monitor.xi_history = checkpoint.get('coherence_xi_history', [])
        
        if 'lambda_lr' in checkpoint:
            self.lambda_controller.lr = checkpoint['lambda_lr']
            self.lambda_controller.reward_history = deque(
                checkpoint.get('lambda_reward_history', []),
                maxlen=50
            )
        
        self.setup_complete = True
        print("Checkpoint loaded successfully!")
        return True
    
    def setup_or_load(self, checkpoint_path: str = None, verbose: bool = True):
        """
        Setup from scratch or load from checkpoint if available.
        
        Args:
            checkpoint_path: Path to checkpoint (if None, always train from scratch)
            verbose: Whether to print progress
        """
        if checkpoint_path and os.path.exists(checkpoint_path):
            if self.load_checkpoint(checkpoint_path, load_policy=True):
                return
        
        # Train from scratch
        self.setup(verbose=verbose)
        
    def setup(self, verbose: bool = True):
        """
        Complete setup phase:
        1. Initialize BZ generator and train VAE
        2. Initialize graph generator
        3. Train graph encoder with contrastive learning
        4. Build target specification
        5. Initialize policy
        
        Args:
            verbose: Whether to print progress
        """
        print("\n" + "="*60)
        print("O_AI SETUP PHASE")
        print("="*60)
        
        # Step 1: Initialize BZ world
        print("\n[1/5] Initializing BZ reaction simulator...")
        self.bz_generator = BZPatternGenerator(self.config)
        
        # Step 2: Train β-VAE on BZ patterns
        print("\n[2/5] Training β-VAE encoder for BZ patterns...")
        self._train_vae_bz(verbose)
        
        # Step 3: Initialize graph generator
        print("\n[3/5] Initializing graph generator (SBM)...")
        self.graph_generator = SBMGraphGenerator(
            num_nodes=self.config['graph']['num_nodes'],
            num_blocks=self.config['graph']['num_blocks'],
            device=str(self.device)
        )
        
        # Step 4: Train graph encoder and build target
        print("\n[4/5] Training graph encoder and building target specification...")
        self._train_graph_encoder(verbose)
        
        # Step 5: Initialize policy (SimpleStonePolicy with evolution)
        print("\n[5/5] Initializing Stone policy...")
        self.policy = SimpleStonePolicy(self.config)
        
        # Phase 1: Find optimal θ* via evolution
        print("\n  Phase 1: Finding optimal θ* via evolution strategy...")
        
        def evaluate_theta_batch(theta: np.ndarray) -> float:
            """Evaluate θ by generating multiple graphs and computing hit rate."""
            hits = 0
            total = 16  # Samples per evaluation
            for _ in range(total):
                g = self.graph_generator.generate(theta=theta)
                result = self.target_spec.evaluate_graph(g)
                if result['hit']:
                    hits += 1
            return hits / total
        
        self.policy.find_optimal_theta(
            evaluate_fn=evaluate_theta_batch,
            num_iterations=100,
            samples_per_iter=32
        )
        
        # Phase 2: Train policy network to output θ* for any z_BZ
        print("\n  Phase 2: Training policy network...")
        
        # Generate z_BZ samples
        z_bz_samples = []
        for _ in range(256):
            U, V = self.bz_generator.generate()
            pattern = torch.cat([U, V], dim=1)
            z = self.vae_bz.encode(pattern).squeeze(0)
            z_bz_samples.append(z)
        z_bz_samples = torch.stack(z_bz_samples)
        
        self.policy.train_supervised(z_bz_samples, num_epochs=100)
        
        self.setup_complete = True
        print("\n" + "="*60)
        print("SETUP COMPLETE")
        print("="*60)
    
    def _train_vae_bz(self, verbose: bool = True):
        """Train the β-VAE encoder for BZ patterns."""
        vae_cfg = self.config['vae_bz']
        
        # Initialize VAE
        self.vae_bz = BetaVAE(
            latent_dim=vae_cfg['latent_dim'],
            beta=vae_cfg['beta'],
            base_channels=vae_cfg['encoder_channels'][0],
            num_layers=len(vae_cfg['encoder_channels']),
            input_size=(self.config['bz']['height'], self.config['bz']['width'])
        ).to(self.device)
        
        # Generate training data
        dataset = prepare_bz_dataset(
            self.bz_generator,
            num_samples=vae_cfg['num_samples'],
            device=str(self.device)
        )
        
        # Train
        trainer = BZEncoderTrainer(self.config, self.vae_bz)
        self.vae_bz = trainer.train(dataset, verbose=verbose)
        
        print(f"  VAE trained. Latent dim: {vae_cfg['latent_dim']}")
    
    def _train_graph_encoder(self, verbose: bool = True):
        """Train graph encoder and build target specification."""
        target_cfg = self.config['target']
        
        # Generate target graphs
        target_gen = TargetGraphGenerator(self.config, self.graph_generator)
        target_graphs = target_gen.generate_batch(target_cfg['num_target_samples'])
        
        # Generate random graphs for contrast
        random_graphs = [self.graph_generator.generate() for _ in range(target_cfg['num_target_samples'])]
        
        # Train encoder
        trainer = GraphEncoderTrainer(self.config)
        self.graph_encoder, centroid, radius = trainer.train(
            target_graphs, random_graphs,
            num_epochs=100,
            verbose=verbose
        )
        
        # Build target specification
        self.target_spec = TargetSpec(
            centroid=centroid,
            radius=radius,
            encoder=self.graph_encoder,
            config=self.config
        )
        
        print(f"  Target spec built. Centroid dim: {centroid.shape}, Radius: {radius:.4f}")
    
    def estimate_baseline(self, num_samples: int = None) -> float:
        """
        Estimate baseline probability P₀.
        
        Generates random graphs (without Stone) and measures
        hit rate for target region.
        
        Args:
            num_samples: Number of samples (default from config)
            
        Returns:
            Estimated P₀
        """
        if num_samples is None:
            num_samples = self.config['experiment']['baseline_samples']
        
        print(f"\nEstimating P₀ with {num_samples} random graphs...")
        
        hits = 0
        for _ in tqdm(range(num_samples), desc="Baseline"):
            # Random θ_graph
            theta = np.random.rand(self.graph_generator.theta_dim)
            
            # Generate graph
            g = self.graph_generator.generate(theta=theta)
            
            # Evaluate
            result = self.target_spec.evaluate_graph(g)
            if result['hit']:
                hits += 1
        
        p0 = hits / num_samples
        print(f"  P₀ = {p0:.6f} ({hits}/{num_samples} hits)")
        
        return p0
    
    def run_episode(self) -> Dict[str, float]:
        """
        Run a single training episode.
        
        Returns:
            Episode statistics
        """
        if not self.setup_complete:
            raise RuntimeError("Setup not complete. Call setup() first.")
        
        # Step 1: Generate BZ pattern
        U, V = self.bz_generator.generate()
        
        # Step 2: Encode to z_BZ
        pattern = torch.cat([U, V], dim=1)  # (1, 2, H, W)
        z_bz = self.vae_bz.encode(pattern).squeeze(0)  # (latent_dim,)
        
        # Step 3: Get θ_graph from policy (with slight noise for exploration)
        theta = self.policy.get_theta(z_bz, deterministic=False)
        
        # Step 4: Generate graph
        g = self.graph_generator.generate(theta=theta)
        
        # Step 5: Evaluate
        result = self.target_spec.evaluate_graph(g)
        reward = result['reward']
        
        # Step 6: Record for fine-tuning (Phase 3)
        self.policy.record_episode(z_bz, theta, reward)
        
        # Record for monitoring (including z_bz for computing true coherence Ξ)
        z_bz_np = z_bz.detach().cpu().numpy()
        self.coherence_monitor.record(reward, result['hit'], result['distance'], z_bz=z_bz_np)
        self.lambda_controller.record_reward(reward, hit=result['hit'])
        
        self.episode += 1
        
        return {
            'episode': self.episode,
            'reward': reward,
            'hit': result['hit'],
            'distance': result['distance']
        }
    
    def train(
        self,
        num_episodes: int = None,
        update_every: int = 64,
        verbose: bool = True,
        checkpoint_dir: str = None,
        checkpoint_interval: int = None
    ) -> Dict[str, float]:
        """
        Main training loop.
        
        Args:
            num_episodes: Total episodes (default from config)
            update_every: Episodes between PPO updates
            verbose: Whether to print progress
            checkpoint_dir: Directory to save checkpoints (None = no saving)
            checkpoint_interval: Episodes between checkpoints (default from config)
            
        Returns:
            Final statistics
        """
        if num_episodes is None:
            num_episodes = self.config['experiment']['num_episodes']
        
        log_interval = self.config['experiment']['log_interval']
        eval_interval = self.config['experiment']['eval_interval']
        save_interval = checkpoint_interval or self.config['experiment'].get('save_interval', 500)
        
        print(f"\n{'='*60}")
        print("O_AI TRAINING PHASE (Fine-tuning)")
        print(f"{'='*60}")
        print(f"Running {num_episodes} episodes for fine-tuning...")
        if checkpoint_dir:
            print(f"Checkpoints will be saved to: {checkpoint_dir}")
        
        start_time = time.time()
        
        for ep in range(num_episodes):
            # Run episode
            result = self.run_episode()
            
            # Fine-tune policy every update_every episodes
            if (ep + 1) % update_every == 0:
                ft_stats = self.policy.fine_tune(min_samples=update_every)
                
                # O_AI automatically manages λ (per Stone_v2.md Section 5.3)
                new_lr = self.lambda_controller.adjust()
                for param_group in self.policy.net_optimizer.param_groups:
                    param_group['lr'] = new_lr
            
            # Logging
            if verbose and (ep + 1) % log_interval == 0:
                stats = self.coherence_monitor.get_stats()
                elapsed = time.time() - start_time
                
                print(f"Episode {ep + 1}/{num_episodes} | "
                      f"Ξ={stats['xi']:.3f} | "
                      f"Hit={stats['hit_rate']:.2%} | "
                      f"Reward={stats['mean_reward']:.3f} | "
                      f"λ={self.lambda_controller.get_lambda():.2e} | "
                      f"Time={elapsed:.0f}s")
            
            # Periodic evaluation
            if (ep + 1) % eval_interval == 0:
                p_phi = self.evaluate(num_samples=self.config['experiment']['eval_samples'])
                print(f"  → Evaluation: P_Φ = {p_phi:.4f}")
            
            # Save checkpoint periodically
            if checkpoint_dir and (ep + 1) % save_interval == 0:
                ckpt_path = os.path.join(checkpoint_dir, f'checkpoint_ep{ep + 1}.pt')
                self.save_checkpoint(ckpt_path, include_policy=True)
            
            # Check convergence
            if self.coherence_monitor.is_converged(
                self.config['observer']['xi_stability_threshold']
            ):
                print(f"\nConverged at episode {ep + 1}!")
                # Save final checkpoint on convergence
                if checkpoint_dir:
                    ckpt_path = os.path.join(checkpoint_dir, 'checkpoint_converged.pt')
                    self.save_checkpoint(ckpt_path, include_policy=True)
                break
        
        # Final evaluation
        print(f"\n{'='*60}")
        print("FINAL EVALUATION")
        print(f"{'='*60}")
        
        final_stats = self.coherence_monitor.get_stats()
        return final_stats
    
    def evaluate(self, num_samples: int = 200, verbose: bool = True) -> float:
        """
        Evaluate current policy.
        
        Args:
            num_samples: Number of samples
            verbose: Whether to show progress bar
            
        Returns:
            Estimated P_Φ (hit rate with Stone)
        """
        hits = 0
        
        self.policy.policy_net.eval()
        
        iterator = tqdm(range(num_samples), desc="Evaluating P_Φ") if verbose else range(num_samples)
        
        with torch.no_grad():
            for _ in iterator:
                # Generate BZ pattern
                U, V = self.bz_generator.generate()
                pattern = torch.cat([U, V], dim=1)
                z_bz = self.vae_bz.encode(pattern).squeeze(0)
                
                # Use deterministic action for evaluation
                theta = self.policy.get_theta(z_bz, deterministic=True)
                
                # Generate and evaluate graph
                g = self.graph_generator.generate(theta=theta)
                result = self.target_spec.evaluate_graph(g)
                
                if result['hit']:
                    hits += 1
        
        return hits / num_samples
    
    def run_full_experiment(
        self,
        checkpoint_path: str = None,
        output_dir: str = None
    ) -> Dict[str, float]:
        """
        Run the complete experiment:
        1. Setup (or load from checkpoint)
        2. Estimate P₀
        3. Train
        4. Final evaluation and comparison
        
        Args:
            checkpoint_path: Path to load/save checkpoint (None = no checkpoint)
            output_dir: Directory for outputs (checkpoints saved here)
        
        Returns:
            Experiment results
        """
        # Determine checkpoint directory
        checkpoint_dir = os.path.join(output_dir, 'checkpoints') if output_dir else None
        setup_checkpoint = os.path.join(checkpoint_dir, 'checkpoint_setup.pt') if checkpoint_dir else None
        
        # Setup or load
        if checkpoint_path and os.path.exists(checkpoint_path):
            # Load from specified checkpoint (includes policy)
            self.load_checkpoint(checkpoint_path, load_policy=True)
        elif setup_checkpoint and os.path.exists(setup_checkpoint):
            # Load setup checkpoint (VAE + encoder, fresh policy)
            self.load_checkpoint(setup_checkpoint, load_policy=False)
        else:
            # Train from scratch
            self.setup()
            # Save setup checkpoint (before policy training)
            if setup_checkpoint:
                os.makedirs(checkpoint_dir, exist_ok=True)
                self.save_checkpoint(setup_checkpoint, include_policy=False)
        
        # Baseline
        p0 = self.estimate_baseline()
        
        # Training
        self.train(checkpoint_dir=checkpoint_dir)
        
        # Save final checkpoint
        if checkpoint_dir:
            final_ckpt = os.path.join(checkpoint_dir, 'checkpoint_final.pt')
            self.save_checkpoint(final_ckpt, include_policy=True)
        
        # Final evaluation (use config value, not hardcoded 1000)
        final_eval_samples = self.config['experiment'].get('final_eval_samples', 
                                                           self.config['experiment']['eval_samples'])
        p_phi = self.evaluate(num_samples=final_eval_samples)
        
        # Results
        results = {
            'P0': p0,
            'P_Phi': p_phi,
            'ratio': p_phi / max(p0, 1e-10),
            'final_xi': self.coherence_monitor.compute_xi(),
            'episodes': self.episode
        }
        
        print(f"\n{'='*60}")
        print("EXPERIMENT RESULTS")
        print(f"{'='*60}")
        print(f"Baseline P₀:     {p0:.6f}")
        print(f"With Stone P_Φ:  {p_phi:.6f}")
        print(f"Improvement:     {results['ratio']:.1f}x")
        print(f"Final Ξ:         {results['final_xi']:.4f}")
        print(f"Total episodes:  {results['episodes']}")
        
        success = results['ratio'] >= self.config['experiment']['success_ratio']
        print(f"\nSuccess criterion (>{self.config['experiment']['success_ratio']}x): "
              f"{'✓ PASSED' if success else '✗ FAILED'}")
        
        return results


if __name__ == "__main__":
    # Quick test with minimal config
    print("Testing O_AI Observer...")
    
    # Minimal config for testing
    test_config = {
        'device': 'cuda',
        'seed': 42,
        'bz': {
            'height': 64,
            'width': 64,
            'Du': 0.16,
            'Dv': 0.08,
            'F': 0.0367,
            'k': 0.0649,
            'dt': 1.0,
            'steps_per_frame': 50,
            'total_frames': 20,
            'init_noise_scale': 0.05,
            'num_perturbation_kernels': 4
        },
        'vae_bz': {
            'latent_dim': 16,
            'beta': 4.0,
            'encoder_channels': [16, 32, 64],
            'learning_rate': 0.001,
            'batch_size': 16,
            'num_epochs': 10,
            'num_samples': 50
        },
        'graph': {
            'num_nodes': 32,
            'num_blocks': 4
        },
        'graph_encoder': {
            'feature_dim': 12,
            'latent_dim': 8,
            'hidden_dim': 32
        },
        'target': {
            'num_clusters': 4,
            'cluster_size': 8,
            'modularity_min': 0.4,
            'density_ratio_min': 5.0,
            'num_target_samples': 50,
            'target_radius_percentile': 95
        },
        'policy': {
            'hidden_dims': [64, 64],
            'learning_rate': 0.001,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.2,
            'value_coef': 0.5,
            'entropy_coef': 0.01,
            'num_epochs_per_update': 4,
            'batch_size': 16,
            'max_grad_norm': 0.5
        },
        'observer': {
            'xi_window_size': 50,
            'xi_stability_threshold': 0.01,
            'lambda_increase_factor': 1.5,
            'lambda_decrease_factor': 0.7
        },
        'experiment': {
            'num_episodes': 100,
            'baseline_samples': 50,
            'eval_interval': 50,
            'eval_samples': 50,
            'log_interval': 20,
            'save_interval': 100,
            'output_dir': 'outputs',
            'success_ratio': 10
        }
    }
    
    print("Configuration loaded (test mode with small values)")
    print(f"Device: {test_config['device']}")
