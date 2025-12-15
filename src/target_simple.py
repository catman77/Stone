"""
Simple Feature-Based Target Specification
==========================================

Defines target directly through feature constraints.
No encoder training needed - stable and interpretable.

Target: Well-clustered graph with:
- High modularity (≥ threshold)
- Good community structure
"""

import torch
import numpy as np
import igraph as ig
from typing import Dict, Optional


def compute_graph_quality(g: ig.Graph) -> Dict[str, float]:
    """
    Compute quality metrics for a graph.
    
    Returns:
        Dictionary with:
        - modularity: Louvain modularity
        - num_communities: Number of detected communities
        - avg_internal_density: Average edge density within communities
        - avg_external_density: Average edge density between communities
        - density_ratio: internal / external density
    """
    n = g.vcount()
    
    if n == 0:
        return {
            'modularity': 0.0,
            'num_communities': 0,
            'avg_internal_density': 0.0,
            'avg_external_density': 0.0,
            'density_ratio': 0.0
        }
    
    # Community detection (Louvain/Multilevel)
    try:
        clustering = g.community_multilevel()
        modularity = clustering.modularity
        membership = clustering.membership
        num_communities = len(clustering)
    except Exception:
        modularity = 0.0
        membership = [0] * n
        num_communities = 1
    
    # Compute internal vs external edge density
    internal_edges = 0
    internal_possible = 0
    external_edges = 0
    external_possible = 0
    
    for i in range(n):
        for j in range(i + 1, n):
            if membership[i] == membership[j]:
                internal_possible += 1
                if g.are_connected(i, j):
                    internal_edges += 1
            else:
                external_possible += 1
                if g.are_connected(i, j):
                    external_edges += 1
    
    avg_internal = internal_edges / internal_possible if internal_possible > 0 else 0.0
    avg_external = external_edges / external_possible if external_possible > 0 else 0.0
    density_ratio = avg_internal / (avg_external + 1e-6)
    
    return {
        'modularity': modularity,
        'num_communities': num_communities,
        'avg_internal_density': avg_internal,
        'avg_external_density': avg_external,
        'density_ratio': density_ratio
    }


class SimpleTargetSpec:
    """
    Simple feature-based target specification.
    
    Target is defined by:
    - modularity >= modularity_threshold
    - density_ratio >= ratio_threshold (optional)
    
    Reward is based on how close graph is to meeting these criteria.
    """
    
    def __init__(
        self,
        modularity_threshold: float = 0.6,
        ratio_threshold: float = 15.0,
        num_communities_target: int = 4
    ):
        """
        Initialize target specification.
        
        Args:
            modularity_threshold: Minimum modularity for "hit"
            ratio_threshold: Minimum internal/external density ratio
            num_communities_target: Expected number of communities
        """
        self.modularity_threshold = modularity_threshold
        self.ratio_threshold = ratio_threshold
        self.num_communities_target = num_communities_target
    
    def evaluate_graph(self, g: ig.Graph) -> Dict[str, float]:
        """
        Evaluate a graph against the target.
        
        Args:
            g: Graph to evaluate
            
        Returns:
            Dictionary with metrics, reward, and hit status
        """
        metrics = compute_graph_quality(g)
        
        # Hit: meets BOTH thresholds
        hit = (metrics['modularity'] >= self.modularity_threshold and 
               metrics['density_ratio'] >= self.ratio_threshold)
        
        # Reward: smooth function based on distance to thresholds
        # Component 1: Modularity score (0-1 range typically)
        mod_score = min(1.0, metrics['modularity'] / self.modularity_threshold)
        
        # Component 2: Density ratio score
        ratio_score = min(1.0, metrics['density_ratio'] / self.ratio_threshold)
        
        # Component 3: Community count bonus
        comm_diff = abs(metrics['num_communities'] - self.num_communities_target)
        comm_score = 1.0 / (1.0 + comm_diff)  # 1 if exact, decays with difference
        
        # Combine: geometric mean gives nice gradient
        base_reward = (mod_score * ratio_score * comm_score) ** (1/3)
        
        # Hit bonus
        reward = base_reward * 0.8 + (0.5 if hit else 0.0)
        
        return {
            'modularity': metrics['modularity'],
            'density_ratio': metrics['density_ratio'],
            'num_communities': metrics['num_communities'],
            'reward': reward,
            'hit': hit,
            'mod_score': mod_score,
            'ratio_score': ratio_score
        }
    
    def estimate_baseline(
        self, 
        graph_generator, 
        num_samples: int = 1000,
        verbose: bool = False
    ) -> float:
        """
        Estimate P₀ by sampling random graphs.
        
        Args:
            graph_generator: Graph generator with generate() method
            num_samples: Number of samples
            verbose: Print progress
            
        Returns:
            Estimated P₀ (baseline hit rate)
        """
        hits = 0
        
        # For large samples, show progress
        if verbose and num_samples >= 10000:
            from tqdm import tqdm
            iterator = tqdm(range(num_samples), desc="Estimating P₀")
        else:
            iterator = range(num_samples)
        
        for _ in iterator:
            theta = np.random.rand(graph_generator.theta_dim)
            g = graph_generator.generate(theta=theta)
            result = self.evaluate_graph(g)
            if result['hit']:
                hits += 1
        
        p0 = hits / num_samples
        
        # Compute 95% confidence interval (Wilson score)
        if hits == 0:
            # Upper bound for 0 hits: Rule of 3
            upper_bound = 3.0 / num_samples
            if verbose:
                print(f"  P₀: 0/{num_samples} hits")
                print(f"  Upper bound (95% CI): {upper_bound:.2e} = {upper_bound*100:.6f}%")
        elif verbose:
            # Wilson score interval
            z = 1.96  # 95% CI
            n = num_samples
            p = hits / n
            denom = 1 + z**2/n
            center = (p + z**2/(2*n)) / denom
            margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
            print(f"  P₀: {hits}/{num_samples} = {p:.4e}")
            print(f"  95% CI: [{center-margin:.4e}, {center+margin:.4e}]")
        
        return p0
    
    def estimate_baseline_precise(
        self,
        graph_generator,
        target_precision: float = 1e-7,
        max_samples: int = 10_000_000,
        batch_size: int = 10000
    ) -> Dict[str, float]:
        """
        Estimate P₀ with high precision for very rare events.
        
        Continues sampling until:
        - At least 10 hits found (for statistical validity), or
        - max_samples reached
        
        Args:
            graph_generator: Graph generator
            target_precision: Target P₀ level to detect
            max_samples: Maximum samples to try
            batch_size: Samples per batch
            
        Returns:
            Dictionary with p0, hits, samples, and confidence bounds
        """
        from tqdm import tqdm
        
        total_hits = 0
        total_samples = 0
        
        # Need at least 10 hits for good statistics, or 3/target_precision samples
        min_samples_for_precision = int(3 / target_precision)
        target_samples = min(max_samples, min_samples_for_precision)
        
        pbar = tqdm(total=target_samples, desc="Precise P₀ estimation")
        
        while total_samples < max_samples:
            # Sample a batch
            batch_hits = 0
            for _ in range(batch_size):
                theta = np.random.rand(graph_generator.theta_dim)
                g = graph_generator.generate(theta=theta)
                result = self.evaluate_graph(g)
                if result['hit']:
                    batch_hits += 1
            
            total_hits += batch_hits
            total_samples += batch_size
            pbar.update(batch_size)
            
            # Check stopping conditions
            if total_hits >= 10:
                print(f"\n  Found {total_hits} hits - sufficient for statistics")
                break
            
            if total_samples >= target_samples and total_hits == 0:
                print(f"\n  No hits in {total_samples} samples")
                break
        
        pbar.close()
        
        p0 = total_hits / total_samples if total_samples > 0 else 0
        
        # Confidence bounds
        if total_hits == 0:
            lower = 0
            upper = 3.0 / total_samples  # Rule of 3
        else:
            # Wilson score
            z = 1.96
            n = total_samples
            p = total_hits / n
            denom = 1 + z**2/n
            center = (p + z**2/(2*n)) / denom
            margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
            lower = max(0, center - margin)
            upper = center + margin
        
        return {
            'p0': p0,
            'hits': total_hits,
            'samples': total_samples,
            'lower_95': lower,
            'upper_95': upper
        }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/home/catman/Yandex.Disk/cuckoo/z/reals/libs/Experiments/Space/Stone')
    from src.graph_generator import SBMGraphGenerator
    
    print("Testing Simple Target Spec...")
    
    # Create generator
    gen = SBMGraphGenerator(num_nodes=64, num_blocks=4)
    
    # Different target thresholds
    for mod_thresh in [0.3, 0.4, 0.5, 0.6]:
        for ratio_thresh in [3.0, 5.0, 10.0]:
            target = SimpleTargetSpec(
                modularity_threshold=mod_thresh,
                ratio_threshold=ratio_thresh
            )
            p0 = target.estimate_baseline(gen, num_samples=500)
            print(f"mod≥{mod_thresh}, ratio≥{ratio_thresh}: P₀ = {p0:.2%}")
    
    print("\nTesting with target-like theta...")
    target = SimpleTargetSpec(modularity_threshold=0.4, ratio_threshold=5.0)
    
    # Target-like: high diagonal, low off-diagonal
    hits = 0
    for _ in range(500):
        theta = np.zeros(gen.theta_dim)
        idx = 0
        for i in range(4):
            for j in range(i, 4):
                if i == j:
                    theta[idx] = 0.7 + np.random.rand() * 0.2
                else:
                    theta[idx] = 0.05 + np.random.rand() * 0.1
                idx += 1
        g = gen.generate(theta=theta)
        result = target.evaluate_graph(g)
        if result['hit']:
            hits += 1
    print(f"Target-like theta: {hits}/500 = {hits/500:.2%}")
