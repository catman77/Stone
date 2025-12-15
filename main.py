#!/usr/bin/env python3
"""
Stone Experiment - Main Entry Point
====================================

Philosophical Stone: A computational experiment exploring whether
appropriately tuned Belousov-Zhabotinsky reaction patterns can
guide graph generation toward semantically meaningful targets.

Usage:
    python main.py                      # Run with default config
    python main.py --config custom.yaml # Use custom config
    python main.py --test               # Quick test mode
    python main.py --baseline-only      # Estimate P₀ only
"""

import argparse
import os
import sys
import yaml
import json
import time
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.observer import OAIObserver


def load_config(config_path: str = None) -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file (default: configs/default.yaml)
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), 'configs', 'default.yaml')
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def setup_output_dir(config: dict) -> str:
    """
    Create output directory for experiment results.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Path to output directory
    """
    base_dir = config['experiment']['output_dir']
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(base_dir, f'run_{timestamp}')
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)
    
    # Save config
    with open(os.path.join(output_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    return output_dir


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_test_config() -> dict:
    """
    Get minimal configuration for quick testing.
    
    Returns:
        Test configuration dictionary
    """
    return {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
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
            'total_frames': 10,
            'init_noise_scale': 0.05,
            'num_perturbation_kernels': 4
        },
        'vae_bz': {
            'latent_dim': 16,
            'beta': 4.0,
            'encoder_channels': [16, 32, 64],
            'learning_rate': 0.001,
            'batch_size': 16,
            'num_epochs': 5,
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
            'modularity_min': 0.3,
            'density_ratio_min': 3.0,
            'num_target_samples': 30,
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
            'num_episodes': 200,
            'baseline_samples': 100,
            'eval_interval': 100,
            'eval_samples': 50,
            'final_eval_samples': 100,  # For final P_Φ evaluation
            'log_interval': 20,
            'save_interval': 100,
            'output_dir': 'outputs',
            'success_ratio': 10
        }
    }


def run_experiment(config: dict, verbose: bool = True, checkpoint_path: str = None) -> dict:
    """
    Run the complete Stone experiment.
    
    Args:
        config: Configuration dictionary
        verbose: Whether to print progress
        checkpoint_path: Path to checkpoint to resume from (optional)
        
    Returns:
        Experiment results
    """
    # Setup
    output_dir = setup_output_dir(config)
    set_seed(config['seed'])
    
    print("\n" + "="*70)
    print("  PHILOSOPHICAL STONE EXPERIMENT")
    print("  BZ-driven semantic graph generation")
    print("="*70)
    print(f"\nOutput directory: {output_dir}")
    print(f"Device: {config['device']}")
    print(f"Seed: {config['seed']}")
    if checkpoint_path:
        print(f"Resuming from: {checkpoint_path}")
    
    # Initialize observer
    observer = OAIObserver(config)
    
    # Run full experiment (with checkpoint support)
    results = observer.run_full_experiment(
        checkpoint_path=checkpoint_path,
        output_dir=output_dir
    )
    
    # Save results
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump({k: float(v) for k, v in results.items()}, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    
    return results


def estimate_baseline(config: dict, num_samples: int = 10000) -> float:
    """
    Estimate baseline probability P₀ only.
    
    Args:
        config: Configuration dictionary
        num_samples: Number of samples
        
    Returns:
        Estimated P₀
    """
    from src.graph_generator import SBMGraphGenerator, TargetGraphGenerator
    from src.graph_encoder import GraphEncoderTrainer, TargetSpec
    
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    set_seed(config['seed'])
    
    print("\n" + "="*70)
    print("  BASELINE P₀ ESTIMATION")
    print("="*70)
    
    # Initialize graph generator
    generator = SBMGraphGenerator(
        num_nodes=config['graph']['num_nodes'],
        num_blocks=config['graph']['num_blocks'],
        device=str(device)
    )
    
    # Generate target graphs
    target_gen = TargetGraphGenerator(config, generator)
    target_graphs = target_gen.generate_batch(config['target']['num_target_samples'])
    random_graphs = [generator.generate() for _ in range(config['target']['num_target_samples'])]
    
    # Train encoder
    trainer = GraphEncoderTrainer(config)
    encoder, centroid, radius = trainer.train(target_graphs, random_graphs, verbose=True)
    
    # Build target spec
    target_spec = TargetSpec(centroid, radius, encoder, config)
    
    # Estimate P₀
    from tqdm import tqdm
    hits = 0
    for _ in tqdm(range(num_samples), desc="Baseline estimation"):
        g = generator.generate()
        if target_spec.evaluate_graph(g)['hit']:
            hits += 1
    
    p0 = hits / num_samples
    
    print(f"\n" + "="*70)
    print(f"  P₀ = {p0:.8f} ({hits}/{num_samples} hits)")
    print(f"  1/P₀ = {1/p0:.0f}" if p0 > 0 else "  1/P₀ = ∞ (no hits)")
    print("="*70)
    
    return p0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Philosophical Stone Experiment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                        Run with default configuration
  python main.py --config custom.yaml   Use custom configuration
  python main.py --test                 Quick test with reduced parameters
  python main.py --baseline-only        Only estimate baseline P₀
  python main.py --baseline-only -n 50000   Precise P₀ estimation
  python main.py --resume outputs/run_xxx/checkpoints/checkpoint_setup.pt
        """
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=None,
        help='Path to configuration YAML file'
    )
    
    parser.add_argument(
        '--test', '-t',
        action='store_true',
        help='Run in test mode with reduced parameters'
    )
    
    parser.add_argument(
        '--baseline-only', '-b',
        action='store_true',
        help='Only estimate baseline P₀ without training'
    )
    
    parser.add_argument(
        '-n', '--num-samples',
        type=int,
        default=10000,
        help='Number of samples for baseline estimation (default: 10000)'
    )
    
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=None,
        help='Random seed (overrides config)'
    )
    
    parser.add_argument(
        '--device', '-d',
        type=str,
        default=None,
        help='Device (cuda/cpu, overrides config)'
    )
    
    parser.add_argument(
        '--resume', '-r',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Reduce output verbosity'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    if args.test:
        print("Running in TEST MODE with reduced parameters...")
        config = get_test_config()
    else:
        config = load_config(args.config)
    
    # Override with command line args
    if args.seed is not None:
        config['seed'] = args.seed
    if args.device is not None:
        config['device'] = args.device
    
    # Run
    if args.baseline_only:
        p0 = estimate_baseline(config, num_samples=args.num_samples)
        return {'P0': p0}
    else:
        results = run_experiment(config, verbose=not args.quiet, checkpoint_path=args.resume)
        return results


if __name__ == '__main__':
    try:
        results = main()
        
        # Exit code based on success
        if results and 'ratio' in results:
            sys.exit(0 if results['ratio'] >= 10 else 1)
        else:
            sys.exit(0)
            
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted by user.")
        sys.exit(130)
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
