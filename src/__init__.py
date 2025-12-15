"""
Stone Experiment - Philosophical Stone Digital Prototype
=========================================================

This package implements a computational experiment demonstrating
the "Philosophical Stone" concept: using patterns from one dynamical
system (Belousov-Zhabotinsky / Gray-Scott reaction) to guide the
generation of structures in another domain (graphs with specific 
semantic properties).

The key idea is that the BZ reaction patterns, through a learned
policy π_Φ, can "bend probability distributions" - making rare
target graph structures much more likely to appear.

Components:
- bz_simulator: Gray-Scott reaction numerical simulation
- vae_bz: β-VAE encoder for BZ patterns
- graph_generator: Stochastic Block Model graph generation
- graph_encoder: Graph feature extraction and embedding
- policy: PPO policy network π_Φ: z_BZ → θ_graph
- observer: O_AI automatic observer/trainer
"""

__version__ = "0.1.0"
__author__ = "Stone Experiment Team"

# Export main classes
from .bz_simulator import GrayScottSimulator, BZPatternGenerator
from .vae_bz import BetaVAE, BZEncoderTrainer
from .graph_generator import SBMGraphGenerator, TargetGraphGenerator
from .graph_encoder import GraphEncoder, GraphEncoderTrainer, TargetSpec, extract_graph_features
from .policy import ActorCritic, PPOTrainer, StonePolicy
from .observer import OAIObserver, CoherenceMonitor, LambdaController

__all__ = [
    # BZ Simulation
    'GrayScottSimulator',
    'BZPatternGenerator',
    
    # VAE
    'BetaVAE',
    'BZEncoderTrainer',
    
    # Graph Generation
    'SBMGraphGenerator',
    'TargetGraphGenerator',
    
    # Graph Encoding
    'GraphEncoder',
    'GraphEncoderTrainer',
    'TargetSpec',
    'extract_graph_features',
    
    # Policy
    'ActorCritic',
    'PPOTrainer',
    'StonePolicy',
    
    # Observer
    'OAIObserver',
    'CoherenceMonitor',
    'LambdaController',
]
