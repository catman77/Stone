"""
Graph Encoder - Feature Extraction and Embedding
=================================================

Extracts structural features from graphs and maps them to a latent
semantic space S_graph.

Uses fast igraph-based metrics for efficiency:
- Degree statistics
- Clustering coefficient
- Modularity
- Spectral features
- Component analysis

The encoder then maps these features through an MLP to get
the final embedding z_graph.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional, Tuple
import igraph as ig


def extract_graph_features(g: ig.Graph) -> np.ndarray:
    """
    Extract structural features from a graph.
    
    Features (12 total):
    0: Average degree
    1: Max degree
    2: Degree variance
    3: Edge density
    4: Average clustering coefficient
    5: Transitivity (global clustering)
    6: Number of components
    7: Largest component fraction
    8: Modularity (Louvain)
    9: Number of communities (Louvain)
    10: Average path length (or -1 if disconnected)
    11: Diameter (or -1 if disconnected)
    
    Args:
        g: igraph.Graph object
        
    Returns:
        Feature vector of shape (12,)
    """
    n = g.vcount()
    m = g.ecount()
    
    # Handle empty graphs
    if n == 0:
        return np.zeros(12, dtype=np.float32)
    
    features = np.zeros(12, dtype=np.float32)
    
    # Degree statistics
    degrees = np.array(g.degree())
    features[0] = degrees.mean() if len(degrees) > 0 else 0  # Average degree
    features[1] = degrees.max() if len(degrees) > 0 else 0   # Max degree
    features[2] = degrees.var() if len(degrees) > 0 else 0   # Degree variance
    
    # Edge density
    max_edges = n * (n - 1) / 2
    features[3] = m / max_edges if max_edges > 0 else 0
    
    # Clustering
    try:
        local_clustering = g.transitivity_local_undirected(mode="zero")
        features[4] = np.mean(local_clustering)  # Average local clustering
    except Exception:
        features[4] = 0
    
    try:
        features[5] = g.transitivity_undirected()  # Global transitivity
    except Exception:
        features[5] = 0
    
    # Components
    components = g.connected_components(mode="weak")
    features[6] = len(components)  # Number of components
    features[7] = max(len(c) for c in components) / n if n > 0 else 0  # Largest fraction
    
    # Community detection (Louvain/Multilevel)
    try:
        clustering = g.community_multilevel()
        features[8] = clustering.modularity  # Modularity
        features[9] = len(clustering)  # Number of communities
    except Exception:
        features[8] = 0
        features[9] = 1
    
    # Path-based features (only for connected graphs)
    if g.is_connected():
        try:
            # Average path length
            features[10] = g.average_path_length()
            # Diameter
            features[11] = g.diameter()
        except Exception:
            features[10] = -1
            features[11] = -1
    else:
        # For disconnected graphs, compute on largest component
        largest_comp_idx = max(range(len(components)), key=lambda i: len(components[i]))
        subgraph = g.subgraph(components[largest_comp_idx])
        try:
            features[10] = subgraph.average_path_length()
            features[11] = subgraph.diameter()
        except Exception:
            features[10] = -1
            features[11] = -1
    
    return features.astype(np.float32)


def extract_batch_features(graphs: List[ig.Graph]) -> np.ndarray:
    """
    Extract features from a batch of graphs.
    
    Args:
        graphs: List of igraph.Graph objects
        
    Returns:
        Feature array of shape (batch_size, 12)
    """
    features = [extract_graph_features(g) for g in graphs]
    return np.stack(features, axis=0)


class GraphEncoder(nn.Module):
    """
    MLP-based graph encoder.
    
    Maps graph features to latent embedding z_graph.
    """
    
    def __init__(
        self,
        feature_dim: int = 12,
        latent_dim: int = 16,
        hidden_dim: int = 64
    ):
        """
        Initialize the encoder.
        
        Args:
            feature_dim: Number of input features
            latent_dim: Dimension of output embedding
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        
        # Feature normalization (learned)
        self.feature_norm = nn.BatchNorm1d(feature_dim)
        
        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        # Running statistics for feature normalization
        self.register_buffer('feature_mean', torch.zeros(feature_dim))
        self.register_buffer('feature_std', torch.ones(feature_dim))
        
    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor):
        """Set feature normalization statistics."""
        self.feature_mean = mean
        self.feature_std = std.clamp(min=1e-6)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Encode graph features to latent space.
        
        Args:
            features: Feature tensor of shape (B, feature_dim)
            
        Returns:
            Embedding tensor of shape (B, latent_dim)
        """
        # Normalize features
        x = (features - self.feature_mean) / self.feature_std
        
        # Handle NaN/Inf from normalization
        x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # Batch norm (for training stability)
        if x.size(0) > 1:
            x = self.feature_norm(x)
        
        # MLP
        z = self.mlp(x)
        
        return z
    
    def encode_graph(self, g: ig.Graph, device: str = "cuda") -> torch.Tensor:
        """
        Encode a single graph.
        
        Args:
            g: igraph.Graph object
            device: Device for computation
            
        Returns:
            Embedding tensor of shape (latent_dim,)
        """
        features = extract_graph_features(g)
        features_t = torch.from_numpy(features).float().unsqueeze(0)
        
        device = torch.device(device if torch.cuda.is_available() else "cpu")
        features_t = features_t.to(device)
        
        self.eval()
        with torch.no_grad():
            z = self.forward(features_t)
        
        return z.squeeze(0)
    
    def encode_batch(
        self,
        graphs: List[ig.Graph],
        device: str = "cuda"
    ) -> torch.Tensor:
        """
        Encode a batch of graphs.
        
        Args:
            graphs: List of igraph.Graph objects
            device: Device for computation
            
        Returns:
            Embedding tensor of shape (B, latent_dim)
        """
        features = extract_batch_features(graphs)
        features_t = torch.from_numpy(features).float()
        
        device = torch.device(device if torch.cuda.is_available() else "cpu")
        features_t = features_t.to(device)
        
        self.eval()
        with torch.no_grad():
            z = self.forward(features_t)
        
        return z


class GraphEncoderTrainer:
    """
    Trainer for the graph encoder using contrastive learning.
    
    Trains the encoder so that target graphs (well-clustered) are
    mapped to a tight cluster in embedding space, while random
    graphs are mapped farther away.
    """
    
    def __init__(
        self,
        config: dict,
        encoder: Optional[GraphEncoder] = None
    ):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary
            encoder: Optional pre-initialized encoder
        """
        self.config = config
        enc_cfg = config['graph_encoder']
        
        self.device = torch.device(
            config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu'
        )
        
        if encoder is None:
            self.encoder = GraphEncoder(
                feature_dim=enc_cfg['feature_dim'],
                latent_dim=enc_cfg['latent_dim'],
                hidden_dim=enc_cfg['hidden_dim']
            ).to(self.device)
        else:
            self.encoder = encoder.to(self.device)
        
        self.optimizer = torch.optim.Adam(self.encoder.parameters(), lr=1e-3)
        
        # Margin for contrastive loss
        self.margin = 1.0
        
    def compute_contrastive_loss(
        self,
        z_target: torch.Tensor,
        z_random: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute contrastive loss.
        
        Target embeddings should be close to their centroid,
        random embeddings should be far from the target centroid.
        
        Args:
            z_target: Embeddings of target graphs (B, latent_dim)
            z_random: Embeddings of random graphs (B, latent_dim)
            
        Returns:
            Loss value
        """
        # Compute centroid of target embeddings
        centroid = z_target.mean(dim=0, keepdim=True)
        
        # Loss 1: Target embeddings should be close to centroid
        target_dists = torch.norm(z_target - centroid, dim=1)
        loss_compact = target_dists.mean()
        
        # Loss 2: Random embeddings should be far from centroid
        random_dists = torch.norm(z_random - centroid, dim=1)
        loss_separate = torch.relu(self.margin - random_dists).mean()
        
        return loss_compact + loss_separate
    
    def train_step(
        self,
        target_features: torch.Tensor,
        random_features: torch.Tensor
    ) -> float:
        """
        Single training step.
        
        Args:
            target_features: Features of target graphs
            random_features: Features of random graphs
            
        Returns:
            Loss value
        """
        self.encoder.train()
        self.optimizer.zero_grad()
        
        z_target = self.encoder(target_features)
        z_random = self.encoder(random_features)
        
        loss = self.compute_contrastive_loss(z_target, z_random)
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def train(
        self,
        target_graphs: List[ig.Graph],
        random_graphs: List[ig.Graph],
        num_epochs: int = 100,
        batch_size: int = 32,
        verbose: bool = True
    ) -> Tuple[GraphEncoder, torch.Tensor, float]:
        """
        Train the encoder.
        
        Args:
            target_graphs: List of target graphs
            random_graphs: List of random graphs
            num_epochs: Number of training epochs
            batch_size: Batch size
            verbose: Whether to print progress
            
        Returns:
            Tuple of (trained encoder, target centroid, target radius)
        """
        # Extract features
        target_features = torch.from_numpy(
            extract_batch_features(target_graphs)
        ).float().to(self.device)
        
        random_features = torch.from_numpy(
            extract_batch_features(random_graphs)
        ).float().to(self.device)
        
        # Compute normalization statistics
        all_features = torch.cat([target_features, random_features], dim=0)
        feature_mean = all_features.mean(dim=0)
        feature_std = all_features.std(dim=0)
        self.encoder.set_normalization(feature_mean, feature_std)
        
        n_target = target_features.size(0)
        n_random = random_features.size(0)
        
        for epoch in range(num_epochs):
            # Shuffle
            perm_target = torch.randperm(n_target)
            perm_random = torch.randperm(n_random)
            
            epoch_loss = 0.0
            n_batches = max(n_target, n_random) // batch_size + 1
            
            for i in range(n_batches):
                # Sample batches (with wrapping)
                idx_t = perm_target[i * batch_size:(i + 1) * batch_size]
                idx_r = perm_random[i * batch_size:(i + 1) * batch_size]
                
                if len(idx_t) == 0 or len(idx_r) == 0:
                    continue
                
                batch_target = target_features[idx_t % n_target]
                batch_random = random_features[idx_r % n_random]
                
                loss = self.train_step(batch_target, batch_random)
                epoch_loss += loss
            
            if verbose and (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch + 1}/{num_epochs}: Loss = {epoch_loss / n_batches:.4f}")
        
        # Compute final target centroid and radius
        self.encoder.eval()
        with torch.no_grad():
            z_target = self.encoder(target_features)
            centroid = z_target.mean(dim=0)
            
            # Radius: 95th percentile distance
            dists = torch.norm(z_target - centroid, dim=1)
            percentile = self.config['target']['target_radius_percentile']
            radius = torch.quantile(dists, percentile / 100.0)
        
        return self.encoder, centroid, radius.item()


class TargetSpec:
    """
    Specification for target graph structure.
    
    Holds the target centroid and radius in embedding space.
    """
    
    def __init__(
        self,
        centroid: torch.Tensor,
        radius: float,
        encoder: GraphEncoder,
        config: dict
    ):
        """
        Initialize target specification.
        
        Args:
            centroid: Target centroid in embedding space
            radius: Target radius (distance threshold)
            encoder: Trained graph encoder
            config: Configuration dictionary
        """
        self.centroid = centroid
        self.radius = radius
        self.encoder = encoder
        self.config = config
        
        self.device = centroid.device
        
    def compute_distance(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute distance from embedding to target centroid.
        
        Args:
            z: Embedding tensor of shape (B, latent_dim) or (latent_dim,)
            
        Returns:
            Distance(s) to centroid
        """
        if z.dim() == 1:
            z = z.unsqueeze(0)
        return torch.norm(z - self.centroid.unsqueeze(0), dim=1)
    
    def is_in_target(self, z: torch.Tensor) -> torch.Tensor:
        """
        Check if embedding(s) are within target region.
        
        Args:
            z: Embedding tensor
            
        Returns:
            Boolean tensor
        """
        dists = self.compute_distance(z)
        return dists <= self.radius
    
    def compute_reward(
        self,
        z: torch.Tensor,
        smooth: bool = True
    ) -> torch.Tensor:
        """
        Compute reward based on distance to target.
        
        Uses improved reward shaping:
        - Gaussian component for precision near target
        - Linear potential component for gradient far from target  
        - Bonus for hitting the target
        
        The reward is scaled to provide meaningful gradients:
        - Far from target: reward ~0.1-0.3 (still gives gradient)
        - Near target: reward ~0.5-0.8
        - Hit: reward ~1.0+
        
        Args:
            z: Embedding tensor
            smooth: Whether to use smooth reward function
            
        Returns:
            Reward tensor
        """
        dists = self.compute_distance(z)
        
        if smooth:
            # Normalized distance (clamp to avoid extreme values)
            d_norm = torch.clamp(dists / self.radius, min=0.0, max=10.0)
            
            # Component 1: Gaussian for precision near target
            # Use wider Gaussian (sigma=2) so gradient exists further out
            gaussian_reward = torch.exp(-(d_norm / 2.0) ** 2)
            
            # Component 2: Inverse distance potential
            # Gives gradient even when far: 1/(1+d) is ~0.5 at d=1, ~0.1 at d=9
            potential_reward = 1.0 / (1.0 + d_norm)
            
            # Component 3: Hit bonus (significant boost)
            hit = (dists <= self.radius).float()
            hit_bonus = hit * 0.5
            
            # Combine with weights that ensure meaningful reward at all distances:
            # - potential gives base gradient everywhere
            # - gaussian focuses learning near target
            # - hit_bonus rewards success
            reward = 0.3 * gaussian_reward + 0.5 * potential_reward + 0.2 + hit_bonus
            
            # Scale: far away ~0.3, near ~0.7, hit ~1.2
        else:
            # Binary reward
            reward = (dists <= self.radius).float()
        
        return reward
    
    def evaluate_graph(self, g: ig.Graph) -> Dict[str, float]:
        """
        Evaluate a single graph against the target.
        
        Args:
            g: Graph to evaluate
            
        Returns:
            Dictionary with distance, reward, and hit status
        """
        z = self.encoder.encode_graph(g, device=str(self.device))
        dist = self.compute_distance(z).item()
        reward = self.compute_reward(z).item()
        hit = dist <= self.radius
        
        return {
            'distance': dist,
            'reward': reward,
            'hit': hit,
            'embedding': z
        }


if __name__ == "__main__":
    # Quick test
    print("Testing Graph Encoder...")
    
    # Create some test graphs
    from graph_generator import SBMGraphGenerator, TargetGraphGenerator
    
    sbm = SBMGraphGenerator(num_nodes=32, num_blocks=4)
    
    # Generate random and target graphs
    random_graphs = [sbm.generate() for _ in range(50)]
    target_graphs = [sbm.generate_target_graph(p_in=0.8, p_out=0.05) for _ in range(50)]
    
    # Extract features
    random_features = extract_batch_features(random_graphs)
    target_features = extract_batch_features(target_graphs)
    
    print(f"Random features shape: {random_features.shape}")
    print(f"Target features shape: {target_features.shape}")
    
    print("\nSample random graph features:")
    print(random_features[0])
    
    print("\nSample target graph features:")
    print(target_features[0])
    
    # Test encoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = GraphEncoder(feature_dim=12, latent_dim=16).to(device)
    
    features_t = torch.from_numpy(target_features).float().to(device)
    z = encoder(features_t)
    print(f"\nEncoding shape: {z.shape}")
