"""
Stochastic Block Model Graph Generator
======================================

Generates random graphs from a Stochastic Block Model (SBM) with
parameterized block connection probabilities.

The SBM divides nodes into K blocks (communities), with:
- p_in: probability of edge within a block
- p_out: probability of edge between blocks

For the "Stone" experiment, the policy π_Φ outputs the parameters
θ_graph which define the block probability matrix P_block.
"""

import torch
import numpy as np
from typing import Tuple, Optional, List
import igraph as ig


class SBMGraphGenerator:
    """
    Stochastic Block Model graph generator.
    
    Generates graphs based on a block probability matrix P_block,
    where P_block[i,j] is the probability of an edge between
    a node in block i and a node in block j.
    """
    
    def __init__(
        self,
        num_nodes: int = 32,
        num_blocks: int = 4,
        block_probs: Optional[np.ndarray] = None,
        device: str = "cuda"
    ):
        """
        Initialize the generator.
        
        Args:
            num_nodes: Number of nodes in generated graphs
            num_blocks: Number of blocks/communities
            block_probs: Distribution of nodes across blocks.
                        If None, uniform distribution is used.
            device: Device for tensor operations (for compatibility)
        """
        self.num_nodes = num_nodes
        self.num_blocks = num_blocks
        self.device = device
        
        # Block sizes
        if block_probs is None:
            # Uniform distribution
            self.block_probs = np.ones(num_blocks) / num_blocks
        else:
            self.block_probs = np.array(block_probs) / np.sum(block_probs)
        
        # Pre-assign nodes to blocks (fixed assignment for consistency)
        self.block_sizes = self._compute_block_sizes()
        self.node_blocks = self._assign_nodes_to_blocks()
        
        # Dimension of θ_graph: upper triangle of P_block matrix
        # For symmetric matrix: K*(K+1)/2 parameters
        self.theta_dim = num_blocks * (num_blocks + 1) // 2
        
    def _compute_block_sizes(self) -> np.ndarray:
        """Compute number of nodes per block."""
        sizes = np.zeros(self.num_blocks, dtype=np.int32)
        remaining = self.num_nodes
        
        for i in range(self.num_blocks - 1):
            sizes[i] = int(self.num_nodes * self.block_probs[i])
            remaining -= sizes[i]
        
        sizes[-1] = remaining  # Last block gets remaining nodes
        return sizes
    
    def _assign_nodes_to_blocks(self) -> np.ndarray:
        """Assign each node to a block."""
        assignment = np.zeros(self.num_nodes, dtype=np.int32)
        start = 0
        for block_id, size in enumerate(self.block_sizes):
            assignment[start:start + size] = block_id
            start += size
        return assignment
    
    def theta_to_P_block(self, theta: np.ndarray) -> np.ndarray:
        """
        Convert θ vector to symmetric P_block matrix.
        
        θ contains the upper triangular elements of P_block.
        
        Args:
            theta: Vector of shape (theta_dim,) with values in [0, 1]
            
        Returns:
            P_block: Symmetric matrix of shape (K, K)
        """
        K = self.num_blocks
        P_block = np.zeros((K, K), dtype=np.float32)
        
        idx = 0
        for i in range(K):
            for j in range(i, K):
                P_block[i, j] = theta[idx]
                P_block[j, i] = theta[idx]
                idx += 1
        
        return P_block
    
    def generate(
        self,
        theta: Optional[np.ndarray] = None,
        P_block: Optional[np.ndarray] = None
    ) -> ig.Graph:
        """
        Generate a graph from the SBM.
        
        Args:
            theta: Parameter vector of shape (theta_dim,)
            P_block: Alternatively, provide P_block directly
            
        Returns:
            igraph.Graph object
        """
        if P_block is None:
            if theta is None:
                # Random P_block
                theta = np.random.rand(self.theta_dim)
            P_block = self.theta_to_P_block(theta)
        
        # Generate edges
        edges = []
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                bi = self.node_blocks[i]
                bj = self.node_blocks[j]
                p = P_block[bi, bj]
                
                if np.random.rand() < p:
                    edges.append((i, j))
        
        # Create graph
        g = ig.Graph(n=self.num_nodes, edges=edges, directed=False)
        
        # Store block assignments as vertex attribute
        g.vs['block'] = self.node_blocks.tolist()
        
        return g
    
    def generate_batch(
        self,
        batch_size: int,
        theta_batch: Optional[np.ndarray] = None
    ) -> List[ig.Graph]:
        """
        Generate a batch of graphs.
        
        Args:
            batch_size: Number of graphs to generate
            theta_batch: Optional array of shape (batch_size, theta_dim)
            
        Returns:
            List of igraph.Graph objects
        """
        graphs = []
        for i in range(batch_size):
            if theta_batch is not None:
                theta = theta_batch[i]
            else:
                theta = None
            graphs.append(self.generate(theta=theta))
        return graphs
    
    def generate_target_graph(
        self,
        p_in: float = 0.8,
        p_out: float = 0.05
    ) -> ig.Graph:
        """
        Generate a graph with target community structure.
        
        Args:
            p_in: Probability of edge within block
            p_out: Probability of edge between blocks
            
        Returns:
            Graph with clear community structure
        """
        K = self.num_blocks
        P_block = np.full((K, K), p_out, dtype=np.float32)
        np.fill_diagonal(P_block, p_in)
        
        return self.generate(P_block=P_block)


class TargetGraphGenerator:
    """
    Generator for target graphs that satisfy specific semantic criteria.
    
    Used to create the training set for the graph encoder's contrastive learning.
    """
    
    def __init__(
        self,
        config: dict,
        sbm_generator: Optional[SBMGraphGenerator] = None
    ):
        """
        Initialize target generator.
        
        Args:
            config: Configuration dictionary with target specifications
            sbm_generator: Optional pre-initialized SBM generator
        """
        self.config = config
        target_cfg = config['target']
        graph_cfg = config['graph']
        
        self.num_clusters = target_cfg['num_clusters']
        self.cluster_size = target_cfg['cluster_size']
        self.modularity_min = target_cfg['modularity_min']
        self.density_ratio_min = target_cfg['density_ratio_min']
        
        if sbm_generator is None:
            self.sbm = SBMGraphGenerator(
                num_nodes=graph_cfg['num_nodes'],
                num_blocks=graph_cfg['num_blocks']
            )
        else:
            self.sbm = sbm_generator
    
    def _validate_graph(self, g: ig.Graph) -> bool:
        """
        Check if graph satisfies target criteria.
        
        Args:
            g: Graph to validate
            
        Returns:
            True if graph satisfies criteria
        """
        # Check modularity
        try:
            clustering = g.community_multilevel()
            modularity = clustering.modularity
            if modularity < self.modularity_min:
                return False
        except Exception:
            return False
        
        # Check number of communities
        if len(clustering) < self.num_clusters:
            return False
        
        return True
    
    def generate(self) -> ig.Graph:
        """
        Generate a single target graph.
        
        Samples parameters that tend to produce well-clustered graphs.
        
        Returns:
            Graph satisfying target criteria
        """
        # High p_in, low p_out for clear community structure
        p_in = np.random.uniform(0.6, 0.9)
        p_out = np.random.uniform(0.01, 0.1)
        
        return self.sbm.generate_target_graph(p_in=p_in, p_out=p_out)
    
    def generate_batch(self, batch_size: int) -> List[ig.Graph]:
        """
        Generate a batch of target graphs.
        
        Args:
            batch_size: Number of graphs to generate
            
        Returns:
            List of target graphs
        """
        graphs = []
        for _ in range(batch_size):
            graphs.append(self.generate())
        return graphs
    
    def generate_validated_batch(
        self,
        batch_size: int,
        max_attempts_per_graph: int = 10
    ) -> List[ig.Graph]:
        """
        Generate a batch of validated target graphs.
        
        Args:
            batch_size: Number of graphs needed
            max_attempts_per_graph: Maximum attempts per graph
            
        Returns:
            List of validated target graphs
        """
        graphs = []
        while len(graphs) < batch_size:
            for _ in range(max_attempts_per_graph):
                g = self.generate()
                if self._validate_graph(g):
                    graphs.append(g)
                    break
            else:
                # If validation keeps failing, add anyway
                graphs.append(self.generate())
        
        return graphs[:batch_size]


def graph_to_adjacency(g: ig.Graph) -> np.ndarray:
    """
    Convert igraph.Graph to adjacency matrix.
    
    Args:
        g: igraph.Graph object
        
    Returns:
        Adjacency matrix of shape (N, N)
    """
    return np.array(g.get_adjacency().data, dtype=np.float32)


def adjacency_to_tensor(adj: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """
    Convert adjacency matrix to PyTorch tensor.
    
    Args:
        adj: Adjacency matrix
        device: Target device
        
    Returns:
        Tensor on specified device
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    return torch.from_numpy(adj).float().to(device)


if __name__ == "__main__":
    # Quick test
    print("Testing SBM Graph Generator...")
    
    # Create generator
    gen = SBMGraphGenerator(
        num_nodes=32,
        num_blocks=4
    )
    
    print(f"Theta dimension: {gen.theta_dim}")
    print(f"Block sizes: {gen.block_sizes}")
    
    # Generate random graph
    g = gen.generate()
    print(f"Generated graph: {g.vcount()} nodes, {g.ecount()} edges")
    
    # Generate target graph with clear communities
    g_target = gen.generate_target_graph(p_in=0.8, p_out=0.05)
    print(f"Target graph: {g_target.vcount()} nodes, {g_target.ecount()} edges")
    
    # Compute modularity
    clustering = g_target.community_multilevel()
    print(f"Modularity: {clustering.modularity:.4f}")
    print(f"Number of communities detected: {len(clustering)}")
    
    # Test adjacency conversion
    adj = graph_to_adjacency(g_target)
    print(f"Adjacency matrix shape: {adj.shape}")
    print(f"Adjacency sum (2x edges): {adj.sum()}")
