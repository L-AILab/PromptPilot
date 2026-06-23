import numpy as np
import networkx as nx
import random
from utils import *

class NodeOptimizationEnv:
    def __init__(self, G, max_steps, agent_type='feature'):
        """Initialize the graph optimization environment.
        
        Args:
            G: initial graph (networkx MultiGraph)
            max_steps: maximum number of steps
            agent_type: agent type; 'feature' for the feature-distance optimization agent, 'physical' for the physical-distance optimization agent
        """
        self.original_G = G.copy()
        self.G = G.copy()
        # Set the lower/upper bounds for positive and negative nodes
        self.pos_nodes_min = 5  # Lower bound for positive nodes
        self.pos_nodes_max = 10  # Upper bound for positive nodes
        self.neg_nodes_min = 5  # Lower bound for negative nodes
        self.neg_nodes_max = 15  # Upper bound for negative nodes
        
        self.steps = 0
        self.max_steps = max_steps
        self.removed_nodes = set()
        self.agent_type = agent_type  # Agent type
        
        # Initialize other attributes
        self.pos_nodes = [node for node, data in self.G.nodes(data=True) if data.get('category') == 'pos']
        self.neg_nodes = [node for node, data in self.G.nodes(data=True) if data.get('category') == 'neg']
        
        # Initialize edge statistics from the full graph
        self.previous_feature_pos_stats = self.compute_active_statistics('feature_pos')
        self.previous_feature_cross_stats = self.compute_active_statistics('feature_cross')
        self.previous_physical_pos_stats = self.compute_active_statistics('physical_pos')
        self.previous_physical_neg_stats = self.compute_active_statistics('physical_neg')
        self.previous_physical_cross_stats = self.compute_active_statistics('physical_cross')

        # Store statistics of the original full graph as a permanent reference baseline (not overwritten by reset)
        self.original_feature_pos_stats = self.previous_feature_pos_stats
        self.original_feature_cross_stats = self.previous_feature_cross_stats
        self.original_physical_pos_stats = self.previous_physical_pos_stats
        self.original_physical_neg_stats = self.previous_physical_neg_stats
        self.original_physical_cross_stats = self.previous_physical_cross_stats

        self.previous_pos_num = 0
        self.previous_neg_num = 0
        self.features = None  # features attribute
        self.image_size = None  # Image size, set externally
        self.patch_size = None  # Patch size, set externally
        
        # Call reset last
        self.reset()

        self.current_agent_id = 0  # Current agent ID

    def reset(self):
        """Reset the environment.
        
        Start from an empty graph; the agent gradually builds the optimized set of
        prompt points via restore. previous_stats is initialized to the empty state,
        and combined with bootstrapping rewards ensures a non-zero reward signal from the first step.
        """
        self.G = self.original_G.copy()
        self.removed_nodes = set(self.G.nodes())
        # Clear the graph
        self.G.clear()
        self.pos_nodes = []
        self.neg_nodes = []
        self.steps = 0
        self.current_agent_id = 0
        
        # previous_stats is initialized to the empty state (count=0),
        # so the first time an edge is created the bootstrapping reward is triggered
        self.previous_feature_pos_stats = self.compute_active_statistics('feature_pos')
        self.previous_feature_cross_stats = self.compute_active_statistics('feature_cross')
        self.previous_physical_pos_stats = self.compute_active_statistics('physical_pos')
        self.previous_physical_neg_stats = self.compute_active_statistics('physical_neg')
        self.previous_physical_cross_stats = self.compute_active_statistics('physical_cross')
        
        return self.get_state()

    def get_state(self):
        """Get the current state of the environment."""
        return self.G

    def is_valid_node_count(self):
        """Check whether the current positive/negative node counts are within their bounds."""
        return (self.pos_nodes_min <= len(self.pos_nodes) <= self.pos_nodes_max and 
                self.neg_nodes_min <= len(self.neg_nodes) <= self.neg_nodes_max)

    def compute_active_statistics(self, edge_type):
        """Compute distance statistics over the currently active edges of the given type.

        Each edge in the graph stores a single distance as the attribute named by its
        edge type. Feature edge types ('feature_pos', 'feature_cross') carry feature
        distances; physical edge types carry physical distances. Because edges only
        exist between currently restored (active) nodes, iterating over the current
        graph naturally restricts the statistics to active node pairs.

        Returns:
            dict: contains count, mean/std/min/max_feature_dist, mean/std/min/max_physical_dist
        """
        values = list(nx.get_edge_attributes(self.G, edge_type).values())
        is_feature = edge_type in ('feature_pos', 'feature_cross')

        stats = {
            'count': len(values),
            'mean_feature_dist': 0.0,
            'std_feature_dist': 0.0,
            'min_feature_dist': 0.0,
            'max_feature_dist': 0.0,
            'mean_physical_dist': 0.0,
            'std_physical_dist': 0.0,
            'min_physical_dist': 0.0,
            'max_physical_dist': 0.0,
        }

        if values:
            arr = np.array(values, dtype=np.float32)
            prefix = 'feature' if is_feature else 'physical'
            stats[f'mean_{prefix}_dist'] = float(np.mean(arr))
            stats[f'std_{prefix}_dist'] = float(np.std(arr))
            stats[f'min_{prefix}_dist'] = float(np.min(arr))
            stats[f'max_{prefix}_dist'] = float(np.max(arr))

        return stats

    def step(self, action):
        """Perform an action in the environment."""
        node, operation = action
        
        # Execute the operation
        if operation == "remove_pos":
            self.remove_node(node, "pos")
        elif operation == "remove_neg":
            self.remove_node(node, "neg")
        elif operation == "restore_pos":
            self.restore_node(node, "pos")
        elif operation == "restore_neg":
            self.restore_node(node, "neg")
        elif operation == "add":
            self.add_node(node)

        # Compute the reward after the operation (single call to avoid contaminating previous_stats)
        reward = self.calculate_reward(action)
        
        # Update the scheduler (if present)
        if hasattr(self, 'current_agent') and self.current_agent and hasattr(self.current_agent, 'scheduler') and self.current_agent.scheduler:
            # The reward itself is this step's improvement, used directly as the importance signal
            self.current_agent.scheduler.update_importance(node, operation, reward)
        
        # Note: steps is not incremented here; it is managed by the external training loop
        # to avoid double-incrementing steps within the same step_count under BOTH mode
        done = self.is_done()
        
        return self.get_state(), reward, done

    def revertStep(self, action):
        node, operation = action
        if operation == "remove_pos":
            self.restore_node(node, "pos")
        elif operation == "remove_neg":
            self.restore_node(node, "neg")
        elif operation == "restore_pos":
            self.remove_node(node, "pos")
        elif operation == "restore_neg":
            self.remove_node(node, "neg")

    def remove_node(self, node, category):
        """Remove a node from the graph."""
        if node in self.G.nodes and self.G.nodes[node].get('category') == category:
            self.G.remove_node(node)
            self.removed_nodes.add(node)
            if node in self.pos_nodes:
                self.pos_nodes.remove(node)
            elif node in self.neg_nodes:
                self.neg_nodes.remove(node)

    def restore_node(self, node, category):
        """Restore a node to the graph."""
        if node in self.removed_nodes and node in self.original_G.nodes and self.original_G.nodes[node].get('category') == category:
            # Restore the node together with its original attributes
            self.G.add_node(node, **self.original_G.nodes[node])
            self.removed_nodes.remove(node)

            if self.original_G.nodes[node].get('category') == 'pos':
                self.pos_nodes.append(node)
            elif self.original_G.nodes[node].get('category') == 'neg':
                self.neg_nodes.append(node)

            # Restore the edges connecting this node to currently active nodes
            for neighbor in self.original_G.neighbors(node):
                if neighbor in self.G.nodes():
                    for edge in self.original_G.edges(node, data=True):
                        if edge[1] == neighbor:
                            self.G.add_edge(edge[0], edge[1], **edge[2])

    def add_node(self, node):
        """Add a new node to the graph."""
        category = 'pos' if random.random() < 0.5 else 'neg'
        self.G.add_node(node, category=category, weight=1.0)
        self.original_G.add_node(node, category=category, weight=1.0)
        if category == 'pos':
            self.pos_nodes.append(node)
        else:
            self.neg_nodes.append(node)

    def calculate_reward(self, action):
        """Calculate the reward based on the current graph state and operation."""
        reward = 0

        if self.agent_type == 'feature':
            current_feature_pos_stats = self.compute_active_statistics('feature_pos')
            current_feature_cross_stats = self.compute_active_statistics('feature_cross')

            # Positive edge reward - we want smaller feature distances among positive samples
            feature_pos_reward = 0
            if current_feature_pos_stats['count'] > 0 and self.previous_feature_pos_stats['count'] > 0:
                dist_change = self.previous_feature_pos_stats['mean_feature_dist'] - current_feature_pos_stats['mean_feature_dist']
                feature_pos_reward += 1.0 * dist_change

            # Cross edge reward - we want larger feature distances between positive and negative samples
            feature_cross_reward = 0
            if current_feature_cross_stats['count'] > 0 and self.previous_feature_cross_stats['count'] > 0:
                dist_change = current_feature_cross_stats['mean_feature_dist'] - self.previous_feature_cross_stats['mean_feature_dist']
                feature_cross_reward += 1.0 * dist_change

            reward = (feature_pos_reward + feature_cross_reward) / 2

        elif self.agent_type == 'physical':
            current_physical_pos_stats = self.compute_active_statistics('physical_pos')
            current_physical_neg_stats = self.compute_active_statistics('physical_neg')
            current_physical_cross_stats = self.compute_active_statistics('physical_cross')

            # Positive-sample physical distance reward - we want positive samples to be dispersed
            physical_pos_reward = 0
            if current_physical_pos_stats['count'] > 0 and self.previous_physical_pos_stats['count'] > 0:
                dist_change = current_physical_pos_stats['mean_physical_dist'] - self.previous_physical_pos_stats['mean_physical_dist']
                physical_pos_reward += 1.0 * dist_change

            # Negative-sample physical distance reward - we want negative samples to be dispersed
            physical_neg_reward = 0
            if current_physical_neg_stats['count'] > 0 and self.previous_physical_neg_stats['count'] > 0:
                dist_change = current_physical_neg_stats['mean_physical_dist'] - self.previous_physical_neg_stats['mean_physical_dist']
                physical_neg_reward += 1.0 * dist_change

            # Cross physical distance reward - we want positive and negative samples to be physically close
            physical_cross_reward = 0
            if current_physical_cross_stats['count'] > 0 and self.previous_physical_cross_stats['count'] > 0:
                dist_change = self.previous_physical_cross_stats['mean_physical_dist'] - current_physical_cross_stats['mean_physical_dist']
                physical_cross_reward += 1.0 * dist_change

            reward = (physical_pos_reward + physical_neg_reward + physical_cross_reward) / 3

        # Update all previous stats consistently to keep each agent's reward baseline correct in the shared environment
        self.previous_feature_pos_stats = self.compute_active_statistics('feature_pos')
        self.previous_feature_cross_stats = self.compute_active_statistics('feature_cross')
        self.previous_physical_pos_stats = self.compute_active_statistics('physical_pos')
        self.previous_physical_neg_stats = self.compute_active_statistics('physical_neg')
        self.previous_physical_cross_stats = self.compute_active_statistics('physical_cross')

        self.previous_pos_num = len(self.pos_nodes)
        self.previous_neg_num = len(self.neg_nodes)

        return reward
    
    def get_original_pair_count(self, edge_type):
        """Get the total number of edges of the specified type in the original graph, used to compute coverage."""
        count = len(nx.get_edge_attributes(self.original_G, edge_type))
        return max(count, 1)  # Avoid division by zero

    def get_node_position(self, node_id):
        """Convert a node ID to normalized (x, y) coordinates in [0, 1]."""
        if self.image_size is None or self.patch_size is None:
            return 0.0, 0.0
        grid_size = self.image_size // self.patch_size
        row = node_id // grid_size
        col = node_id % grid_size
        x_norm = (col * self.patch_size + self.patch_size // 2) / self.image_size
        y_norm = (row * self.patch_size + self.patch_size // 2) / self.image_size
        return x_norm, y_norm
    
    def is_done(self):
        """Check if the maximum steps have been reached."""
        return self.steps >= self.max_steps