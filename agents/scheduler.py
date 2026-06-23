import numpy as np
from collections import defaultdict
import time

class PromptScheduler:
    def __init__(self, min_alpha=0.1, max_alpha=0.5, episode_threshold=1000, time_decay_factor=0.1):
        self.contributions = defaultdict(lambda: {'rewards': [], 'timestamps': [], 'total': 0.0})
        self.episode_count = 0
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.episode_threshold = episode_threshold
        self.time_decay_factor = time_decay_factor
        self.shapley_values = {}  # {node_id: float} cache of the latest Shapley values
        
    def start_new_episode(self):
        """Reset state at the start of a new episode."""
        self.episode_count += 1
        # Clear old contribution records
        for node_data in self.contributions.values():
            node_data['rewards'].clear()
            node_data['timestamps'].clear()
        
    def _calculate_alpha(self):
        """Dynamically compute the decay coefficient."""
        progress = min(self.episode_count / self.episode_threshold, 1.0)
        return self.max_alpha - (self.max_alpha - self.min_alpha) * progress
        
    def _sigmoid_normalize(self, value, max_value):
        """Non-linear normalization using a sigmoid function."""
        if max_value == 0:
            return 0.5
        x = 5 * (value / max_value)
        return 1 / (1 + np.exp(-x))
        
    def _calculate_time_weight(self, timestamp, current_time):
        """Compute a time-based weight."""
        hours_passed = (current_time - timestamp) / 3600
        return np.exp(-self.time_decay_factor * hours_passed)
        
    def update_importance(self, node, operation, reward_diff):
        """Update the importance score of a node."""
        if abs(reward_diff) > 1e-6:
            current_time = time.time()
            node_data = self.contributions[node]
            
            # Record the new contribution
            node_data['rewards'].append(reward_diff)
            node_data['timestamps'].append(current_time)
            
            # Compute the time-weighted contribution
            if node_data['rewards']:
                total_weighted = 0.0
                total_weight = 0.0
                
                for reward, timestamp in zip(node_data['rewards'], node_data['timestamps']):
                    weight = self._calculate_time_weight(timestamp, current_time)
                    total_weighted += reward * weight
                    total_weight += weight
                
                # Update the total contribution using dynamic decay
                alpha = self._calculate_alpha()
                current_contribution = total_weighted / (total_weight + 1e-10)
                node_data['total'] = (alpha * current_contribution + 
                                    (1 - alpha) * node_data['total'])
        
    def get_normalized_importance(self):
        """Return normalized importance scores."""
        if not self.contributions:
            return {}
            
        current_time = time.time()
        # Compute each node's current contribution value
        current_contributions = {}
        for node, data in self.contributions.items():
            if data['rewards']:
                total_weighted = 0.0
                total_weight = 0.0
                for reward, timestamp in zip(data['rewards'], data['timestamps']):
                    weight = self._calculate_time_weight(timestamp, current_time)
                    total_weighted += reward * weight
                    total_weight += weight
                current_contributions[node] = total_weighted / (total_weight + 1e-10)
            else:
                current_contributions[node] = data['total']
        
        # Separate positive and negative contributions
        positive_contrib = {k: v for k, v in current_contributions.items() if v > 0}
        negative_contrib = {k: v for k, v in current_contributions.items() if v <= 0}
        
        normalized_scores = {}
        
        # Normalize positive contributions
        if positive_contrib:
            max_positive = max(positive_contrib.values())
            for k, v in positive_contrib.items():
                sigmoid_value = self._sigmoid_normalize(v, max_positive)
                normalized_scores[k] = 0.5 + 0.5 * sigmoid_value
        
        # Normalize negative contributions
        if negative_contrib:
            min_negative = min(negative_contrib.values())
            for k, v in negative_contrib.items():
                sigmoid_value = self._sigmoid_normalize(v / abs(min_negative), 1.0)
                normalized_scores[k] = 0.5 * sigmoid_value
        
        return normalized_scores

    # ==================== Cooperative Game Theory: Shapley Values ====================

    @staticmethod
    def compute_shapley_loo(active_pos_nodes, active_neg_nodes, eval_fn, min_nodes=3):
        """Leave-One-Out Shapley value approximation based on cooperative game theory.
        
        Each prompt point is treated as a player in a cooperative game, with the coalition value being the Dice score.
        LOO approximation: Shapley(i) ~ V(N) - V(N\\{i})
        
        - Positive Shapley value: removing the point lowers Dice -> the point has a positive contribution and should be kept
        - Negative Shapley value: removing the point raises Dice -> the point is harmful and should be removed
        
        Args:
            active_pos_nodes: list of currently active positive-sample node IDs
            active_neg_nodes: list of currently active negative-sample node IDs
            eval_fn: callable(pos_ids, neg_ids) -> float (Dice score)
            min_nodes: minimum number of nodes to keep per category (no evaluation below this number)
            
        Returns:
            tuple: ({node_id: shapley_value}, baseline_dice_score)
        """
        baseline = eval_fn(active_pos_nodes, active_neg_nodes)
        shapley = {}
        
        for nid in active_pos_nodes:
            remaining = [n for n in active_pos_nodes if n != nid]
            if len(remaining) < min_nodes:
                shapley[nid] = 0.0
                continue
            shapley[nid] = baseline - eval_fn(remaining, active_neg_nodes)
        
        for nid in active_neg_nodes:
            remaining = [n for n in active_neg_nodes if n != nid]
            if len(remaining) < min_nodes:
                shapley[nid] = 0.0
                continue
            shapley[nid] = baseline - eval_fn(active_pos_nodes, remaining)
        
        return shapley, baseline

    def update_shapley_importance(self, shapley_values):
        """Inject Shapley contribution values into the importance tracking system.
        
        The Shapley marginal contribution serves as a reward_diff signal, naturally fused
        with the distance-based reward signal via EMA to jointly determine node importance.
        
        Args:
            shapley_values: {node_id: marginal_contribution}
        """
        self.shapley_values = dict(shapley_values)  # Cache the latest Shapley values
        for node, sv in shapley_values.items():
            self.update_importance(node, 'shapley', sv)
