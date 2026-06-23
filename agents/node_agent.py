import random
import torch
import torch.nn as nn
from collections import deque
from agents.node_env import NodeOptimizationEnv
from agents.scheduler import PromptScheduler

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),  
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(256, 512),
            nn.LayerNorm(512), 
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(512, 256),
            nn.LayerNorm(256),  
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(256, action_dim)
        )
        
    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        out = self.network(x)
        return out.squeeze(0) if out.size(0) == 1 else out

class NodeAgent:
    def __init__(self, env:NodeOptimizationEnv, agent_type='feature', alpha=0.1, gamma=0.9, epsilon_start=1.0, epsilon_end=0.1, epsilon_decay=0.995, memory_size=10000, batch_size=64, use_scheduler=False):
        """
        Initialize the node optimization agent.
        
        Args:
            env: environment instance
            agent_type: agent type; 'feature' for the feature-distance optimization agent, 'physical' for the physical-distance optimization agent
            alpha: learning rate
            gamma: discount factor
            epsilon_start: initial exploration rate
            epsilon_end: minimum exploration rate
            epsilon_decay: exploration rate decay
            memory_size: replay buffer size
            batch_size: training batch size
            use_scheduler: whether to use the importance-weight scheduler
        """
        self.env = env
        self.agent_type = agent_type
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.memory = deque(maxlen=memory_size)
        self.best_memory = deque(maxlen=memory_size)
        self.batch_size = batch_size
        
        # DQN networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Set the state dimension according to the agent type
        if self.agent_type == 'feature':
            self.state_dim = 2  # [feature_pos, feature_cross]
        else:
            self.state_dim = 3  # [physical_pos, physical_neg, physical_cross]
        
        self.policy_net = None
        self.target_net = None
        self.optimizer = None
        self.criterion = nn.SmoothL1Loss() 
        
        self.best_pos = 100
        self.best_cross = 0
        self.best_pos_feature_distance = float('inf')
        self.best_cross_feature_distance = float('inf')
        
        self.max_nodes = 1600  # Maximum number of nodes
        self.action_dim = self.max_nodes * 4  # Fixed action space size
        
        self.use_scheduler = use_scheduler
        self.scheduler = PromptScheduler() if use_scheduler else None
        
    def initialize_networks(self, features):
        """Initialize the networks based on the feature tensor."""
        if self.policy_net is not None:
            return  # Networks already initialized, return directly
            
        # Use the fixed action_dim
        action_dim = self.action_dim
        
        # Initialize networks
        self.policy_net = DQN(self.state_dim, action_dim).to(self.device)
        self.target_net = DQN(self.state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.alpha)

    def _get_state_features(self, state):
        # Extract features from the graph as the state vector
        if self.agent_type == 'feature':
            feature_pos_stats = self.env.compute_active_statistics('feature_pos')
            feature_cross_stats = self.env.compute_active_statistics('feature_cross')
            
            feature_pos = feature_pos_stats['mean_feature_dist'] if feature_pos_stats['count'] > 0 else 0
            feature_cross = feature_cross_stats['mean_feature_dist'] if feature_cross_stats['count'] > 0 else 0
            return torch.tensor([feature_pos, feature_cross], device=self.device, dtype=torch.float32)
        else:
            physical_pos_stats = self.env.compute_active_statistics('physical_pos')
            physical_neg_stats = self.env.compute_active_statistics('physical_neg')
            physical_cross_stats = self.env.compute_active_statistics('physical_cross')
            
            physical_pos = physical_pos_stats['mean_physical_dist'] if physical_pos_stats['count'] > 0 else 0
            physical_neg = physical_neg_stats['mean_physical_dist'] if physical_neg_stats['count'] > 0 else 0
            physical_cross = physical_cross_stats['mean_physical_dist'] if physical_cross_stats['count'] > 0 else 0
            return torch.tensor([physical_pos, physical_neg, physical_cross], device=self.device, dtype=torch.float32)

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def get_action(self, state):
        """Select an action to execute.

        Delegates to get_candidate so that action selection logic (including the
        scheduler's importance weighting) is defined in a single place. The Manager
        and the single-agent flow therefore always pick the exact same action.
        """
        action, _, _ = self.get_candidate(state)
        return action

    def get_candidate(self, state):
        """Get candidate action information (without executing) for the Manager Agent's decision.
        
        Returns:
            tuple: (action, action_encoding, q_value)
                - action: (node_id, op_type) candidate action
                - action_encoding: [is_restore, is_neg, node_x, node_y, node_weight] action encoding
                - q_value: float Q-value of the candidate action
                Returns (None, [0.0, 0.0, 0.0, 0.0, 0.0], 0.0) if no action is available
        """
        ACTION_TYPE_ENCODING = {
            "remove_pos": [0.0, 0.0],
            "remove_neg": [0.0, 1.0],
            "restore_pos": [1.0, 0.0],
            "restore_neg": [1.0, 1.0],
        }
        
        NULL_ENCODING = [0.0, 0.0, 0.0, 0.0, 0.0]
        
        if self.policy_net is None:
            if hasattr(self.env, 'features') and self.env.features is not None:
                self.initialize_networks(self.env.features)
            else:
                return None, NULL_ENCODING, 0.0
        
        actions = self.get_possible_actions(state)
        if not actions:
            return None, NULL_ENCODING, 0.0
        
        def _build_encoding(action):
            """Build the action encoding including position and weight."""
            node, action_type = action
            base_enc = ACTION_TYPE_ENCODING.get(action_type, [0.0, 0.0])
            # Normalized node position
            node_x, node_y = self.env.get_node_position(node)
            # Node weight (from the original graph)
            node_weight = self.env.original_G.nodes.get(node, {}).get('weight', 1.0)
            return base_enc + [node_x, node_y, node_weight]
        
        state_tensor = self._get_state_features(state)
        
        # During exploration, pick a random candidate but still return its Q-value
        if random.random() < self.epsilon:
            action = random.choice(actions)
            q_value = self.get_action_value(state, action)
            encoding = _build_encoding(action)
            return action, encoding, q_value
        
        # During exploitation, pick the best candidate by importance-weighted Q-value
        # (kept consistent with get_action so the Manager sees/executes the action the
        # sub-agent would actually take under the scheduler's importance weighting)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            action_mask = torch.zeros_like(q_values, device=self.device)
            valid_nodes = list(self.env.original_G.nodes.keys())
            
            action_type_map = {
                "remove_pos": 0, "remove_neg": 1,
                "restore_pos": 2, "restore_neg": 3
            }
            
            # Node importance scores (base weight x scheduler weight)
            importance_scores = {}
            for node in valid_nodes:
                if node in state.nodes:
                    base_weight = state.nodes[node].get('weight', 1.0)
                    if self.use_scheduler:
                        normalized_scores = self.scheduler.get_normalized_importance()
                        scheduler_weight = normalized_scores.get(node, 0.5)
                        importance_scores[node] = base_weight * scheduler_weight
                    else:
                        importance_scores[node] = base_weight
            
            for act in actions:
                if isinstance(act, tuple) and len(act) == 2:
                    node, action_type = act
                    if node in valid_nodes:
                        node_idx = valid_nodes.index(node)
                        if action_type in action_type_map and node_idx < self.max_nodes:
                            action_idx = node_idx * 4 + action_type_map[action_type]
                            
                            # Apply the same importance weighting as get_action
                            base_weight = importance_scores.get(node, 1.0)
                            if action_type.startswith('remove'):
                                # Higher importance -> lower weight (less likely to be removed)
                                adjusted_weight = 1.0 / (base_weight + 1.0)
                            else:
                                # Higher importance -> higher weight (more likely to be restored)
                                adjusted_weight = base_weight
                            
                            action_mask[action_idx] = adjusted_weight
            
            masked_q = q_values * action_mask - 1e9 * (1 - action_mask)
            best_idx = masked_q.argmax().item()
            best_q = q_values[best_idx].item()
            
            node_idx = best_idx // 4
            action_type_idx = best_idx % 4
            node = valid_nodes[node_idx]
            action_types = ["remove_pos", "remove_neg", "restore_pos", "restore_neg"]
            target_type = action_types[action_type_idx]
            
            action = (node, target_type)
            # Ensure the action is in the list of available actions
            if not any(a[0] == node and a[1] == target_type for a in actions):
                action = random.choice(actions)
                best_q = self.get_action_value(state, action)
            
            encoding = _build_encoding(action)
            return action, encoding, best_q

    def get_action_value(self, state, action):
        """Get the Q-value of a specific action."""
        if self.policy_net is None:
            return 0.0
            
        state_tensor = self._get_state_features(state)
        
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            
            # Convert the action to the corresponding Q-value index
            if isinstance(action, tuple) and len(action) == 2:
                node, action_type = action
                valid_nodes = list(self.env.original_G.nodes.keys())
                
                if node in valid_nodes:
                    node_idx = valid_nodes.index(node)
                    action_type_map = {
                        "remove_pos": 0,
                        "remove_neg": 1,
                        "restore_pos": 2,
                        "restore_neg": 3
                    }
                    
                    if action_type in action_type_map and node_idx < self.max_nodes:
                        action_type_idx = action_type_map[action_type]
                        action_idx = node_idx * 4 + action_type_idx
                        
                        if action_idx < len(q_values):
                            return q_values[action_idx].item()
            
            # Return 0 if the corresponding action index cannot be found
            return 0.0

    def get_possible_actions(self, state):
        actions = []

        restore_pos_actions = [
            (node, "restore_pos")
            for node in self.env.removed_nodes
            if node in self.env.original_G.nodes and self.env.original_G.nodes[node].get('category') == 'pos'
        ]
        restore_neg_actions = [
            (node, "restore_neg")
            for node in self.env.removed_nodes
            if node in self.env.original_G.nodes and self.env.original_G.nodes[node].get('category') == 'neg'
        ]
        remove_pos_actions = [
            (node, "remove_pos")
            for node in state.nodes.keys()
            if node in self.env.original_G.nodes and self.env.original_G.nodes[node].get('category') == 'pos'
        ]
        remove_neg_actions = [
            (node, "remove_neg")
            for node in state.nodes.keys()
            if node in self.env.original_G.nodes and self.env.original_G.nodes[node].get('category') == 'neg'
        ]

        pos_nodes_count = len(self.env.pos_nodes)
        neg_nodes_count = len(self.env.neg_nodes)

        # Decide available operations based on the current node count and bounds (no duplicate additions)
        if pos_nodes_count < self.env.pos_nodes_max:
            actions.extend(restore_pos_actions)
        if pos_nodes_count > self.env.pos_nodes_min:
            actions.extend(remove_pos_actions)

        if neg_nodes_count < self.env.neg_nodes_max:
            actions.extend(restore_neg_actions)
        if neg_nodes_count > self.env.neg_nodes_min:
            actions.extend(remove_neg_actions)

        return actions

    def optimize(self):
        if self.policy_net is None or len(self.memory) < self.batch_size:
            return
            
        transitions = random.sample(self.memory, self.batch_size)
        action_dim = self.policy_net.network[-1].out_features
        
        state_batch = torch.stack([t[0] for t in transitions])
        action_batch = torch.zeros(self.batch_size, action_dim, device=self.device)
        
        valid_nodes = list(self.env.original_G.nodes.keys())
        for i, t in enumerate(transitions):
            action = t[1]
            if not isinstance(action, tuple) or len(action) != 2:
                continue
                
            try:
                node = action[0]
                action_type = action[1]
                
                if node not in valid_nodes:
                    continue
                    
                node_idx = valid_nodes.index(node)
                if node_idx >= self.max_nodes:
                    continue
                
                if action_type.startswith("remove_pos"):
                    action_batch[i, node_idx * 4 + 0] = 1
                elif action_type.startswith("remove_neg"):
                    action_batch[i, node_idx * 4 + 1] = 1
                elif action_type.startswith("restore_pos"):
                    action_batch[i, node_idx * 4 + 2] = 1
                elif action_type.startswith("restore_neg"):
                    action_batch[i, node_idx * 4 + 3] = 1
            except (IndexError, AttributeError, TypeError):
                continue
                
        reward_batch = torch.tensor([t[2] for t in transitions], device=self.device)
        next_state_batch = torch.stack([t[3] for t in transitions])
        
        current_q_values = (self.policy_net(state_batch) * action_batch).sum(dim=1)
        
        with torch.no_grad():
            next_q_values = self.target_net(next_state_batch).max(1)[0]
        
        expected_q_values = reward_batch + self.gamma * next_q_values
        
        loss = self.criterion(current_q_values, expected_q_values).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

    def optimize_single_experience(self, state_tensor, action, reward, next_state_tensor):
        """Immediately learn from a single experience."""
        if self.policy_net is None:
            return
            
        try:
            # Convert the single experience to batch format
            state_batch = state_tensor.unsqueeze(0) if state_tensor.dim() == 1 else state_tensor
            next_state_batch = next_state_tensor.unsqueeze(0) if next_state_tensor.dim() == 1 else next_state_tensor
            
            # Build the action vector
            action_dim = self.policy_net.network[-1].out_features
            action_batch = torch.zeros(1, action_dim, device=self.device)
            
            if isinstance(action, tuple) and len(action) == 2:
                node, action_type = action
                valid_nodes = list(self.env.original_G.nodes.keys())
                
                if node in valid_nodes:
                    node_idx = valid_nodes.index(node)
                    if node_idx < self.max_nodes:
                        if action_type == "remove_pos":
                            action_batch[0, node_idx * 4 + 0] = 1
                        elif action_type == "remove_neg":
                            action_batch[0, node_idx * 4 + 1] = 1
                        elif action_type == "restore_pos":
                            action_batch[0, node_idx * 4 + 2] = 1
                        elif action_type == "restore_neg":
                            action_batch[0, node_idx * 4 + 3] = 1
            
            # Compute Q-values
            current_q_value = (self.policy_net(state_batch) * action_batch).sum(dim=1)
            
            with torch.no_grad():
                next_q_value = self.target_net(next_state_batch).max(1)[0]
                expected_q_value = reward + self.gamma * next_q_value
            
            # Compute the loss and update
            loss = self.criterion(current_q_value, expected_q_value)
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
            self.optimizer.step()
            
        except Exception as e:
            # If learning from a single experience fails, handle silently to avoid disrupting training
            pass

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def replay(self):
        self.optimize()

    def replay_best(self):
        if len(self.best_memory) < self.batch_size:
            return
        old_memory = self.memory
        self.memory = self.best_memory
        self.optimize()
        self.memory = old_memory