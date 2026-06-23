import random
import torch
import torch.nn as nn
from collections import deque

class ManagerDQN(nn.Module):
    """DQN network for the Manager Agent.
    
    Input state (40D):
        - 25D graph statistics: 5 edge types x [mean_dist, std_dist, min_dist, max_dist, coverage_ratio]
        - 12D candidate actions: 2 agents x [is_restore, is_neg, q_value, node_x, node_y, node_weight]
        - 3D global context: [pos_ratio, neg_ratio, step_progress]
    
    Output actions (4D):
        - 0: select feature_agent
        - 1: select physical_agent
        - 2: skip (execute nothing)
        - 3: execute both agents
    """
    
    def __init__(self, state_dim=40, action_dim=4):
        super(ManagerDQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            
            nn.Linear(128, action_dim)
        )
    
    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        out = self.network(x)
        return out.squeeze(0) if out.size(0) == 1 else out


class ManagerAgent:
    """Centralized manager agent that coordinates feature_agent and physical_agent.
    
    Uses DQN to learn the optimal agent scheduling policy at each step,
    seeking a balance between the conflicting objectives of feature
    optimization and physical optimization.
    
    Action space:
        0: FEATURE_ONLY  - only feature_agent executes
        1: PHYSICAL_ONLY - only physical_agent executes
        2: SKIP          - skip this step (no agent executes)
        3: BOTH          - both agents execute (feature first, then physical)
    """
    
    # Action constants
    FEATURE_ONLY = 0
    PHYSICAL_ONLY = 1
    SKIP = 2
    BOTH = 3
    ACTION_NAMES = ['feature_only', 'physical_only', 'skip', 'both']
    
    def __init__(self, gamma=0.95, epsilon_start=1.0, epsilon_end=0.05,
                 epsilon_decay=0.998, memory_size=20000, batch_size=32, lr=0.001):
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.memory = deque(maxlen=memory_size)
        self.batch_size = batch_size
        self.lr = lr
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = 40
        self.action_dim = 4

        # Initialize networks
        self.policy_net = ManagerDQN(self.state_dim, self.action_dim).to(self.device)
        self.target_net = ManagerDQN(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.criterion = nn.SmoothL1Loss()
        

    
    def get_state(self, env, feature_candidate, physical_candidate):
        """Construct the Manager state vector (40D) from the shared graph state and the sub-agents' candidate actions.
        
        Args:
            env: shared graph optimization environment
            feature_candidate: (action, [is_restore, is_neg, x, y, weight], q_value) feature_agent candidate
            physical_candidate: (action, [is_restore, is_neg, x, y, weight], q_value) physical_agent candidate
            
        Returns:
            40D state tensor:
                25D graph statistics + 12D candidate actions + 3D global context
        """
            # === 25D graph statistics: 5 edge types x [mean, std, min, max, coverage_ratio] ===
        edge_types = ['feature_pos', 'feature_cross', 'physical_pos', 'physical_neg', 'physical_cross']
        # feature_pos/feature_cross use feature_dist; physical_* use physical_dist
        dist_keys = ['feature', 'feature', 'physical', 'physical', 'physical']
        
        graph_state = []
        for edge_type, dist_key in zip(edge_types, dist_keys):
            stats = env.compute_active_statistics(edge_type)
            original_count = env.get_original_pair_count(edge_type)
            coverage = stats['count'] / original_count if original_count > 0 else 0.0
            
            graph_state.extend([
                stats[f'mean_{dist_key}_dist'],
                stats[f'std_{dist_key}_dist'],
                stats[f'min_{dist_key}_dist'],
                stats[f'max_{dist_key}_dist'],
                coverage,
            ])
        
        # === 12D candidate actions: 2 x [is_restore, is_neg, q_value, node_x, node_y, node_weight] ===
        _, feat_enc, feat_q = feature_candidate
        _, phys_enc, phys_q = physical_candidate
        
        candidate_state = [
            feat_enc[0], feat_enc[1], feat_q, feat_enc[2], feat_enc[3], feat_enc[4],
            phys_enc[0], phys_enc[1], phys_q, phys_enc[2], phys_enc[3], phys_enc[4],
        ]
        
        # === 3D global context: [pos_ratio, neg_ratio, step_progress] ===
        pos_ratio = len(env.pos_nodes) / env.pos_nodes_max if env.pos_nodes_max > 0 else 0.0
        neg_ratio = len(env.neg_nodes) / env.neg_nodes_max if env.neg_nodes_max > 0 else 0.0
        step_progress = env.steps / env.max_steps if env.max_steps > 0 else 0.0
        
        global_state = [pos_ratio, neg_ratio, step_progress]
        
        state = torch.tensor(
            graph_state + candidate_state + global_state,
            device=self.device, dtype=torch.float32
        )
        
        return state
    
    def get_action(self, state):
        """epsilon-greedy policy: random exploration early, model argmax later."""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            q_values = self.policy_net(state)
            return q_values.argmax().item()
    
    def get_action_probs(self, state):
        """Get Q-values and probabilities for all actions in the current state (for diagnostics)."""
        with torch.no_grad():
            q_values = self.policy_net(state)
            probs = torch.softmax(q_values, dim=-1)
        return q_values.cpu().numpy(), probs.cpu().numpy()
    

    def calculate_reward(self, dice_change):
        """Manager reward: directly use the DSC change."""
        return dice_change
    
    def allocate_dice_reward(self, manager_action, dice_change):
        """Allocate the Dice-change reward to the selected sub-agent.
        
        Based on the selected action, the Manager allocates the Dice change to the
        corresponding sub-agent as an additional training signal. Consistent with
        the Manager's own reward, both use the DSC change.
        
        Args:
            manager_action: action selected by the Manager (0-3)
            dice_change: DSC change at the current step (current - previous)
            
        Returns:
            dict: {'feature': float, 'physical': float} Dice reward allocated to each agent
        """
        allocation = {'feature': 0.0, 'physical': 0.0}
        
        if manager_action == self.FEATURE_ONLY:
            allocation['feature'] = dice_change
        elif manager_action == self.PHYSICAL_ONLY:
            allocation['physical'] = dice_change
        elif manager_action == self.BOTH:
            # When both agents execute, split the Dice change evenly
            allocation['feature'] = dice_change * 0.5
            allocation['physical'] = dice_change * 0.5
        # SKIP: no allocation
        
        return allocation
    
    def update_epsilon(self):
        """Decay the exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def optimize(self):
        """Sample from the replay buffer and run a batch of DQN training."""
        if len(self.memory) < self.batch_size:
            return
        
        transitions = random.sample(self.memory, self.batch_size)
        
        state_batch = torch.stack([t[0] for t in transitions])
        action_batch = torch.tensor([t[1] for t in transitions], device=self.device, dtype=torch.long)
        reward_batch = torch.tensor([t[2] for t in transitions], device=self.device, dtype=torch.float32)
        next_state_batch = torch.stack([t[3] for t in transitions])
        
        # Current Q values
        current_q = self.policy_net(state_batch).gather(1, action_batch.unsqueeze(1)).squeeze(1)
        
        # Target Q values
        with torch.no_grad():
            next_q = self.target_net(next_state_batch).max(1)[0]
        expected_q = reward_batch + self.gamma * next_q
        
        loss = self.criterion(current_q, expected_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()
    
    def update_target_network(self):
        """Copy the policy_net weights to the target_net."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
