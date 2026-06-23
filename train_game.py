import os
import sys
import json
import torch
import networkx as nx
import random
import warnings
import numpy as np
from datetime import datetime
from PIL import Image
from agents import NodeOptimizationEnv, NodeAgent, ManagerAgent
from agents.scheduler import PromptScheduler
from utils import calculate_distances, convert_to_edges, calculate_center_points, refine_mask

DINO_MODEL_TYPE = 'dinov2'  # 'dinov2' or 'dinov3'

if DINO_MODEL_TYPE == 'dinov3':
    IMAGE_SIZE = 640
    PATCH_SIZE = 16
else:  # dinov2
    IMAGE_SIZE = 560
    PATCH_SIZE = 14

SIZE = IMAGE_SIZE
BASE_DIR = os.path.dirname(__file__)
DATASET = "VOC"
DATASET_ROOT = os.path.join(BASE_DIR, 'dataset', DATASET)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

USE_BIDIRECTIONAL_MATCHING = True  # True: bidirectional matching, False: unidirectional matching

warnings.filterwarnings('ignore', message='xFormers is not available')

generate_path = os.path.abspath(os.path.join(BASE_DIR, 'feature_matching'))
segment_path = os.path.abspath(os.path.join(BASE_DIR, 'segmenter'))
sys.path.append(segment_path)
sys.path.append(generate_path)

from feature_matching.generate_points import generate, loading_dino
from segmenter.segment import loading_seg, seg_main
from medpy.metric.binary import dc

def calculate_dice_coefficient(pred_mask, gt_mask):
    pred_mask = pred_mask.astype(np.bool_)
    gt_mask = gt_mask.astype(np.bool_)
    return dc(pred_mask, gt_mask)

# Interval (in steps) between Shapley value computations; each costs ~num_nodes extra SAM inferences
SHAPLEY_INTERVAL = 10

def make_shapley_eval_fn(target_image_pil, gt_mask, image_size, patch_size, device, model_seg):
    """Build a Shapley value evaluation callback.

    Returns callable(pos_ids, neg_ids) -> Dice score, used by
    PromptScheduler.compute_shapley_loo.
    """
    def eval_fn(pos_ids, neg_ids):
        if len(pos_ids) == 0:
            return 0.0
        pos_points = calculate_center_points(pos_ids, image_size, patch_size)
        neg_points = calculate_center_points(neg_ids, image_size, patch_size)
        pred_mask = seg_main(target_image_pil, pos_points, neg_points, device, model_seg)
        pred_mask = refine_mask(pred_mask, threshold=0.5)
        return calculate_dice_coefficient(pred_mask, gt_mask)
    return eval_fn

def create_graph_environment(features, positive_indices, negative_indices, image_size, device, max_steps, patch_size, pos_weights=None, neg_weights=None):
    """Create a graph-based optimization environment.

    Args:
        features: feature tensor
        positive_indices: positive sample indices
        negative_indices: negative sample indices
        image_size: image size
        device: torch device
        max_steps: maximum number of steps
        patch_size: patch size (required)
        pos_weights: positive sample weight dict
        neg_weights: negative sample weight dict

    Returns:
        NodeOptimizationEnv instance
    """
    distances = calculate_distances(features, positive_indices, negative_indices, image_size, device, patch_size)
    feature_pos_distances, feature_cross_distances, physical_pos_distances, physical_neg_distances, physical_cross_distances = distances

    edges = [
        convert_to_edges(positive_indices, positive_indices, feature_pos_distances),
        convert_to_edges(positive_indices, positive_indices, physical_pos_distances),
        convert_to_edges(negative_indices, negative_indices, physical_neg_distances),
        convert_to_edges(positive_indices, negative_indices, feature_cross_distances),
        convert_to_edges(positive_indices, negative_indices, physical_cross_distances)
    ]

    G = nx.MultiGraph()

    pos_indices_np = positive_indices.cpu().numpy()
    neg_indices_np = negative_indices.cpu().numpy()

    for idx in pos_indices_np:
        weight = pos_weights.get(idx, 1.0) if pos_weights else 1.0
        G.add_node(idx, category='pos', weight=weight)

    for idx in neg_indices_np:
        weight = neg_weights.get(idx, 1.0) if neg_weights else 1.0
        G.add_node(idx, category='neg', weight=weight)

    for edge_list, weight_type in zip(edges, ['feature_pos', 'physical_pos', 'physical_neg', 'feature_cross', 'physical_cross']):
        G.add_weighted_edges_from(edge_list, weight=weight_type)

    env = NodeOptimizationEnv(G.copy(), max_steps)
    env.features = features
    env.image_size = image_size
    env.patch_size = patch_size

    return env


def train_multi_agents(episodes, output_path, dataset_base_dir, max_steps, category_paths, use_scheduler=True, use_bidirectional=True):
    """Train the multi-agent system: one agent optimizes the feature dimension, the other the physical dimension.

    Args:
        episodes: number of training episodes
        output_path: output path
        dataset_base_dir: dataset root directory
        max_steps: maximum steps per episode
        category_paths: list of all valid category paths
        use_scheduler: whether to use the importance-weight scheduler
        use_bidirectional: whether to use bidirectional matching
    """
    metrics = {
        'rewards': {'feature': [], 'physical': []},
        'manager_rewards': [],
        'manager_action_distribution': [],
        'dice_scores': [],
        'best_dice': -float('inf'),
        'episode_segmentation_stats': [],  # per-episode segmentation statistics
        'category_dice_stats': [],  # per-category Dice statistics
        'episode_dice_scores': []  # per-episode average Dice score
    }
    best_model_states = {'feature': None, 'physical': None, 'manager': None}
    global_best_episode_dice = -float('inf')  # global best per-episode average Dice score
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_path, exist_ok=True)

    print("Loading models...")
    print(f"Using DINO model: {DINO_MODEL_TYPE}")
    model_dino = loading_dino(device, model_type=DINO_MODEL_TYPE)
    model_seg = loading_seg('vitl', device)
    print("Models loaded successfully")

    feature_agent = NodeAgent(None, agent_type='feature', use_scheduler=use_scheduler)
    physical_agent = NodeAgent(None, agent_type='physical', use_scheduler=use_scheduler)
    agents = {
        'feature': feature_agent,
        'physical': physical_agent
    }
    
    manager_agent = ManagerAgent()
    
    for episode in range(episodes):
        print(f"\nEpisode {episode + 1}/{episodes}")
        print(f"Starting processing {len(category_paths)} categories...")
        
        episode_memories = {'feature': [], 'physical': []}
        episode_total_rewards = {'feature': 0, 'physical': 0}
        manager_memories = []
        episode_manager_reward = 0
        episode_action_counts = {0: 0, 1: 0, 2: 0, 3: 0}  # feature/physical/skip/both
        episode_total_segmentations = 0
        episode_total_dice_sum = 0.0
        episode_category_stats = []
        
        for category_idx, category_path in enumerate(category_paths):
            category_name = os.path.basename(category_path)
            print(f"\nCategory {category_idx + 1}/{len(category_paths)}: {category_name}")
            
            reference_image_dir = os.path.join(category_path, 'reference_images')
            reference_mask_dir = os.path.join(category_path, 'reference_masks')
            target_image_dir = os.path.join(category_path, 'target_images')
            target_mask_dir = os.path.join(category_path, 'target_masks')
            
            reference_images = sorted(os.listdir(reference_image_dir))
            target_images = sorted(os.listdir(target_image_dir))
            
            target_image = random.choice(target_images)
            target_image_path = os.path.join(target_image_dir, target_image)
            print(f"Selected target image: {target_image}")
            
            reference_mask_pairs = []
            for ref_image in reference_images:
                mask_name = os.path.splitext(ref_image)[0]
                for ext in ['.png', '.jpg']:
                    temp_mask_path = os.path.join(reference_mask_dir, mask_name + ext)
                    if os.path.exists(temp_mask_path):
                        ref_image_path = os.path.join(reference_image_dir, ref_image)
                        reference_mask_pairs.append((ref_image_path, temp_mask_path))
                        break
                
            print(f"Found {len(reference_mask_pairs)} reference image-mask pairs")
            
            reference_images = []
            reference_masks = []
            
            for ref_image_path, mask_path in reference_mask_pairs:
                ref_image = Image.open(ref_image_path).resize((SIZE, SIZE))
                ref_mask = Image.open(mask_path).resize((SIZE, SIZE))
                reference_images.append(ref_image)
                reference_masks.append(ref_mask)
            
            target_image_pil = Image.open(target_image_path).resize((SIZE, SIZE))
            
            image_inner = reference_images + [target_image_pil]
            
            print(f"Few-shot processing with {len(reference_images)} reference images")
            
            features, pos_indices, neg_indices, pos_weights_tensor, neg_weights_tensor, match_info = generate(
                reference_masks, image_inner, device, model_dino, SIZE, use_bidirectional=use_bidirectional, patch_size=PATCH_SIZE
            )
            
            if pos_indices.numel() == 0 or neg_indices.numel() == 0:
                print("Few-shot feature extraction failed, skipping category")
                continue
            
            print(f"Match statistics per reference image:")
            for i, match in enumerate(match_info['individual_matches']):
                ref_name = os.path.basename(reference_mask_pairs[i][0])
                print(f"Ref {i+1} ({ref_name}): Pos={match['pos_count']}, Neg={match['neg_count']}")
            
            print(f"Final match summary:")
            print(f"Total ref images: {match_info['total_ref_images']}")
            print(f"Final pos points: {match_info['final_pos_count']}")
            print(f"Final neg points: {match_info['final_neg_count']}")
            
            pos_weights = {}
            neg_weights = {}
            
            pos_indices_cpu = pos_indices.cpu().numpy()
            neg_indices_cpu = neg_indices.cpu().numpy()
            pos_weights_cpu = pos_weights_tensor.cpu().numpy()
            neg_weights_cpu = neg_weights_tensor.cpu().numpy()
            
            for i, idx in enumerate(pos_indices_cpu):
                pos_weights[int(idx)] = float(pos_weights_cpu[i])
                
            for i, idx in enumerate(neg_indices_cpu):
                neg_weights[int(idx)] = float(neg_weights_cpu[i])
            
            shared_env = create_graph_environment(
                features, pos_indices, neg_indices, 
                SIZE, device, max_steps,
                pos_weights=pos_weights,
                neg_weights=neg_weights,
                patch_size=PATCH_SIZE
            )
            
            agents['feature'].env = shared_env
            agents['physical'].env = shared_env

            state = shared_env.reset()
            category_rewards = {'feature': 0, 'physical': 0}
            category_manager_reward = 0
            prev_dice_score = 0.0  # used to compute DSC change
            first_dice_computed = False  # first DSC is only a baseline and is not counted as a change
            
            category_segmentation_count = 0
            category_dice_scores = []
            category_dice_sum = 0.0
            category_step_logs = []  # step-level logs
            
            # Initialize candidate actions; reused and refreshed at each step end to avoid recomputation
            feat_candidate = agents['feature'].get_candidate(state)
            phys_candidate = agents['physical'].get_candidate(state)
            step_count = 0
            while step_count < max_steps and not shared_env.is_done():
                step_count += 1
                step_log = {
                    'step': step_count,
                    'category': category_name,
                    'episode': episode + 1,
                    'agents': {}
                }
                
                # === Phase 0: Manager decision (candidate actions precomputed at previous step end) ===
                manager_state = manager_agent.get_state(shared_env, feat_candidate, phys_candidate)
                manager_action = manager_agent.get_action(manager_state)
                episode_action_counts[manager_action] += 1
                
                if manager_action == ManagerAgent.FEATURE_ONLY:
                    agents_to_execute = ['feature']
                elif manager_action == ManagerAgent.PHYSICAL_ONLY:
                    agents_to_execute = ['physical']
                elif manager_action == ManagerAgent.SKIP:
                    agents_to_execute = []
                else:  # BOTH
                    agents_to_execute = ['feature', 'physical']
                
                action_name = ManagerAgent.ACTION_NAMES[manager_action]
                
                agent_actions = {}
                for exec_type in agents_to_execute:
                    candidate_action = feat_candidate[0] if exec_type == 'feature' else phys_candidate[0]
                    if candidate_action is not None:
                        agent_actions[exec_type] = candidate_action

                # Default to the previous DSC so that steps which do not produce a fresh
                # segmentation evaluation keep the score unchanged (dice_change == 0),
                # instead of falsely dropping to 0 and generating a large negative reward.
                step_dice_score = prev_dice_score
                step_done = False
                
                # === Phase 1: execute the selected sub-agents and collect base rewards ===
                # Each agent first executes an action to get its base reward (feature/geometry distribution); results are buffered
                step_agent_results = {}  # {exec_type: {state_tensor, action, base_reward, next_state_tensor, ...}}
                
                for i, exec_type in enumerate(agents_to_execute):
                    if exec_type not in agent_actions:
                        continue
                    
                    # In BOTH mode, the second agent recomputes its candidate from the updated shared state
                    if i > 0:
                        fresh_candidate = agents[exec_type].get_candidate(state)
                        if fresh_candidate[0] is None:
                            continue
                        agent_actions[exec_type] = fresh_candidate[0]
                    
                    agent = agents[exec_type]
                    shared_env.agent_type = exec_type
                    shared_env.current_agent = agent
                    action = agent_actions[exec_type]
                    
                    current_pos_count = len([node for node in state.nodes.keys() if state.nodes[node]['category'] == 'pos'])
                    current_neg_count = len([node for node in state.nodes.keys() if state.nodes[node]['category'] == 'neg'])
                    
                    state_tensor = agent._get_state_features(state)
                    next_state, base_reward, done = shared_env.step(action)
                    
                    # Adjust the base reward by node weight
                    adjusted_reward = base_reward
                    if isinstance(action, tuple) and len(action) == 2:
                        node, action_type = action
                        weight = 1.0
                        if node in shared_env.G.nodes:
                            weight = shared_env.G.nodes[node].get('weight', 1.0)
                        
                        if action_type.startswith('remove'):
                            adjusted_reward = base_reward * (1.0 / weight)
                        else:
                            adjusted_reward = base_reward * weight
                    
                    next_state_tensor = agent._get_state_features(next_state)
                    
                    step_agent_results[exec_type] = {
                        'state': state,
                        'action': action,
                        'base_reward': adjusted_reward,
                        'next_state': next_state,
                        'state_tensor': state_tensor,
                        'next_state_tensor': next_state_tensor,
                        'done': done,
                        'pos_count': current_pos_count,
                        'neg_count': current_neg_count,
                    }
                    
                    state = next_state
                    
                    if done:
                        step_done = True
                        break
                
                # === Phase 2: DSC evaluation (computed from the current shared-environment state) ===
                # On SKIP the state is unchanged, so keep the previous DSC score
                eval_state = state
                eval_pos_count = len([n for n in eval_state.nodes.keys() if eval_state.nodes[n]['category'] == 'pos'])
                eval_neg_count = len([n for n in eval_state.nodes.keys() if eval_state.nodes[n]['category'] == 'neg'])
                nodes_valid = (eval_pos_count >= 5 and eval_neg_count >= 5)
                
                if nodes_valid and step_agent_results:
                    eval_pos_ids = [n for n in eval_state.nodes.keys() if eval_state.nodes[n]['category'] == 'pos']
                    eval_neg_ids = [n for n in eval_state.nodes.keys() if eval_state.nodes[n]['category'] == 'neg']
                    
                    pos_points = calculate_center_points(eval_pos_ids, SIZE, PATCH_SIZE)
                    neg_points = calculate_center_points(eval_neg_ids, SIZE, PATCH_SIZE)
                    
                    target_image_pil = Image.open(target_image_path).resize((SIZE, SIZE))
                    pred_mask = seg_main(target_image_pil, pos_points, neg_points, device, model_seg)
                    pred_mask = refine_mask(pred_mask, threshold=0.5)
                    
                    target_name = os.path.splitext(target_image)[0]
                    target_mask_path = None
                    for ext in ['.png', '.jpg']:
                        temp_target_mask_path = os.path.join(target_mask_dir, target_name + ext)
                        if os.path.exists(temp_target_mask_path):
                            target_mask_path = temp_target_mask_path
                            break
                    
                    if target_mask_path:
                        gt_mask = np.array(Image.open(target_mask_path).resize((SIZE, SIZE)).convert('L'))
                        gt_mask = (gt_mask > 127).astype(np.uint8) * 255
                        
                        step_dice_score = calculate_dice_coefficient(pred_mask, gt_mask)
                        category_segmentation_count += 1
                        category_dice_scores.append(step_dice_score)
                        category_dice_sum += step_dice_score
                        
                        if step_dice_score > metrics['best_dice']:
                            metrics['best_dice'] = step_dice_score
                        
                        # === Phase 2.5: Shapley value computation based on cooperative game theory (periodic) ===
                        # Every SHAPLEY_INTERVAL steps, compute LOO Shapley values for the current prompt set
                        # to quantify each point's marginal contribution and guide the RL agent's restore/remove decisions
                        if use_scheduler and step_count % SHAPLEY_INTERVAL == 0:
                            shapley_eval_fn = make_shapley_eval_fn(
                                target_image_pil, gt_mask, SIZE, PATCH_SIZE, device, model_seg
                            )
                            shapley_vals, shapley_base = PromptScheduler.compute_shapley_loo(
                                eval_pos_ids, eval_neg_ids, shapley_eval_fn, min_nodes=3
                            )
                            for agent in agents.values():
                                if agent.scheduler:
                                    agent.scheduler.update_shapley_importance(shapley_vals)
                
                metrics['dice_scores'].append(step_dice_score)
                
                # === Phase 3: compute DSC change, shared by Manager and sub-agent Dice rewards ===
                # On the first successful DSC computation, set it as a baseline only (avoid a spurious large positive reward)
                if not first_dice_computed and step_dice_score > 0:
                    first_dice_computed = True
                    dice_change = 0.0
                else:
                    dice_change = step_dice_score - prev_dice_score
                prev_dice_score = step_dice_score
                
                dice_allocation = manager_agent.allocate_dice_reward(manager_action, dice_change)
                
                # Combine base reward + Manager-allocated Dice reward and store in the replay buffer
                for exec_type, result in step_agent_results.items():
                    base_r = result['base_reward'] * 10  # scale up base reward to balance with dice reward
                    dice_r = dice_allocation.get(exec_type, 0.0)
                    combined_reward = base_r + dice_r
                    
                    episode_memories[exec_type].append((
                        result['state_tensor'],
                        result['action'],
                        combined_reward,
                        result['next_state_tensor']
                    ))
                    
                    category_rewards[exec_type] += combined_reward
                    
                    step_log['agents'][exec_type] = {
                        'pos_count': result['pos_count'],
                        'neg_count': result['neg_count'],
                        'nodes_valid': (result['pos_count'] >= 5 and result['neg_count'] >= 5),
                        'selected': True,
                        'base_reward': base_r,
                        'dice_reward': dice_r,
                        'total_reward': combined_reward
                    }
                
                for agent_type in ['feature', 'physical']:
                    if agent_type not in step_agent_results:
                        pos_count = len([n for n in state.nodes.keys() if state.nodes[n]['category'] == 'pos'])
                        neg_count = len([n for n in state.nodes.keys() if state.nodes[n]['category'] == 'neg'])
                        step_log['agents'][agent_type] = {
                            'pos_count': pos_count,
                            'neg_count': neg_count,
                            'nodes_valid': (pos_count >= 5 and neg_count >= 5),
                            'selected': False
                        }
                
                # === Phase 4: Manager's own reward and experience collection ===
                manager_reward = manager_agent.calculate_reward(dice_change)

                # Increment the step counter once per step (avoid double increment in BOTH mode)
                shared_env.steps += 1

                # Refresh candidate actions for the next step and build next_manager_state
                feat_candidate = agents['feature'].get_candidate(state)
                phys_candidate = agents['physical'].get_candidate(state)
                next_manager_state = manager_agent.get_state(shared_env, feat_candidate, phys_candidate)
                manager_memories.append((manager_state, manager_action, manager_reward, next_manager_state))
                category_manager_reward += manager_reward
                
                step_log['manager_action'] = action_name
                step_log['manager_reward'] = manager_reward
                step_log['dice_allocation'] = dice_allocation
                
                category_step_logs.append(step_log)
                
                if step_done:
                    break
            
            for agent_type in ['feature', 'physical']:
                episode_total_rewards[agent_type] += category_rewards[agent_type]
            episode_manager_reward += category_manager_reward
            
            if category_segmentation_count > 0:
                category_avg_dice = category_dice_sum / category_segmentation_count
                print(f"Category {category_name} complete:")
                print(f"Segmentations={category_segmentation_count}, Avg DSC={category_avg_dice:.4f}")
                print(f"Training Rewards: Feature={category_rewards['feature']:.2f}, Physical={category_rewards['physical']:.2f}")
                print(f"Manager Reward: {category_manager_reward:.2f}")
                
                category_stats = {
                    'category_name': category_name,
                    'episode': episode + 1,
                    'segmentation_count': category_segmentation_count,
                    'avg_dice': category_avg_dice,
                    'dice_scores': category_dice_scores.copy(),
                    'feature_training_reward': category_rewards['feature'],
                    'physical_training_reward': category_rewards['physical'],
                    'manager_reward': category_manager_reward,
                    'step_logs': category_step_logs.copy(),
                    'total_steps': step_count
                }
                episode_category_stats.append(category_stats)
                metrics['category_dice_stats'].append(category_stats)
                
                episode_total_segmentations += category_segmentation_count
                episode_total_dice_sum += category_dice_sum
            else:
                print(f"    Category {category_name} complete - no segmentation performed")
                print(f"    Training Rewards: Feature={category_rewards['feature']:.2f}, Physical={category_rewards['physical']:.2f}")
                
                category_stats = {
                    'category_name': category_name,
                    'episode': episode + 1,
                    'segmentation_count': 0,
                    'avg_dice': 0.0,
                    'dice_scores': [],
                    'feature_training_reward': category_rewards['feature'],
                    'physical_training_reward': category_rewards['physical'],
                    'manager_reward': category_manager_reward,
                    'step_logs': category_step_logs.copy(),
                    'total_steps': step_count
                }
                episode_category_stats.append(category_stats)
                metrics['category_dice_stats'].append(category_stats)
        
        episode_avg_dice = episode_total_dice_sum / episode_total_segmentations if episode_total_segmentations > 0 else 0.0
        episode_stats = {
            'episode': episode + 1,
            'total_segmentations': episode_total_segmentations,
            'total_categories': len(category_paths),
            'avg_dice': episode_avg_dice,
            'category_stats': episode_category_stats.copy()
        }
        metrics['episode_segmentation_stats'].append(episode_stats)
        metrics['episode_dice_scores'].append(episode_avg_dice)
        metrics['manager_rewards'].append(episode_manager_reward)
        metrics['manager_action_distribution'].append(dict(episode_action_counts))
        
        if episode_avg_dice > global_best_episode_dice:
            global_best_episode_dice = episode_avg_dice
            
            best_model_path = os.path.join(output_path, 'best_models')
            os.makedirs(best_model_path, exist_ok=True)
            
            for agent_type, agent in agents.items():
                if agent.policy_net is None:
                    print(f"  Skipping save for {agent_type} agent: policy_net not initialized yet")
                    continue
                best_model_states[agent_type] = agent.policy_net.state_dict().copy()
                torch.save(best_model_states[agent_type], 
                         os.path.join(best_model_path, f'best_model_{agent_type}.pkl'))
            
            best_model_states['manager'] = manager_agent.policy_net.state_dict().copy()
            torch.save(best_model_states['manager'],
                     os.path.join(best_model_path, 'best_model_manager.pkl'))
            
            print(f"New global best episode! Episode {episode + 1} avg DSC={episode_avg_dice:.4f}, models saved")
        else:
            print(f"Episode {episode + 1} avg DSC={episode_avg_dice:.4f} (global best: {global_best_episode_dice:.4f})")
        
        print(f"\nEpisode {episode + 1} complete")
        print(f"Best DSC={metrics['best_dice']:.4f}")
        print(f"Episode segmentations={episode_total_segmentations}, Avg DSC={episode_avg_dice:.4f}")
        print(f"Manager action distribution: {dict(episode_action_counts)}")
        for agent_type, reward in episode_total_rewards.items():
            print(f"{agent_type.capitalize()} agent total reward={reward:.4f}")
        print(f"Manager total reward={episode_manager_reward:.4f}")
        
        for agent_type in ['feature', 'physical']:
            metrics['rewards'][agent_type].append(episode_total_rewards[agent_type])
        
        print("\nEpisode-level global batch optimization...")
        for agent_type, agent in agents.items():
            episode_experiences = episode_memories[agent_type]
            for experience in episode_experiences:
                agent.memory.append(experience)
            
            print(f"{agent_type.capitalize()} agent: collected {len(episode_experiences)} experiences")
            
            agent.update_epsilon()
            
            if len(agent.memory) >= agent.batch_size:
                num_batches = max(10, len(episode_experiences) // agent.batch_size)
                for _ in range(num_batches):
                    agent.replay()
                print(f"  Completed {num_batches} batch updates using global experiences")
                print(f"  Epsilon: {agent.epsilon:.3f}, Total memory size: {len(agent.memory)}")
            else:
                print(f"  Insufficient memory for batch optimization (need {agent.batch_size}, have {len(agent.memory)})")
                print(f"  Epsilon: {agent.epsilon:.3f}")
        
        if episode % 10 == 0:
            for agent_type, agent in agents.items():
                if agent.policy_net is not None:
                    agent.update_target_network()
                    print(f"  {agent_type.capitalize()} target network updated")
            manager_agent.update_target_network()
            print(f"  Manager target network updated")
        
        print(f"Episode {episode + 1} complete")
        
        # === Manager Agent batch training ===
        print(f"\nManager Agent batch optimization...")
        for mem in manager_memories:
            manager_agent.memory.append(mem)
        manager_agent.update_epsilon()
        
        if len(manager_agent.memory) >= manager_agent.batch_size:
            num_manager_batches = max(10, len(manager_memories) // manager_agent.batch_size)
            for _ in range(num_manager_batches):
                manager_agent.optimize()
            print(f"  Manager: {num_manager_batches} batch updates, Epsilon: {manager_agent.epsilon:.3f}, Memory: {len(manager_agent.memory)}")
        else:
            print(f"  Manager: insufficient memory for batch optimization, Epsilon: {manager_agent.epsilon:.3f}")
        
        if (episode + 1) % 50 == 0:
            periodic_model_path = os.path.join(output_path, 'periodic_models')
            os.makedirs(periodic_model_path, exist_ok=True)
            for agent_type, agent in agents.items():
                if agent.policy_net is None:
                    continue
                model_save_path = os.path.join(periodic_model_path, f'periodic_model_ep{episode+1}_{agent_type}.pkl')
                torch.save(agent.policy_net.state_dict(), model_save_path)
            manager_save_path = os.path.join(periodic_model_path, f'periodic_model_ep{episode+1}_manager.pkl')
            torch.save(manager_agent.policy_net.state_dict(), manager_save_path)
            print(f"Periodic model saved at episode {episode+1}")

    return metrics

def main():
    episodes = 200
    max_steps = 100
    
    current_time = datetime.now().strftime("%Y%m%d_%H%M")
    output_path = os.path.join(BASE_DIR, 'train', current_time)
    os.makedirs(output_path, exist_ok=True)
    
    classes = os.listdir(DATASET_ROOT)
    classes = [c for c in classes if os.path.isdir(os.path.join(DATASET_ROOT, c))]
    
    print(f"Found {len(classes)} categories in { DATASET } dataset")
    
    valid_category_paths = []
    for category in classes:
        category_path = os.path.join(DATASET_ROOT, category)
        
        required_dirs = ['reference_images', 'reference_masks', 'target_images', 'target_masks']
        if all(os.path.exists(os.path.join(category_path, dir_name)) for dir_name in required_dirs):
            valid_category_paths.append(category_path)
        else:
            print(f"Warning: Skipping category {category} - missing required directories")
    
    if not valid_category_paths:
        print("Error: No valid categories found!")
        return
        
    print(f"Found {len(valid_category_paths)} valid categories for training")
    
    config = {
        'agent_types': ['feature', 'physical', 'manager'],
        'episodes': episodes,
        'max_steps': max_steps,
        'dataset': DATASET,
        'valid_categories': [os.path.basename(path) for path in valid_category_paths],
        'image_size': SIZE,
        'manager_action_space': ['feature_only', 'physical_only', 'skip', 'both'],
    }
    with open(os.path.join(output_path, 'config.json'), 'w') as f:
        json.dump(config, f)
    
    train_multi_agents(
        episodes=episodes,
        output_path=output_path,
        dataset_base_dir=DATASET_ROOT, 
        max_steps=max_steps,
        category_paths=valid_category_paths,  
        use_bidirectional=USE_BIDIRECTIONAL_MATCHING  
    )
    
    print(f"Training metrics saved to: {output_path}")

if __name__ == "__main__":
    main()
