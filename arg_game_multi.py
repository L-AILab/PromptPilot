import os
import sys
import argparse
import warnings
import torch
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

BASE_DIR = os.path.dirname(__file__)
generate_path = os.path.abspath(os.path.join(BASE_DIR, 'feature_matching'))
segment_path = os.path.abspath(os.path.join(BASE_DIR, 'segmenter'))
sys.path.append(segment_path)
sys.path.append(generate_path)

from segmenter.segment import loading_seg, seg_main
from feature_matching.generate_points import generate, loading_dino
from agents import NodeOptimizationEnv, NodeAgent, ManagerAgent
from utils import calculate_distances, convert_to_edges, calculate_center_points, refine_mask

warnings.filterwarnings("ignore")

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='./dataset', help='Dataset root directory')
    parser.add_argument('--dataset', type=str, default='VOC', help='Dataset name (ISIC | FSS | Kvasir | TEM | Flare | MSMT | VOC)')
    parser.add_argument('--ckpt', type=str, default='vitl', help='SAM checkpoint type (vitb | vitl | vith)')
    parser.add_argument('--ref_idx', type=str, default=0, help='Reference image index, e.g., 0')
    parser.add_argument('--use_bidirectional', type=str, default='True', help='Use bidirectional matching (True | False)')
    parser.add_argument('--image_size', type=int, default=560, help='Image size for processing')
    parser.add_argument('--output', type=str, default='./results', help='Output directory for results')
    parser.add_argument('--model_type', type=str, default='fore_unuse', help='Model type (fore_unuse | fore_use | each_use | each_unuse)')
    parser.add_argument('--dino_model_type', type=str, default='dinov2', help='DINO model type (dinov2 | dinov3)')
    parser.add_argument('--use_scheduler', type=str, default='True', help='Use importance weight scheduler (True | False)')
    return parser.parse_args()

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def create_graph_environment(features, positive_indices, negative_indices, image_size, device, max_steps, patch_size, pos_weights=None, neg_weights=None):
    """Create the graph-based optimization environment.
    
    Args:
        features: Feature tensor
        positive_indices: Positive sample indices
        negative_indices: Negative sample indices
        image_size: Image size
        device: Computing device
        max_steps: Maximum steps
        patch_size: Patch size (required parameter)
        pos_weights: Positive weights (optional)
        neg_weights: Negative weights (optional)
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

def get_category_paths(data_root, output_root, dataset, category):
    """
    Get the relevant paths for a given dataset and category.
    """
    data_dir = os.path.join(data_root, dataset, category)
    reference_image_dir = os.path.join(data_dir, 'reference_images')
    mask_dir = os.path.join(data_dir, 'reference_masks')
    image_dir = os.path.join(data_dir, 'target_images')  # Path for test images
    results_dir = os.path.join(output_root, dataset, category)
    point_masks_dir = os.path.join(results_dir, 'masks_point')  # Point-prompt results
    final_prompts_dir = os.path.join(results_dir, 'final_prompts_image')  # Directory for final prompts
    before_dir = os.path.join(results_dir, 'before')  # Directory for prompt points before optimization
    after_dir = os.path.join(results_dir, 'after')  # Directory for prompt points after optimization
    
    os.makedirs(point_masks_dir, exist_ok=True)
    os.makedirs(final_prompts_dir, exist_ok=True)
    os.makedirs(before_dir, exist_ok=True)
    os.makedirs(after_dir, exist_ok=True)
    
    return {
        'data_dir': data_dir,
        'reference_image_dir': reference_image_dir,
        'mask_dir': mask_dir,
        'image_dir': image_dir,
        'results_dir': results_dir,
        'point_masks_dir': point_masks_dir,
        'final_prompts_dir': final_prompts_dir,
        'before_dir': before_dir,
        'after_dir': after_dir
    }

def load_models(device, sam_type='vitl', dino_model_type='dinov2'):
    """
    Load the segmentation model and DINO feature extractor.
    """
    model_seg = loading_seg(sam_type, device)
    model_dino = loading_dino(device, model_type=dino_model_type)
    return model_seg, model_dino

def load_agents():
    """
    Load the feature-optimization and physical-optimization agents.
    """
    global args
    model_type = getattr(args, 'model_type', 'fore_unuse')

    dummy_graph = nx.MultiGraph()
    dummy_graph.add_node(0, category='pos', weight=1.0)  # Add a dummy node

    feature_env = NodeOptimizationEnv(dummy_graph, max_steps=100, agent_type='feature')
    physical_env = NodeOptimizationEnv(dummy_graph.copy(), max_steps=100, agent_type='physical')
    use_scheduler = getattr(args, 'use_scheduler', True)
    feature_agent = NodeAgent(feature_env, agent_type='feature', use_scheduler=use_scheduler)
    physical_agent = NodeAgent(physical_env, agent_type='physical', use_scheduler=use_scheduler)

    dummy_features = torch.randn(1, 1024)  # Feature dimension
    feature_agent.initialize_networks(dummy_features)
    physical_agent.initialize_networks(dummy_features)

    feature_model_path = os.path.join(BASE_DIR, 'model', model_type, 'best_model_feature.pkl')
    physical_model_path = os.path.join(BASE_DIR, 'model', model_type, 'best_model_physical.pkl')
    if not os.path.exists(feature_model_path) or not os.path.exists(physical_model_path):
        raise FileNotFoundError(f"Model files not found in {model_type}.")
    feature_agent.policy_net.load_state_dict(torch.load(feature_model_path))
    physical_agent.policy_net.load_state_dict(torch.load(physical_model_path))

    feature_agent.policy_net.eval()
    physical_agent.policy_net.eval()

    feature_agent.epsilon = 0.0
    physical_agent.epsilon = 0.0
    
    manager_agent = ManagerAgent()
    manager_model_path = os.path.join(BASE_DIR, 'model', model_type, 'best_model_manager.pkl')
    if os.path.exists(manager_model_path):
        manager_agent.policy_net.load_state_dict(torch.load(manager_model_path))
        manager_agent.policy_net.eval()
        manager_agent.epsilon = 0.0
        print("Manager agent loaded successfully")
    else:
        print("Warning: Manager model not found, using untrained manager")
        manager_agent.epsilon = 0.0
    
    return feature_agent, physical_agent, manager_agent

def process_single_image(feature_agent, physical_agent, manager_agent, model_dino, model_seg, image_name, reference_mask_pairs, paths, args):
    try:
        image_path = os.path.join(paths['image_dir'], image_name)
        if not os.path.exists(image_path):
            print(f"Error: Target image not found: {image_path}")
            return
            
        try:
            image = Image.open(image_path).resize((args.image_size, args.image_size))
        except Exception as e:
            print(f"Error: Failed to load target image {image_name}: {e}")
            return
        
        print(f"\nProcessing first reference image for target {image_name} (one-shot mode)")
        
        reference_images = []
        reference_masks = []
        
        try:
            ref_image_path, mask_path = reference_mask_pairs[int(args.ref_idx)]
            
            if not os.path.exists(ref_image_path) or not os.path.exists(mask_path):
                print(f"Error: First reference image or mask not found: {ref_image_path} or {mask_path}")
                return
            
            reference_image = Image.open(ref_image_path).resize((args.image_size, args.image_size))
            reference_mask = Image.open(mask_path).resize((args.image_size, args.image_size))
            reference_images.append(reference_image)
            reference_masks.append(reference_mask)
            
            image_inner = reference_images + [image]
            
            features, all_pos_indices, all_neg_indices, pos_weights_tensor, neg_weights_tensor, match_info = generate(
                reference_masks, image_inner, DEVICE, model_dino, args.image_size, use_bidirectional=args.use_bidirectional, patch_size=args.patch_size
            )
            
            if (features is None or all_pos_indices.numel() == 0 or all_neg_indices.numel() == 0 or 
                pos_weights_tensor is None or neg_weights_tensor is None):
                print(f"One-shot feature extraction failed for {image_name}")
                return
            
            pos_weights = {}
            neg_weights = {}
            
            pos_indices_cpu = all_pos_indices.cpu().numpy()
            neg_indices_cpu = all_neg_indices.cpu().numpy()
            pos_weights_cpu = pos_weights_tensor.cpu().numpy()
            neg_weights_cpu = neg_weights_tensor.cpu().numpy()
            
            for i, idx in enumerate(pos_indices_cpu):
                pos_weights[int(idx)] = float(pos_weights_cpu[i])
                
            for i, idx in enumerate(neg_indices_cpu):
                neg_weights[int(idx)] = float(neg_weights_cpu[i])
            
            base_name = os.path.splitext(image_name)[0]
            
            initial_pos_points = calculate_center_points(all_pos_indices.cpu().numpy(), args.image_size, args.patch_size)
            initial_neg_points = calculate_center_points(all_neg_indices.cpu().numpy(), args.image_size, args.patch_size)
            
            if len(initial_pos_points) > 0:
                initial_pos_tensor = torch.tensor(initial_pos_points, dtype=torch.float32, device=DEVICE)
                torch.save(initial_pos_tensor, os.path.join(paths['before_dir'], f'{base_name}_pos.pt'))
            
            if len(initial_neg_points) > 0:
                initial_neg_tensor = torch.tensor(initial_neg_points, dtype=torch.float32, device=DEVICE)
                torch.save(initial_neg_tensor, os.path.join(paths['before_dir'], f'{base_name}_neg.pt'))
            
        except Exception as e:
            print(f"One-shot processing error: {e}")
            import traceback
            traceback.print_exc()
            return

        shared_env = create_graph_environment(features, all_pos_indices, all_neg_indices, args.image_size, DEVICE, max_steps=100, patch_size=args.patch_size, pos_weights=pos_weights, neg_weights=neg_weights)
        
        feature_agent.env = shared_env
        physical_agent.env = shared_env

        state = shared_env.reset()
        agents = {'feature': feature_agent, 'physical': physical_agent}
        max_steps = 100
        step = 0
        action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        
        feat_candidate = feature_agent.get_candidate(state)
        phys_candidate = physical_agent.get_candidate(state)
        
        while step < max_steps and not shared_env.is_done():
            step += 1
            
            manager_state = manager_agent.get_state(shared_env, feat_candidate, phys_candidate)
            manager_action = manager_agent.get_action(manager_state)
            
            action_counts[manager_action] += 1
            
            if manager_action == ManagerAgent.FEATURE_ONLY:
                agents_to_execute = ['feature']
            elif manager_action == ManagerAgent.PHYSICAL_ONLY:
                agents_to_execute = ['physical']
            elif manager_action == ManagerAgent.SKIP:
                agents_to_execute = []
            else:  # BOTH
                agents_to_execute = ['feature', 'physical']
            
            for i, exec_type in enumerate(agents_to_execute):
                # In BOTH mode, the second agent recomputes its candidate based on the updated state
                if i > 0:
                    fresh_candidate = agents[exec_type].get_candidate(state)
                    if fresh_candidate[0] is None:
                        continue
                    best_action = fresh_candidate[0]
                else:
                    best_action = feat_candidate[0] if exec_type == 'feature' else phys_candidate[0]
                
                if best_action is None:
                    continue
                
                shared_env.agent_type = exec_type
                shared_env.current_agent = agents[exec_type]
                
                next_state, _, done = shared_env.step(best_action)
                state = next_state
                
                if done:
                    break
            
            shared_env.steps += 1
            
            feat_candidate = feature_agent.get_candidate(state)
            phys_candidate = physical_agent.get_candidate(state)
        
        current_pos_indices = []
        current_neg_indices = []
        final_state = state
        
        for node in final_state.nodes.keys():
            if final_state.nodes[node]['category'] == 'pos':
                current_pos_indices.append(node)
            else:
                current_neg_indices.append(node)

        pos_points = calculate_center_points(current_pos_indices, args.image_size, args.patch_size)
        neg_points = calculate_center_points(current_neg_indices, args.image_size, args.patch_size)

        base_name = os.path.splitext(image_name)[0]
        if len(pos_points) > 0:
            pos_points_tensor = torch.tensor(pos_points, dtype=torch.float32, device=DEVICE)
            torch.save(pos_points_tensor, os.path.join(paths['after_dir'], f'{base_name}_pos.pt'))
        
        if len(neg_points) > 0:
            neg_points_tensor = torch.tensor(neg_points, dtype=torch.float32, device=DEVICE)
            torch.save(neg_points_tensor, os.path.join(paths['after_dir'], f'{base_name}_neg.pt'))

        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        
        if len(pos_points) > 0:
            pos_points = np.array(pos_points)
            plt.scatter(pos_points[:, 0], pos_points[:, 1], c='#40e0d0', s=100, label='Positive', alpha=1)
        
        if len(neg_points) > 0:
            neg_points = np.array(neg_points)
            plt.scatter(neg_points[:, 0], neg_points[:, 1], c='#ffc0cb', s=100, label='Negative', alpha=1)
        plt.legend()
        plt.axis('off')
        plt.savefig(os.path.join(paths['final_prompts_dir'], image_name.replace('.jpg', '_final.jpg')), 
                   bbox_inches='tight', pad_inches=0)
        plt.close()

        if len(pos_points) > 0:
            mask = seg_main(image, pos_points, neg_points, DEVICE, model_seg)
            mask = refine_mask(mask, threshold=0.5)
            mask_img = Image.fromarray(mask)
            mask_img.save(os.path.join(paths['point_masks_dir'], image_name.replace('.jpg', '.png')))
            print(f"Saved mask for {image_name} with {len(pos_points)} positive and {len(neg_points)} negative points")
        else:
            print(f"Skipping {image_name}: No positive points found after optimization")
            
    except Exception as e:
        print(f"Error processing {image_name}: {e}")
        import traceback
        traceback.print_exc()

def process_category(dataset, category, feature_agent, physical_agent, manager_agent, model_dino, model_seg, args):
    """
    Process a given category of a given dataset.
    """
    print(f"\n{'='*50}")
    print(f"Processing category: {category} in dataset: {dataset}")
    print(f"{'='*50}")
    
    paths = get_category_paths(args.data, args.output, dataset, category)
    
    if not os.path.exists(paths['reference_image_dir']):
        print(f"Error: Reference image directory not found: {paths['reference_image_dir']}")
        return
    
    if not os.path.exists(paths['image_dir']):
        print(f"Error: Target image directory not found: {paths['image_dir']}")
        return
    
    print("Finding reference images and masks...")
    reference_images = sorted(os.listdir(paths['reference_image_dir']))
    if not reference_images:
        print(f"No reference images found in {paths['reference_image_dir']}")
        return

    img_list = sorted(os.listdir(paths['image_dir']))
    print(f"Found {len(img_list)} target images to process")

    for img_name in tqdm(img_list, desc=f"Processing {category} images", ascii=True):
        print(f"\nProcessing target image: {img_name}")
        
        reference_mask_pairs = []
        for ref_image in reference_images:
            mask_name = os.path.splitext(ref_image)[0]
            mask_path = None
            
            for ext in ['.png', '.jpg']:
                potential_mask_path = os.path.join(paths['mask_dir'], mask_name + ext)
                if os.path.exists(potential_mask_path):
                    mask_path = potential_mask_path
                    break
            
            if mask_path is not None:
                reference_mask_pairs.append((
                    os.path.join(paths['reference_image_dir'], ref_image),
                    mask_path
                ))
        
        if not reference_mask_pairs:
            print(f"Warning: No reference-mask pairs found for {img_name}, skipping...")
            continue
            
        print(f"Found {len(reference_mask_pairs)} reference-mask pairs for {img_name}")
        
        process_single_image(
            feature_agent, physical_agent, manager_agent, model_dino, model_seg,
            img_name, reference_mask_pairs, paths, args
        )

    print(f"\nCategory {category} processed successfully!")

def main():
    global args
    args = get_args()
    
    args.use_bidirectional = args.use_bidirectional.lower() == 'true'
    args.use_scheduler = args.use_scheduler.lower() == 'true'
    
    if args.dino_model_type == 'dinov3':
        args.patch_size = 16
    else:  # dinov2
        args.patch_size = 14
    
    print(f"Arguments:")
    print(f"Dataset: {args.dataset}")
    print(f"Data path: {args.data}")
    print(f"Output path: {args.output}")
    print(f"SAM checkpoint: {args.ckpt}")
    print(f"Image size: {args.image_size}")
    print(f"DINO model type: {args.dino_model_type}")
    print(f"Patch size: {args.patch_size}")
    print(f"Use bidirectional matching: {args.use_bidirectional}")
    print(f"Reference indices: {args.ref_idx}")
    print(f"Model type: {args.model_type}")
    print(f"Use scheduler: {args.use_scheduler}")
    
    print("Loading models...")
    model_seg, model_dino = load_models(DEVICE, args.ckpt, args.dino_model_type)

    print("Loading trained agents...")
    feature_agent, physical_agent, manager_agent = load_agents()
    print("Agents loaded successfully")

    dataset_path = os.path.join(args.data, args.dataset)
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset directory not found: {dataset_path}")
        sys.exit(1)
    
    categories = []
    for item in os.listdir(dataset_path):
        item_path = os.path.join(dataset_path, item)
        if os.path.isdir(item_path) and not item.startswith('.') and not item.endswith('.py'):
            categories.append(item)
    
    categories = sorted(categories)
    print(f"\nFound {len(categories)} categories in dataset {args.dataset}: {categories}")
    
    if not categories:
        print(f"No categories found in dataset {args.dataset}")
        sys.exit(1)
    
    for category in categories:
        try:
            process_category(args.dataset, category, feature_agent, physical_agent, manager_agent, model_dino, model_seg, args)
        except Exception as e:
            print(f"Error processing category {category}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\nAll categories in dataset {args.dataset} processed successfully!")

if __name__ == "__main__":
    main()
