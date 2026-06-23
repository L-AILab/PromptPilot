import torch
import numpy as np
import cv2

def calculate_center_points(indices, size, patch_size):
    """Calculate the center points based on indices for a given size.
    
    Args:
        indices: Node indices
        size: Image size
        patch_size: Patch size (required parameter)
    """
    
    center_points = []
    
    # Convert indices to numpy array depending on input type
    if hasattr(indices, 'cpu'):  # Check if indices is a torch tensor
        indices = indices.cpu().numpy()
    elif isinstance(indices, list):
        indices = np.array(indices)
    else:
        indices = np.asarray(indices)

    for index in indices:
        row = index // (size // patch_size)
        col = index % (size // patch_size)
        center_x = col * patch_size + patch_size // 2
        center_y = row * patch_size + patch_size // 2
        center_points.append([center_x, center_y])

    return center_points

def normalize_distances(distances):
    """Normalize the distances to be between 0 and 1."""
    max_distance = torch.max(distances)
    min_distance = torch.min(distances)
    normalized_distances = (distances - min_distance) / (max_distance - min_distance)
    return normalized_distances

def refine_mask(mask,threshold):

    # Find contours in the mask image
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by area in descending order
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Find the largest contour
    largest_contour = contours[0]

    # Calculate the minimum contour area that is 20% of the size of the largest contour
    min_area = threshold * cv2.contourArea(largest_contour)

    # Find contours that are at least 20% of the size of the largest contour
    filtered_contours = [contour for contour in contours if cv2.contourArea(contour) >= min_area]

    # Draw the contours on the resized mask image
    contour_mask = np.zeros_like(mask)
    cv2.drawContours(contour_mask, [largest_contour], -1, 255, -1)
    cv2.drawContours(contour_mask, filtered_contours, -1, 255, -1)

    return contour_mask

def calculate_distances(features, positive_indices, negative_indices, image_size, device, patch_size):
    """Calculate feature and physical distances.
    
    Args:
        features: Feature tensor
        positive_indices: Positive sample indices
        negative_indices: Negative sample indices
        image_size: Image size
        device: Computing device
        patch_size: Patch size (required parameter)
    """
    positive_points = torch.tensor(calculate_center_points(positive_indices, image_size, patch_size), dtype=torch.float).to(device)
    negative_points = torch.tensor(calculate_center_points(negative_indices, image_size, patch_size), dtype=torch.float).to(device)

    features = features.to(device)

    feature_positive_distances = torch.cdist(features[1][positive_indices], features[1][positive_indices])
    feature_cross_distances = torch.cdist(features[1][positive_indices], features[1][negative_indices])

    physical_positive_distances = torch.cdist(positive_points, positive_points)
    physical_negative_distances = torch.cdist(negative_points, negative_points)
    physical_cross_distances = torch.cdist(positive_points, negative_points)

    feature_positive_distances = normalize_distances(feature_positive_distances)
    feature_cross_distances = normalize_distances(feature_cross_distances)
    physical_positive_distances = normalize_distances(physical_positive_distances)
    physical_negative_distances = normalize_distances(physical_negative_distances)
    physical_cross_distances = normalize_distances(physical_cross_distances)

    return feature_positive_distances, feature_cross_distances, physical_positive_distances, physical_negative_distances, physical_cross_distances

def draw_points_on_image(image, points, color, size):
    """Draw points on the image."""
    image = np.array(image)
    for point in points:
        cv2.circle(image, (point[0], point[1]), radius=size, color=color, thickness=-1)
    return image

def convert_to_edges(start_nodes, end_nodes, weights):
    """Convert nodes to edges with weights."""
    assert weights.shape == (len(start_nodes), len(end_nodes)), "Weight matrix shape mismatch"
    start_nodes_expanded = start_nodes.unsqueeze(1).expand(-1, end_nodes.size(0))
    end_nodes_expanded = end_nodes.unsqueeze(0).expand(start_nodes.size(0), -1)
    edges_with_weights_tensor = torch.stack((start_nodes_expanded, end_nodes_expanded, weights), dim=2)
    edges_with_weights = edges_with_weights_tensor.view(-1, 3).tolist()
    return edges_with_weights

def average_edge_size(graph, weight_name):
    """Calculate the average edge size based on the specified weight."""
    edges = graph.edges(data=True)
    total_weight = sum(data[weight_name] for _, _, data in edges if weight_name in data)
    edge_count = sum(1 for _, _, data in edges if weight_name in data)
    if edge_count == 0:
        return 0
    average_weight = total_weight / edge_count
    return average_weight

def show_mask(mask,ax, random_color=False):
    color = np.array([50/255, 120/255, 255/255, 0.8])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)

def is_point_in_box(point, bbox):
    """
    Check whether a point lies inside a bounding box.

    Args:
        point (list): point coordinates in [x, y] format
        bbox (dict): bounding box with min_x, min_y, max_x, max_y

    Returns:
        bool: whether the point is inside the box
    """
    x, y = point
    return (bbox['min_x'] <= x <= bbox['max_x'] and bbox['min_y'] <= y <= bbox['max_y'])

def is_point_in_any_box(point, boxes):
    """
    Check whether a point lies inside any bounding box.

    Args:
        point (list): point coordinates in [x, y] format
        boxes (list): list of box dicts, each with min_x, min_y, max_x, max_y

    Returns:
        tuple: (bool, int) - whether inside a box and the box index
    """
    x, y = point
    for i, box in enumerate(boxes):
        if (box['min_x'] <= x <= box['max_x'] and box['min_y'] <= y <= box['max_y']):
            return True, i
    return False, -1

def get_box_node_indices(G, boxes, image_size, patch_size):
    """
    Get node indices inside and outside the bounding boxes.

    Args:
        G (networkx.Graph): graph structure
        boxes (list): list of box dicts
        image_size: Image size
        patch_size: Patch size

    Returns:
        tuple: (inside_indices, outside_indices, 
                inside_pos_indices, outside_pos_indices,
                inside_neg_indices, outside_neg_indices)
    """
    inside_indices = []
    outside_indices = []
    inside_pos_indices = []
    outside_pos_indices = []
    inside_neg_indices = []
    outside_neg_indices = []
    
    for node in G.nodes():
        # Compute the node's center point
        point = calculate_center_points([node], image_size, patch_size)[0]
        
        # Check whether the point is inside any box
        is_inside, _ = is_point_in_any_box(point, boxes)
        
        if is_inside:
            inside_indices.append(node)
            if G.nodes[node]['category'] == 'pos':
                inside_pos_indices.append(node)
            else:
                inside_neg_indices.append(node)
        else:
            outside_indices.append(node)
            if G.nodes[node]['category'] == 'pos':
                outside_pos_indices.append(node)
            else:
                outside_neg_indices.append(node)
    
    return (inside_indices, outside_indices,
            inside_pos_indices, outside_pos_indices,
            inside_neg_indices, outside_neg_indices)

def normalize_distance(distance, prev_distance):
    """Normalize the distance difference to the [-1, 1] range."""
    if prev_distance == 0:
        return 0
    normalized = (prev_distance - distance) / max(abs(prev_distance), abs(distance))
    return max(min(normalized, 1), -1)

def count_nodes_per_box(G, boxes, image_size, patch_size):
    """
    Count the number of positive and negative nodes inside each box.

    Args:
        G (networkx.Graph): graph structure
        boxes (list): list of box dicts
        image_size: Image size
        patch_size: Patch size

    Returns:
        list: per-box [positive_count, negative_count] list
    """
    box_counts = []
    
    for box in boxes:
        pos_count = 0
        neg_count = 0
        
        for node in G.nodes():
            point = calculate_center_points([node], image_size, patch_size)[0]
            if (box['min_x'] <= point[0] <= box['max_x'] and 
                box['min_y'] <= point[1] <= box['max_y']):
                if G.nodes[node]['category'] == 'pos':
                    pos_count += 1
                else:
                    neg_count += 1
                    
        box_counts.append([pos_count, neg_count])
        
    return box_counts
