import numpy as np
import torch
import torchvision.transforms as T
from . import hubconf

def find_foreground_patches(mask_np, size, patch_size=14):
    """
    Find the foreground and background patches in the mask.

    Parameters:
    mask_np (numpy array): The mask image.
    size (int): The size of the image.
    patch_size (int): The size of each patch (default: 14).

    Returns:
    list: Foreground patches.
    numpy array: Foreground indices.
    list: Background patches.
    numpy array: Background indices.
    """
    fore_patchs = []
    back_patchs = []
    
    # Ensure mask_np has the correct shape (H, W, 3)
    if mask_np.shape[-1] == 4:  # If in RGBA format
        mask_np = mask_np[..., :3]  # Keep only the RGB channels

    # Directly collect all foreground and background points
    for i in range(0, mask_np.shape[0] - patch_size, patch_size):
        for j in range(0, mask_np.shape[1] - patch_size, patch_size):
            if np.all(mask_np[i:i + patch_size, j:j + patch_size] != [0, 0, 0]):
                fore_patchs.append((i, j))
            if np.all(mask_np[i:i + patch_size, j:j + patch_size] == [0, 0, 0]):
                back_patchs.append((i, j))

    # Uniformly subsample the background points (if there are too many)
    if len(back_patchs) > len(fore_patchs) * 2:  # If background points are more than twice the foreground points
        num_samples = max(len(back_patchs) // 5, 5)  # Keep at least 5 negative-sample points
        np.random.shuffle(back_patchs)
        back_patchs = back_patchs[:num_samples]

    fore_index = np.empty((len(fore_patchs), 1), dtype=int)
    back_index = np.empty((len(back_patchs), 1), dtype=int)

    for i in range(len(fore_patchs)):
        row = fore_patchs[i][0] / patch_size
        col = fore_patchs[i][1] / patch_size
        fore_index[i] = row * (size / patch_size) + col

    for i in range(len(back_patchs)):
        row = back_patchs[i][0] / patch_size
        col = back_patchs[i][1] / patch_size
        back_index[i] = row * (size / patch_size) + col

    return fore_patchs, fore_index, back_patchs, back_index

def calculate_center_points(indices, size, patch_size=14):
    """
    Calculate the center points of each patch.

    Parameters:
    indices (numpy array): The indices of the patches.
    size (int): The size of the image.
    patch_size (int): The size of each patch (default: 14).

    Returns:
    list: Center points of the patches.
    """
    center_points = []
    indices = indices.cpu().numpy()

    for i in range(len(indices)):
        row_index = indices[i] // (size / patch_size)
        col_index = indices[i] % (size / patch_size)
        center_x = col_index * patch_size + patch_size // 2
        center_y = row_index * patch_size + patch_size // 2
        center_points.append([center_x, center_y])

    return center_points

def map_to_ori_size(resized_coordinates, original_size, size):
    """
    Map the coordinates back to the original image size.

    Parameters:
    resized_coordinates (list or tuple): The resized coordinates.
    original_size (tuple): The original size of the image.
    size (int): The size of the image.

    Returns:
    list or tuple: The coordinates mapped back to the original size.
    """
    original_height, original_width = original_size
    scale_height = original_height / size
    scale_width = original_width / size

    if isinstance(resized_coordinates, tuple):
        resized_x, resized_y = resized_coordinates
        original_x = resized_x * scale_width
        original_y = resized_y * scale_height
        return original_x, original_y
    elif isinstance(resized_coordinates, list):
        original_coordinates = [[round(x * scale_width), round(y * scale_height)] for x, y in resized_coordinates]
        return original_coordinates
    else:
        raise ValueError("Unsupported input format. Please provide a tuple or list of coordinates.")

def convert_to_rgb(image):
    """
    Convert an image to RGB format if it is in RGBA.

    Parameters:
    image (PIL.Image): The input image.

    Returns:
    PIL.Image: The converted image.
    """
    if image.mode == 'RGBA':
        return image.convert('RGB')
    return image

def forward_matching(images_inner, index, device, dino, size):
    """
    Forward feature matching process, used to find similar regions between images.
    Steps:
    1. Preprocess and normalize the input images
    2. Extract features using the DINO model
    3. Compute feature distances and find the best- and worst-matching regions
    
    Args:
        images_inner: list containing the reference image and the target image
        index: indices of the image patches to match
        device: compute device (CPU or GPU)
        dino: DINO model instance
        size: image size used for processing
    Returns:
        images_inner: processed list of images
        features: extracted feature maps
        min_indices: indices of the best matches
        max_indices: indices of the worst matches
    """
    # Define the image preprocessing pipeline: resize, center crop, to tensor, normalize
    transform = T.Compose([
        T.Resize(size),                # Resize the image
        T.CenterCrop(size),           # Center crop to ensure consistent image size
        T.ToTensor(),                 # Convert to tensor format [0,1]
        T.Normalize(                   # Normalize using the mean and std of the ImageNet pretrained model
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
    ])

    # Preprocess the reference and target images, then stack them
    imgs_tensor = torch.stack([transform(convert_to_rgb(img))[:3] for img in images_inner]).to(device)
    
    # Extract features using the DINO model without computing gradients
    with torch.no_grad():
        features_dict = dino.forward_features(imgs_tensor)
        features = features_dict['x_norm_patchtokens']  # Get the normalized patch token features
    
    # Convert the indices to a tensor
    fore_index = torch.tensor(index, device=device)
    fore_index = fore_index.long()
    
    # Compute the Euclidean distances between the reference image features and the target image features
    try:
        distances = torch.cdist(features[0][fore_index].squeeze(1), features[1])
    except RuntimeError:
        # If squeeze fails, try without squeezing
        distances = torch.cdist(features[0][fore_index], features[1])
    
    # Find the index of the best match (minimum distance) for each (positive/negative) point of the reference image (i.e., the corresponding point in the target image)
    min_values, min_indices = distances.min(dim=1)
    
    # Find the worst match (maximum distance) for each (positive/negative) point of the reference image (i.e., the corresponding point in the target image)
    max_values, max_indices = distances.max(dim=1)
    
    # The return values must remain compatible; the original code only returns features and min_indices
    return features, min_indices

def backward_matching(features, index, min_indices):
    """
    Backward feature matching process, used to verify the reliability of matches and find hard samples.
    Args:
        features: extracted features
        index: 1D indices of the image patches (numpy array or torch tensor)
        min_indices: minimum-distance indices obtained from forward matching
    Returns:
        ng_indices: negative-sample indices
        filtered_min_indices: filtered minimum-distance indices
        re_min_indices: minimum-distance indices from backward matching
    """
    # Handle the empty input case
    if len(min_indices) == 0:
        return torch.tensor([], dtype=torch.long, device=min_indices.device), min_indices, torch.tensor([], dtype=torch.long, device=min_indices.device)
    
    try:
        # Ensure index is a torch tensor
        if isinstance(index, np.ndarray):
            index = torch.tensor(index, device=min_indices.device)
        
        # Compute the backward matching distance (Euclidean) matrix: compare forward matches against the source features
        re_distances = torch.cdist(features[1][min_indices], features[0])
        # Get the minimum distances and their indices for backward matching
        re_min_values, re_min_indices = re_distances.min(dim=1)

        # Store the indices of unreliable matches
        ng_min_indices = []
        # Iterate over backward matching results and find points that do not match the original indices
        index_squeezed = index.squeeze(1) if index.dim() > 1 else index
        for i in range(len(re_min_indices)):
            if re_min_indices[i].item() not in index_squeezed:
                ng_min_indices.append(i)

        # If there are no unreliable matches, return the original results directly
        if len(ng_min_indices) == 0:
            return torch.tensor([], dtype=torch.long, device=min_indices.device), min_indices, re_min_indices

        # Get the feature indices corresponding to unreliable match points
        ng_indices_initial = min_indices[ng_min_indices]
        
        # Handle the dimensionality
        if ng_indices_initial.dim() > 1:
            ng_indices_initial = ng_indices_initial.squeeze(1)
        
        # Compute the distances between these unreliable points and the source features
        ng_distances = torch.cdist(features[1][ng_indices_initial], features[0])
        # Get the minimum distances and their indices
        hard_min_values, hard_min_indices = ng_distances.min(dim=1)
        
        # If there are no hard samples, use a default threshold
        if len(hard_min_values) == 0:
            ng_indices = torch.tensor([], dtype=torch.long, device=min_indices.device)
        else:
            # Compute the mean distance as the threshold
            mean_distance = torch.mean(hard_min_values)
            
            # Select samples whose distance is below the mean as hard samples
            ng_indices_final = torch.where(hard_min_values <= mean_distance)
            indices = []
            # Collect the indices of hard samples
            for i in ng_indices_final[0]:
                indices.append(ng_indices_initial[i])
            
            # Initialize the final list of negative-sample indices
            ng_indices = torch.tensor([], dtype=torch.long, device=min_indices.device)
            # If hard samples exist, convert them to a tensor
            if len(indices) != 0:
                ng_indices = torch.stack(indices)

        # Filter out unreliable match points
        filtered_min_indices = min_indices.clone()
        for idx in ng_min_indices:
            if idx < len(filtered_min_indices):
                filtered_min_indices[idx] = -1
        filtered_min_indices = filtered_min_indices[filtered_min_indices != -1]

        # Return the negative-sample indices, the filtered match indices, and the backward matching results
        return ng_indices, filtered_min_indices, re_min_indices
    
    except Exception as e:
        print(f"Warning: Backward matching failed: {e}")
        # If backward matching fails, return the original results
        return torch.tensor([], dtype=torch.long, device=min_indices.device), min_indices, torch.tensor([], dtype=torch.long, device=min_indices.device)

def loading_dino(device, model_type='dinov2'):
    """
    Load the DINO model (supports dinov2 and dinov3).

    Parameters:
    device (torch.device): The device to load the model on.
    model_type (str): The type of model to load ('dinov2' or 'dinov3'). Default is 'dinov2'.

    Returns:
    model: The DINO model.
    """
    if model_type == 'dinov3':
        print("Loading DINOv3 model...")
        dino = torch.hub.load(
            repo_or_dir='./feature_matching/dinov3',
            model="dinov3_vith16plus",
            source="local",
            pretrained=False,
            weights='./feature_matching/checkpoint/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth'
        )
        dino.eval()
        dino.to(device)
    else:  # dinov2
        print("Loading DINOv2 model...")
        dino = hubconf.dinov2_vitg14()
        dino.to(device)
    
    return dino

def distance_calculate(features, indices_pos, indices_back, size, patch_size=14):
    """
    Calculate distances between features and physical points.

    Parameters:
    features (torch.Tensor): The features.
    indices_pos (torch.Tensor): The positive indices.
    indices_back (torch.Tensor): The background indices.
    size (int): The size of the image.
    patch_size (int): The size of each patch (default: 14).

    Returns:
    tuple: Distances between features and physical points.
    """
    final_pos_points = torch.tensor(calculate_center_points(indices_pos, size, patch_size))
    final_neg_points = torch.tensor(calculate_center_points(indices_back, size, patch_size))

    feature_pos_distances = torch.cdist(features[1][indices_pos], features[1][indices_pos])
    feature_cross_distances = torch.cdist(features[1][indices_pos], features[1][indices_back])
    physical_pos_distances = torch.cdist(final_pos_points, final_pos_points)
    physical_cross_distances = torch.cdist(final_pos_points, final_neg_points)

    return feature_pos_distances, feature_cross_distances, physical_pos_distances, physical_cross_distances

def points_generate(indices_pos, indices_neg, size, images_inner, patch_size=14):
    """
    Generate points and map them back to the original size.

    Parameters:
    indices_pos (torch.Tensor): The positive indices.
    indices_neg (torch.Tensor): The negative indices.
    size (int): The size of the image.
    images_inner (list of PIL.Image): The list of images.
    patch_size (int): The size of each patch (default: 14).

    Returns:
    tuple: The mapped positive and negative points.
    """
    final_pos_points = calculate_center_points(indices_pos, size, patch_size)
    final_neg_points = calculate_center_points(indices_neg, size, patch_size)

    final_pos_points = set(tuple(point) for point in final_pos_points)
    final_neg_points = set(tuple(point) for point in final_neg_points)
    image = images_inner[1]
    final_pos_points_map = map_to_ori_size(list(final_pos_points), [image.size[1], image.size[0]], size)
    final_neg_points_map = map_to_ori_size(list(final_neg_points), [image.size[1], image.size[0]], size)

    return final_pos_points_map, final_neg_points_map

def generate(masks, image_inner, device, dino, size, use_bidirectional=False, patch_size=14):
    """
    Generate initial prompting scheme with few-shot support.

    Parameters:
    masks (PIL.Image or list[PIL.Image]): The mask image(s) for reference image(s)
    image_inner (list of PIL.Image]): The list of images (first N are reference images, last one is target)
    device (torch.device): The device to run the model on.
    dino (model): The DINO model.
    size (int): The size of the image.
    use_bidirectional (bool): Whether to use bidirectional matching (default: False)
    patch_size (int): The size of each patch (default: 14).

    Returns:
    tuple: (features, final_pos_indices, final_neg_indices, final_pos_weights, final_neg_weights, match_info)
    """
    target_pos_counts = {}  # Record how many times each target point is matched
    target_neg_counts = {}  # Record how many times each background point is matched
    saved_features = None  # Save features to return
    all_matches = []  # Store the matching results of all reference images

    # Ensure masks is a list
    if not isinstance(masks, (list, tuple)):
        masks = [masks]
    total_ref_images = len(masks)
    
    # Stage 1: collect matching results from all reference images
    for i, mask in enumerate(masks):
        mask = np.array(mask)
        mask_np = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
        fore_patchs, fore_index, back_patchs, back_index = find_foreground_patches(mask_np, size, patch_size)
        
        # Select the current reference image and the target image
        current_images = [image_inner[i], image_inner[-1]]  # Reference image and target image
        
        # Get positive-sample matches
        features, pos_indices = forward_matching(current_images, fore_index, device, dino, size)
        # Background-sample matching
        _, neg_indices = forward_matching(current_images, back_index, device, dino, size)
        if saved_features is None:  # Only save the features from the first iteration
            saved_features = features
        
        # If bidirectional matching is enabled, perform backward matching
        if use_bidirectional:
            # Backward matching for positive samples
            ng_pos_indices, filtered_pos_indices, re_pos_indices = backward_matching(features, fore_index, pos_indices)
            pos_indices = filtered_pos_indices
            
            # Backward matching for negative samples
            ng_neg_indices, filtered_neg_indices, re_neg_indices = backward_matching(features, back_index, neg_indices)
            neg_indices = filtered_neg_indices
        
        all_matches.append({
            'pos_indices': pos_indices.cpu().numpy(),
            'neg_indices': neg_indices.cpu().numpy(),
            'pos_count': len(pos_indices),
            'neg_count': len(neg_indices)
        })
    
    # Stage 2: count how many times each point is matched and compute initial weights
    for match in all_matches:
        for idx in match['pos_indices']:
            target_pos_counts[idx] = target_pos_counts.get(idx, 0) + 1
        for idx in match['neg_indices']:
            target_neg_counts[idx] = target_neg_counts.get(idx, 0) + 1
    
    # Convert to index lists
    pos_indices = torch.tensor(list(target_pos_counts.keys()), device=device)
    neg_indices = torch.tensor(list(target_neg_counts.keys()), device=device)
    
    # Compute initial weights (use the match count directly as the weight)
    initial_pos_weights = torch.tensor([target_pos_counts[idx.item()] 
                                      for idx in pos_indices], device=device)
    initial_neg_weights = torch.tensor([target_neg_counts[idx.item()] 
                                      for idx in neg_indices], device=device)
    
    # For convenient use in the agent, normalize the weights to the [0,1] range
    if len(initial_pos_weights) > 0:
        initial_pos_weights = initial_pos_weights / initial_pos_weights.max()
    if len(initial_neg_weights) > 0:
        initial_neg_weights = initial_neg_weights / initial_neg_weights.max()
    
    # No filtering; keep all points and weights
    
    # Prepare the matching info to return
    match_info = {
        'individual_matches': all_matches,
        'total_ref_images': total_ref_images,
        'final_pos_count': len(pos_indices),
        'final_neg_count': len(neg_indices)
    }
    
    return saved_features, pos_indices, neg_indices, initial_pos_weights, initial_neg_weights, match_info
