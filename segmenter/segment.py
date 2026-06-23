import numpy as np
import cv2
from segment_anything import sam_model_registry, SamPredictor
import matplotlib.pyplot as plt

# from .sam2.build_sam import build_sam2
# from .sam2.sam2_image_predictor import SAM2ImagePredictor

def show_mask(mask, ax=None, random_color=False):
    if ax is None:
        ax = plt.gca()
    color = np.array([50/255, 120/255, 255/255, 0.8])  # Semi-transparent blue

    # Convert to float and normalize to 0/1
    mask = np.array(mask)
    if mask.dtype != np.float32 and mask.dtype != np.float64:
        mask = mask.astype(np.float32) / 255.0

    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)

def show_points(coords, labels, ax, marker_size=350):
    """Display points on the image."""
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='blue', marker='o', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='o', s=marker_size, edgecolor='white', linewidth=1.25)

def prepare_input(ps_points, ng_points):
    """Prepare input points and labels for the model."""
    # Return None when both point sets are None
    if ps_points is None and ng_points is None:
        return None, None
        
    # Only positive points
    if ng_points is None:
        ps_points = np.array(ps_points)
        return ps_points, np.ones(ps_points.shape[0])
        
    # Only negative points
    if ps_points is None:
        ng_points = np.array(ng_points)
        return ng_points, np.zeros(ng_points.shape[0])
        
    # Both point sets exist
    ps_points = np.array(ps_points)
    ng_points = np.array(ng_points)
    input_point = np.vstack((ps_points, ng_points))
    input_label = np.concatenate((np.ones(ps_points.shape[0]), np.zeros(ng_points.shape[0])))
    return input_point, input_label

def save_max_contour_area(mask):
    """Find and save the largest contour in the mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    filled_image = np.zeros_like(mask)
    if contours:
        max_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled_image, [max_contour], -1, 255, thickness=cv2.FILLED)
    return filled_image

def refine_mask(mask):
    """Refine the mask by keeping only the largest contours."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    largest_contour = contours[0]
    min_area = 0.3 * cv2.contourArea(largest_contour)
    filtered_contours = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
    contour_mask = np.zeros_like(mask)
    cv2.drawContours(contour_mask, [largest_contour], -1, 255, -1)
    cv2.drawContours(contour_mask, filtered_contours, -1, 255, -1)
    return contour_mask

def process_image(image, ps_points, ng_points, sam, max_contour=False, input_box=None):
    """Process a single image to generate a mask."""
    image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    predictor = SamPredictor(sam)
    predictor.set_image(image)
    
    input_point, input_label = prepare_input(ps_points, ng_points)
    
    # Use box only
    if input_point is None and input_box is not None:
        masks, _, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=np.array([input_box]),
            multimask_output=False
        )
    # Use points + box, or points only
    else:
        if input_box is not None:
            masks, _, _ = predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                box=np.array([input_box]),
                multimask_output=False
            )
        else:
            masks, _, _ = predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=False
            )
    
    mask_image = (masks[0] * 255).astype(np.uint8)
    if max_contour:
        mask_image = save_max_contour_area(mask_image)
    return mask_image

def loading_seg(model_type, device):
    """Load the segmentation model."""
    if model_type.startswith('sam2'):
        print("Loading SAM2 model...")
        if model_type == 'sam2_t':
            checkpoint = "./segmenter/checkpoint/sam2.1_hiera_tiny.pt"
            model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
        elif model_type == 'sam2_s':
            checkpoint = "./segmenter/checkpoint/sam2.1_hiera_small.pt"
            model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
        elif model_type == 'sam2_l':
            checkpoint = "./segmenter/checkpoint/sam2.1_hiera_large.pt"
            model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        elif model_type == 'sam2_b+':
            checkpoint = "./segmenter/checkpoint/sam2.1_hiera_base_plus.pt"
            model_cfg = "configs/sam2.1/sam2.1_hiera_b+.yaml"
        sam = build_sam2(model_cfg, checkpoint)
        predictor = SAM2ImagePredictor(sam)

        # with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        #     predictor.set_image(<your_image>)
        #     masks, _, _ = predictor.predict(<input_prompts>)

    else:
        print("Loading SAM1 model...")
        if model_type == 'vitb':
            sam_checkpoint = "./segmenter/checkpoint/sam_vit_b_01ec64.pth"
            model_type = 'vit_b'
        elif model_type == 'vitl':
            sam_checkpoint = "./segmenter/checkpoint/sam_vit_l_0b3195.pth"
            model_type = 'vit_l'
        elif model_type == 'vith':
            sam_checkpoint = "./segmenter/checkpoint/sam_vit_h_4b8939.pth"
            model_type = 'vit_h'
        sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        sam.to(device=device)

    return sam

def seg_main(image, pos_prompt, neg_prompt, device, sam_model, max_contour=False, input_box=None):
    """Main segmentation function."""
    mask = process_image(image, pos_prompt, neg_prompt, sam_model, max_contour, input_box)
    return mask
