import os
import argparse
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Support multi-threaded plotting
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from medpy.metric.binary import dc
from utils import refine_mask
from concurrent.futures import ThreadPoolExecutor

# Configuration
CONFIG = {
    'image_size': 560,
    'dataset': 'FSS',  # 'FSS' | 'ISIC' | 'Kvasir' | 'TEM'
    'result_base_path': 'FSS_each_unuse_SAM_B'  # Result path
}

# Directory setup
BASE_DIR = os.path.dirname(__file__)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_path', type=str, default=CONFIG['result_base_path'], help='Result directory name under ./results')
    parser.add_argument('--dataset', type=str, default=CONFIG['dataset'], help='Dataset name (FSS | ISIC | Kvasir | TEM)')
    parser.add_argument('--image_size', type=int, default=CONFIG['image_size'], help='Image size for evaluation')
    return parser.parse_args()

def update_config(args):
    CONFIG['result_base_path'] = args.result_path
    CONFIG['dataset'] = args.dataset
    CONFIG['image_size'] = args.image_size

def setup_directories(dataset, category):
    """Set up the directory structure for a given dataset and category."""
    # Use result_base_path from the configuration
    dirs = {
        'results': os.path.join(BASE_DIR, 'results', CONFIG['result_base_path'], dataset, category),
        'ground_truth': os.path.join(BASE_DIR, 'dataset', dataset, category, 'target_masks'),
        'output': os.path.join(BASE_DIR, 'evaluation', dataset, category, CONFIG['result_base_path'])
    }
    # Create required directories
    os.makedirs(dirs['output'], exist_ok=True)
    return dirs

def get_categories(dataset_name):
    """Get all categories of a given dataset."""
    dataset_path = os.path.join(BASE_DIR, 'dataset', dataset_name)
    if not os.path.exists(dataset_path):
        print(f"Dataset path not found: {dataset_path}")
        return []
    
    categories = []
    for iFSS in os.listdir(dataset_path):
        iFSS_path = os.path.join(dataset_path, iFSS)
        # Skip files, keep only directories
        if os.path.isdir(iFSS_path) and not iFSS.startswith('.'):
            categories.append(iFSS)
    
    return sorted(categories)

def process_image(image_path):
    """Generic function for processing a single image."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (CONFIG['image_size'], CONFIG['image_size']))
    img = (img > 127).astype(np.uint8) if np.max(img) > 1 else img
    return refine_mask(img, threshold=0.5)

def calculate_iou(y_true, y_pred):
    """Compute IoU (Intersection over Union)."""
    intersection = np.logical_and(y_true, y_pred)
    union = np.logical_or(y_true, y_pred)
    return np.sum(intersection) / (np.sum(union) + 1e-6)

def evaluate_single_method(pred_dir, ground_truth_dir):
    result_files = sorted(glob(os.path.join(pred_dir, "*.png")))
    if not result_files:
        raise FileNotFoundError(f"No mask images found in {pred_dir}")

    def evaluate_one(result_file):
        filename = os.path.basename(result_file)
        filename_without_ext = os.path.splitext(filename)[0]
        for ext in ['.jpg', '.png']:
            gt_file = os.path.join(ground_truth_dir, filename_without_ext + ext)
            if os.path.exists(gt_file):
                break
        else:
            return None
        result_img = process_image(result_file)
        gt_img = process_image(gt_file)
        if result_img is None or gt_img is None:
            return None
        return {
            'filename': filename,
            'dice': dc(gt_img, result_img),
            'iou': calculate_iou(gt_img, result_img)
        }

    with ThreadPoolExecutor() as executor:
        results = list(tqdm(executor.map(evaluate_one, result_files), total=len(result_files), desc="Processing images", ascii=True))

    return pd.DataFrame([r for r in results if r is not None])

def plot_results(point_results, category_name):
    """Plot the results figure and table for the point-prompt method."""
    fig = plt.figure(figsize=(15, 10))
    
    # Create a 4x2 grid
    gs = plt.GridSpec(2, 4, height_ratios=[1.2, 0.8])
    
    # Add the overall title
    fig.suptitle(f'Segmentation Results for Category: {category_name}', fontsize=16, fontweight='bold')
    
    # DSC box plot
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.boxplot([point_results['dice']], tick_labels=['Points'])
    ax1.set_title('DSC Distribution')
    ax1.set_ylabel('DSC Value')
    ax1.grid(True, alpha=0.3)
    
    # IOU box plot 
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.boxplot([point_results['iou']], tick_labels=['Points'])
    ax2.set_title('IOU Distribution')
    ax2.set_ylabel('IOU Value')
    ax2.grid(True, alpha=0.3)

    # DSC histogram
    ax3 = fig.add_subplot(gs[0, 2])
    counts, bins, _ = ax3.hist(point_results['dice'], 
                              bins=20, 
                              alpha=0.7,
                              density=True,  # Normalized display
                              color='skyblue',
                              edgecolor='black',
                              label='Points')
    ax3.set_title('DSC Distribution')
    ax3.set_xlabel('DSC Value')
    ax3.set_ylabel('Density')
    # Add vertical lines for mean and median
    ax3.axvline(point_results['dice'].mean(), color='red', linestyle='--', label=f'Mean: {point_results["dice"].mean():.3f}')
    ax3.axvline(point_results['dice'].median(), color='green', linestyle=':', label=f'Median: {point_results["dice"].median():.3f}')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # IOU histogram
    ax4 = fig.add_subplot(gs[0, 3])
    counts, bins, _ = ax4.hist(point_results['iou'], 
                              bins=20, 
                              alpha=0.7,
                              density=True,  # Normalized display
                              color='lightgreen',
                              edgecolor='black',
                              label='Points')
    ax4.set_title('IOU Distribution')
    ax4.set_xlabel('IOU Value')
    ax4.set_ylabel('Density')
    # Add vertical lines for mean and median
    ax4.axvline(point_results['iou'].mean(), color='red', linestyle='--', label=f'Mean: {point_results["iou"].mean():.3f}')
    ax4.axvline(point_results['iou'].median(), color='green', linestyle=':', label=f'Median: {point_results["iou"].median():.3f}')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Table
    ax_table = fig.add_subplot(gs[1, :])
    ax_table.axis('off')
    summary = pd.DataFrame([{
        'Method': 'Points',
        'Mean DSC': f"{point_results['dice'].mean():.4f} ± {point_results['dice'].std():.4f}",
        'Mean IOU': f"{point_results['iou'].mean():.4f} ± {point_results['iou'].std():.4f}",
        'Min DSC': f"{point_results['dice'].min():.4f}",
        'Max DSC': f"{point_results['dice'].max():.4f}",
        'Min IOU': f"{point_results['iou'].min():.4f}",
        'Max IOU': f"{point_results['iou'].max():.4f}",
        'Total Cases': len(point_results)
    }])
    
    table = ax_table.table(
        cellText=summary.values,
        colLabels=summary.columns,
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    
    plt.tight_layout()
    return fig, summary

def create_category_comparison_plot(combined_results, dataset, output_dir):
    """Create a cross-category comparison plot."""
    # Compute statistics grouped by category
    category_stats = combined_results.groupby('category').agg({
        'dice': ['mean', 'std', 'median'],
        'iou': ['mean', 'std', 'median']
    }).round(4)
    
    # Flatten the multi-level column index
    category_stats.columns = ['_'.join(col).strip() for col in category_stats.columns]
    category_stats = category_stats.reset_index()
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Cross-Category Comparison for Dataset: {dataset}', fontsize=16, fontweight='bold')
    
    categories = category_stats['category'].tolist()
    
    # DSC mean bar chart
    bars1 = ax1.bar(categories, category_stats['dice_mean'], 
                    yerr=category_stats['dice_std'], 
                    capsize=5, alpha=0.7, color='skyblue')
    ax1.set_title('Mean DSC by Category')
    ax1.set_ylabel('DSC Value')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    # Add value labels
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    # IOU mean bar chart
    bars2 = ax2.bar(categories, category_stats['iou_mean'], 
                    yerr=category_stats['iou_std'], 
                    capsize=5, alpha=0.7, color='lightgreen')
    ax2.set_title('Mean IOU by Category')
    ax2.set_ylabel('IOU Value')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    # Add value labels
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    # DSC box plot (all categories)
    dice_data = [combined_results[combined_results['category'] == cat]['dice'].values 
                 for cat in categories]
    ax3.boxplot(dice_data, tick_labels=categories)
    ax3.set_title('DSC Distribution by Category')
    ax3.set_ylabel('DSC Value')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # IOU box plot (all categories)
    iou_data = [combined_results[combined_results['category'] == cat]['iou'].values 
                for cat in categories]
    ax4.boxplot(iou_data, tick_labels=categories)
    ax4.set_title('IOU Distribution by Category')
    ax4.set_ylabel('IOU Value')
    ax4.tick_params(axis='x', rotation=45)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset}_category_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Category comparison plot saved to: {os.path.join(output_dir, f'{dataset}_category_comparison.png')}")

def evaluate_segmentation():
    """Evaluate segmentation results - process all categories of the given dataset."""
    dataset = CONFIG['dataset']
    categories = get_categories(dataset)
    
    if not categories:
        print(f"No categories found for dataset: {dataset}")
        return
    
    print(f"Found {len(categories)} categories in {dataset}: {categories}")
    
    # Store summary results for all categories
    all_summaries = []
    overall_results = []
    
    for category in categories:
        print(f"\n{'='*50}")
        print(f"Evaluating category: {category}")
        print(f"{'='*50}")
        
        # Set up directories for the current category
        dirs = setup_directories(dataset, category)
        
        # Check whether the results directory exists
        point_dir = os.path.join(dirs['results'], 'masks_point')
        if not os.path.exists(point_dir):
            print(f"Results directory not found: {point_dir}")
            print(f"Skipping category: {category}")
            continue
        
        try:
            # Evaluate the current category
            results = evaluate_single_method(point_dir, dirs['ground_truth'])
            
            if results.empty:
                print(f"No valid results found for category: {category}")
                continue
            
            # Generate and save visualization results
            fig, summary_df = plot_results(results, category)
            fig.savefig(os.path.join(dirs['output'], f"{category}_point_results.png"), dpi=300, bbox_inches='tight')
            plt.close(fig)  # Close the figure to free memory
            
            # Save detailed results
            results.to_csv(os.path.join(dirs['output'], f"{category}_point_results.csv"), index=False)
            summary_df.to_csv(os.path.join(dirs['output'], f"{category}_summary.csv"), index=False)
            
            # Add category information to the summary results
            summary_with_category = summary_df.copy()
            summary_with_category['Category'] = category
            all_summaries.append(summary_with_category)
            
            # Add to the overall results (used to compute overall statistics)
            results_with_category = results.copy()
            results_with_category['category'] = category
            overall_results.append(results_with_category)
            
            print(f"\nResults for {category}:")
            print(summary_df.to_string(index=False))
            
        except Exception as e:
            print(f"Error processing category {category}: {str(e)}")
            continue
    
    # Generate the overall summary report
    if all_summaries:
        generate_overall_summary(dataset, all_summaries, overall_results)
    else:
        print("No valid results found for any category.")

def generate_overall_summary(dataset, all_summaries, overall_results):
    """Generate the overall summary report for all categories."""
    print(f"\n{'='*60}")
    print(f"OVERALL SUMMARY FOR DATASET: {dataset}")
    print(f"{'='*60}")
    
    # Merge all summary results
    combined_summary = pd.concat(all_summaries, ignore_index=True)
    
    # Merge all detailed results
    combined_results = pd.concat(overall_results, ignore_index=True)
    
    # Create the overall summary directory, using result_base_path instead of a timestamp
    overall_output_dir = os.path.join(BASE_DIR, 'evaluation', dataset, 'overall_summary', CONFIG['result_base_path'])
    os.makedirs(overall_output_dir, exist_ok=True)
    
    # Save the merged results
    combined_summary.to_csv(os.path.join(overall_output_dir, "all_categories_summary.csv"), index=False)
    combined_results.to_csv(os.path.join(overall_output_dir, "all_categories_detailed_results.csv"), index=False)
    
    # Compute overall cross-category statistics
    overall_stats = pd.DataFrame([{
        'Dataset': dataset,
        'Total Categories': len(all_summaries),
        'Total Cases': len(combined_results),
        'Overall Mean DSC': f"{combined_results['dice'].mean():.4f} ± {combined_results['dice'].std():.4f}",
        'Overall Mean IOU': f"{combined_results['iou'].mean():.4f} ± {combined_results['iou'].std():.4f}",
        'Best Category (DSC)': combined_summary.loc[combined_summary['Mean DSC'].str.split(' ').str[0].astype(float).idxmax(), 'Category'],
        'Worst Category (DSC)': combined_summary.loc[combined_summary['Mean DSC'].str.split(' ').str[0].astype(float).idxmin(), 'Category'],
        'Best Category (IOU)': combined_summary.loc[combined_summary['Mean IOU'].str.split(' ').str[0].astype(float).idxmax(), 'Category'],
        'Worst Category (IOU)': combined_summary.loc[combined_summary['Mean IOU'].str.split(' ').str[0].astype(float).idxmin(), 'Category']
    }])
    
    overall_stats.to_csv(os.path.join(overall_output_dir, "dataset_overall_stats.csv"), index=False)
    
    # Display results
    print("\nPer-Category Summary:")
    print(combined_summary[['Category', 'Mean DSC', 'Mean IOU', 'Total Cases']].to_string(index=False))
    
    print(f"\nDataset Overall Statistics:")
    print(overall_stats.to_string(index=False))
    
    # Create the cross-category comparison plot
    create_category_comparison_plot(combined_results, dataset, overall_output_dir)

if __name__ == "__main__":
    args = get_args()
    update_config(args)
    
    print("Arguments:")
    print(f"Dataset: {CONFIG['dataset']}")
    print(f"Result path: {CONFIG['result_base_path']}")
    print(f"Image size: {CONFIG['image_size']}")
    
    # Run the evaluation directly, without confirmation or extra output
    categories = get_categories(CONFIG['dataset'])
    if not categories:
        print(f"No categories found for dataset: {CONFIG['dataset']}")
        print("Please check your dataset configuration.")
    else:
        evaluate_segmentation()