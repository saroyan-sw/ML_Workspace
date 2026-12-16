import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from datetime import datetime
from self_fuse_net import self_fusion_block

# CONFIGURATION
INPUT_IMAGE_PATH = r"C:\Users\Erik\Downloads\Lenna_(test_image).png"
OUTPUT_BASE_DIR = r"C:\Users\Erik\Desktop\SelfFuse_Results"
CROP_SIZE = 256  # Set to None to process the full image

def add_gaussian_noise(image, mean=0, std=30):
    """Add gaussian noise to an image."""
    noise = np.random.normal(mean, std, image.shape).astype(np.float32)
    noisy_image = image.astype(np.float32) + noise
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image

def main():
    # 1. Prepare Output Directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(OUTPUT_BASE_DIR, f"noise_demo_{timestamp}")
    os.makedirs(session_dir, exist_ok=True)
    
    print(f"--- Self-Fuse Net Noise Robustness Demo ---")
    print(f"Input: {INPUT_IMAGE_PATH}")
    print(f"Outputs will be saved to: {session_dir}")
    
    if not os.path.exists(INPUT_IMAGE_PATH):
        print(f"ERROR: Input image not found at {INPUT_IMAGE_PATH}")
        return
        
    clear_img = cv2.imread(INPUT_IMAGE_PATH)
    if clear_img is None:
        print(f"ERROR: Could not decode image at {INPUT_IMAGE_PATH}")
        return

    # Safety Crop for rapid testing
    if CROP_SIZE is not None:
        h, w = clear_img.shape[:2]
        if h > CROP_SIZE or w > CROP_SIZE:
            start_y = max(0, h // 2 - CROP_SIZE // 2)
            start_x = max(0, w // 2 - CROP_SIZE // 2)
            clear_img = clear_img[start_y:start_y+CROP_SIZE, start_x:start_x+CROP_SIZE]
            print(f"Cropped image to {CROP_SIZE}x{CROP_SIZE} to save computation time.")
        
    # 2. Add Gaussian Noise
    print("Adding Gaussian noise (std=30)...")
    noisy_img = add_gaussian_noise(clear_img, mean=0, std=30)
    
    noisy_path = os.path.join(session_dir, "01_noisy_input.png")
    cv2.imwrite(noisy_path, noisy_img)
    
    # 3. Run Pipeline
    start_time = time.time()
    print("Running Self-Fusion Block on noisy image (this may take a few minutes)...")
    
    enhanced_img = self_fusion_block(noisy_img, trace_dir=session_dir)
    
    end_time = time.time()
    
    final_path = os.path.join(session_dir, "02_enhanced_output.png")
    cv2.imwrite(final_path, enhanced_img)
    
    print(f"Process Complete in {end_time - start_time:.2f} seconds.")
    
    # 4. Visualization
    print("Generating visualizations...")
    clear_rgb = cv2.cvtColor(clear_img, cv2.COLOR_BGR2RGB)
    noisy_rgb = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2RGB)
    enhanced_rgb = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB)
    
    diff = cv2.absdiff(noisy_rgb, enhanced_rgb)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 16), facecolor="#0d1117")
    fig.suptitle("Self-Fuse Net: Noise Robustness & Enhancement", fontsize=24, color="white", fontweight="bold", y=0.95)
    
    def format_ax(ax, img, title, cmap=None):
        if cmap:
            im = ax.imshow(img, cmap=cmap)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.imshow(img)
            
        ax.set_title(title, fontsize=16, color="#58a6ff", pad=12, fontweight="bold")
        
        # FIX: Hide ticks instead of turning off the entire axis to keep the spine glowing
        ax.set_xticks([])
        ax.set_yticks([])
        
        for spine in ax.spines.values():
            spine.set_edgecolor("#58a6ff")
            spine.set_linewidth(2)
            
    format_ax(axes[0, 0], clear_rgb, "1. Original (Clear) Image")
    format_ax(axes[0, 1], noisy_rgb, "2. Noisy Image (Gaussian std=30)")
    format_ax(axes[1, 0], enhanced_rgb, "3. Enhanced Image (Algorithm Output)")
    format_ax(axes[1, 1], diff_gray, "4. Absolute Difference (Noisy vs. Enhanced)", cmap="inferno")
    
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    viz_path = os.path.join(session_dir, "noise_comparison_visualization.png")
    plt.savefig(viz_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.3)
    print(f"Visualization saved to: {viz_path}")

if __name__ == "__main__":
    main()