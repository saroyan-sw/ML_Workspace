import os
import cv2
import time
from datetime import datetime
from self_fuse_net import self_fusion_block

# CONFIGURATION
INPUT_IMAGE_PATH = r"C:\Users\Erik\Desktop\satelite_sample.png"
OUTPUT_BASE_DIR = r"C:\Users\Erik\Desktop\SelfFuse_Results"

def main():
    # 1. Prepare Output Directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(OUTPUT_BASE_DIR, f"session_{timestamp}")
    os.makedirs(session_dir, exist_ok=True)
    
    print(f"--- Self-Fuse Net Demonstration ---")
    print(f"Input: {INPUT_IMAGE_PATH}")
    print(f"Outputs will be saved to: {session_dir}")
    
    # 2. Check Input
    if not os.path.exists(INPUT_IMAGE_PATH):
        print(f"ERROR: Input image not found at {INPUT_IMAGE_PATH}")
        return
        
    img = cv2.imread(INPUT_IMAGE_PATH)
    if img is None:
        print(f"ERROR: Could not decode image at {INPUT_IMAGE_PATH}")
        return
        
    print(f"Loaded image of shape {img.shape}")
    
    # 3. Run Pipeline
    start_time = time.time()
    print("Running Self-Fusion Block (this may take a few minutes)...")
    
    # Calling the main block with trace_dir enabled
    result = self_fusion_block(img, trace_dir=session_dir)
    
    end_time = time.time()
    
    # 4. Final Output
    final_path = os.path.join(session_dir, "step5_final_display_result.png")
    cv2.imwrite(final_path, result)
    
    print("-" * 40)
    print(f"Process Complete in {end_time - start_time:.2f} seconds.")
    print(f"Final Enhanced Image saved to: {final_path}")
    print(f"All intermediate iterations saved in the session directory.")

if __name__ == "__main__":
    main()
