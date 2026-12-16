import os
import numpy as np
import cv2
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
import pyiqa

# =====================================================================
# NR-IQM METRICS (Using pyiqa)
# =====================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_metrics = {}

def _get_metric(name):
    if name not in _metrics:
        _metrics[name] = pyiqa.create_metric(name).to(device)
    return _metrics[name]

def _prepare_image(img):
    """Converts numpy array to normalized torch tensor."""
    if isinstance(img, torch.Tensor):
        return torch.clamp(img.to(device), 0, 1)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[2] == 1:
        img = np.concatenate([img, img, img], axis=-1)
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
    return torch.clamp(tensor, 0, 1)

def compute_brisque(img):
    """Lower is better. Returns 100.0 if image has no variance."""
    if np.std(img) < 1e-6:
        return 100.0
    metric = _get_metric('brisque')
    with torch.no_grad():
        score = metric(_prepare_image(img))
    return score.item()

def compute_niqe(img):
    """Lower is better. Returns 100.0 if image has no variance."""
    if np.std(img) < 1e-6:
        return 100.0
    metric = _get_metric('niqe')
    with torch.no_grad():
        score = metric(_prepare_image(img))
    return score.item()

def compute_vif(img_ref, img_dist):
    """Higher is better."""
    metric = _get_metric('vif')
    with torch.no_grad():
        score = metric(_prepare_image(img_dist), _prepare_image(img_ref))
    return score.item()

def _save_intermediate(img, path):
    """Helper to save intermediate images with proper normalization."""
    if img is None or path is None:
        return
    if img.dtype != np.uint8:
        if img.max() <= 1.1:
            img = (img * 255).clip(0, 255)
        img = img.astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)

# =====================================================================
# PHASE 1: NON-LEARNING PHASE (SELF-FUSION BLOCK)
# =====================================================================

def algo1_enhance_high_freq(lr_image, patch_size=64, max_attempts=5, trace_dir=None):
    """Algorithm 1: Extracts and enhances high-frequency edges."""
    h, w = lr_image.shape[:2]
    I_Enhance_full = np.zeros_like(lr_image, dtype=np.float32)
    
    kernel_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    
    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            patch = lr_image[y:y+patch_size, x:x+patch_size]
            patch_f = patch.astype(np.float32) / 255.0
            
            Ix1 = cv2.Sobel(patch_f, cv2.CV_32F, 1, 0, ksize=3)
            Iy1 = cv2.Sobel(patch_f, cv2.CV_32F, 0, 1, ksize=3)
            Gm1 = np.sqrt(Ix1**2 + Iy1**2)
            
            hist, _ = np.histogram(patch_f, bins=256)
            alpha_1 = np.min(hist) 
            
            th1 = (np.max(Gm1) - alpha_1) / (np.std(Gm1) + 1e-6)
            E1 = (Gm1 > th1).astype(np.float32)
            
            beta, gamma = 0.1, 0.1
            best_patch = patch_f
            
            for attempt in range(max_attempts):
                I_edge1 = patch_f + (beta * Gm1) + E1
                
                Ix2 = cv2.Sobel(I_edge1, cv2.CV_32F, 1, 0, ksize=3)
                Iy2 = cv2.Sobel(I_edge1, cv2.CV_32F, 0, 1, ksize=3)
                Gm2 = np.sqrt(Ix2**2 + Iy2**2)
                
                hist2, _ = np.histogram(I_edge1, bins=256)
                alpha_2 = np.min(hist2)
                
                th2 = (np.max(Gm2) - alpha_2) / (np.std(Gm2) + 1e-6)
                E2 = (Gm2 > th2).astype(np.float32)
                
                I_edge2 = patch_f + (gamma * Gm2) + E2
                
                vif_1 = compute_vif(patch_f, I_edge1)
                vif_2 = compute_vif(patch_f, I_edge2)
                
                if vif_2 > vif_1:
                    best_patch = cv2.filter2D(I_edge2, -1, kernel_sharp)
                    break 
                else:
                    beta += 0.1
                    gamma += 0.1
                    
            I_Enhance_full[y:y+patch_size, x:x+patch_size] = best_patch * 255.0
            
    enhanced_final = np.clip(I_Enhance_full, 0, 255).astype(np.uint8)
    if trace_dir:
        _save_intermediate(enhanced_final, f"{trace_dir}/algo1_high_freq.png")
        
    return enhanced_final


def algo2_extract_gabor_mid_freq(lr_image, trace_dir=None):
    """Algorithm 2: Extracts mid-frequency textural details."""
    base_brisque = compute_brisque(lr_image)
    base_niqe = compute_niqe(lr_image)
    
    accepted_features = []
    ksize = 5
    thetas = [ (t/4)*np.pi for t in range(0, 8) ]
    sigmas = [1, 3, 5, 7, 9]
    lambdas = np.arange(0, np.pi, np.pi/4) 
    gammas = np.arange(0.05, 0.5, 0.15)
    phi = 0
    
    for theta, sigma, lam, gamma in itertools.product(thetas, sigmas, lambdas, gammas):
        if lam == 0:
            continue
            
        kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lam, gamma, phi, ktype=cv2.CV_32F)
        filtered_img = cv2.filter2D(lr_image, cv2.CV_8UC3, kernel)
        
        l_brisque = compute_brisque(filtered_img)
        l_niqe = compute_niqe(filtered_img)
        
        if l_brisque < base_brisque and l_niqe < base_niqe:
            accepted_features.append(filtered_img.astype(np.float32))
            
    if len(accepted_features) == 0:
        return np.zeros_like(lr_image, dtype=np.float32)
        
    I_gabor = np.sum(accepted_features, axis=0)
    
    if trace_dir:
        # Saving a normalized version just for visualization, though the raw sum goes to algo3
        vis_gabor = cv2.normalize(I_gabor, None, 0, 255, cv2.NORM_MINMAX)
        _save_intermediate(vis_gabor.astype(np.uint8), f"{trace_dir}/algo2_gabor_result.png")
        
    return I_gabor


def algo3_fuse_features(lr_image, I_bilateral, I_enhanced, I_gabor, trace_dir=None):
    """Algorithm 3: Independent Grid search fusion utilizing NR-IQM evaluation."""
    base_brisque = compute_brisque(lr_image)
    base_niqe = compute_niqe(lr_image)
    
    I_bil = I_bilateral.astype(np.float32)
    I_enh = I_enhanced.astype(np.float32)
    I_gab = I_gabor.astype(np.float32)
    
    I_Fuse = []
    
    for alpha in np.arange(0.0, 1.1, 0.1):
        for beta in np.arange(0.0, 1.1, 0.1):
            for gamma in np.arange(0.0, 1.1, 0.1):
                
                I_candidate = (alpha * I_bil) + (beta * I_enh) + (gamma * I_gab)
                I_eval = np.clip(I_candidate, 0, 255).astype(np.uint8)
                
                # Save EVERY combination (WARNING: Generates 1,331 images)
                if trace_dir:
                    fname = f"{trace_dir}/all_combinations/cand_a{alpha:.1f}_b{beta:.1f}_g{gamma:.1f}.png"
                    _save_intermediate(I_eval, fname)
                
                l_brisque = compute_brisque(I_eval)
                l_niqe = compute_niqe(I_eval)
                
                if l_brisque < base_brisque and l_niqe < base_niqe:
                    I_Fuse.append(I_candidate)
                    if trace_dir:
                        idx = len(I_Fuse)
                        accepted_fname = f"{trace_dir}/accepted_fusions/candidate_{idx:03d}_a{alpha:.1f}_b{beta:.1f}_g{gamma:.1f}.png"
                        _save_intermediate(I_eval, accepted_fname)
            
    if len(I_Fuse) > 0:
        I_HR_summed = np.sum(I_Fuse, axis=0)
        I_HR = np.clip(I_HR_summed, 0, 255)
    else:
        I_HR = lr_image
        
    return I_HR.astype(np.uint8)


def self_fusion_block(lr_image, trace_dir=None):
    """Executes the full Phase 1 pipeline to produce the fused HR target."""
    I_bilateral = cv2.bilateralFilter(lr_image, d=15, sigmaColor=0, sigmaSpace=0)
    if trace_dir:
        _save_intermediate(I_bilateral, f"{trace_dir}/algo0_bilateral.png")
        
    I_enhanced = algo1_enhance_high_freq(lr_image, trace_dir=trace_dir)
    I_gabor = algo2_extract_gabor_mid_freq(lr_image, trace_dir=trace_dir)
    
    pseudo_hr_image = algo3_fuse_features(lr_image, I_bilateral, I_enhanced, I_gabor, trace_dir=trace_dir)
    
    if trace_dir:
        _save_intermediate(pseudo_hr_image, f"{trace_dir}/final_fused_target.png")
        
    return pseudo_hr_image