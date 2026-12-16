import cv2
import numpy as np
import matplotlib.pyplot as plt

def apply_self_fuse_filters(image_path):
    # 1. Load the image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print("Error: Could not find image. Please check the path.")
        return

    # --- FILTER 1: Low-Frequency (Smoothness) via Bilateral Filter ---
    bilateral = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

    # --- FILTER 2: Mid-Frequency (Texture) via Gabor Filter ---
    ksize = 21  
    sigma = 3.0
    theta = 0 
    lambd = 10.0
    gamma = 0.5
    psi = 0 

    kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi, ktype=cv2.CV_32F)
    filtered_raw = cv2.filter2D(img, cv2.CV_32F, kernel)

    normalized_img = np.zeros_like(filtered_raw)
    cv2.normalize(filtered_raw, normalized_img, 0, 255, cv2.NORM_MINMAX)
    gabor_img = normalized_img.astype(np.uint8)

    # --- FILTER 3: High-Frequency (Edges) via Gradient Enhancement ---
    scale = 1
    delta = 0
    ddepth = cv2.CV_16S

    grad_x = cv2.Sobel(img, ddepth, 1, 0, ksize=3, scale=scale, delta=delta, borderType=cv2.BORDER_DEFAULT)
    grad_y = cv2.Sobel(img, ddepth, 0, 1, ksize=3, scale=scale, delta=delta, borderType=cv2.BORDER_DEFAULT)
    
    abs_grad_x = cv2.convertScaleAbs(grad_x)
    abs_grad_y = cv2.convertScaleAbs(grad_y)
    gradient_img = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)

    # --- Display Results ---
    titles = ['Original Image', '1. Low Freq (Bilateral)\n(Smoothness)', 
              '2. Mid Freq (Gabor)\n(Texture)', '3. High Freq (Gradient)\n(Edges)']
    images = (img, bilateral, gabor_img, gradient_img)

    plt.figure(figsize=(12, 8))
    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    return images

def normalize_to_255(img):
    norm = np.zeros_like(img)
    cv2.normalize(img, norm, 0, 255, cv2.NORM_MINMAX)
    return norm

def apply_gabor_filter(img, ksize, sigma, theta, lambd, gamma):
    """Apply Gabor filter with given parameters and return normalized result"""
    kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, 0, ktype=cv2.CV_32F)
    filtered = cv2.filter2D(img, cv2.CV_32F, kernel)
    return normalize_to_255(filtered)

def visualize_gabor_sigma_variations(image_path):
    """Visualize Gabor filter with different sigma values"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Image not found.")
        return
    
    sigmas = [1, 3, 5, 7, 9]
    theta = 0
    lambd = 10.0
    gamma = 0.5
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    # Show original
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Show different sigmas
    for i, sigma in enumerate(sigmas, 1):
        ksize = max(21, int(6 * sigma) | 1)  # Ensure odd number
        gabor = apply_gabor_filter(img, ksize, sigma, theta, lambd, gamma)
        axes[i].imshow(gabor, cmap='gray')
        axes[i].set_title(f'Sigma = {sigma}\n(ksize={ksize})')
        axes[i].axis('off')
    
    plt.suptitle('Gabor Filter: Sigma Variations\n(θ=0°, λ=10, γ=0.5)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def visualize_gabor_theta_variations(image_path):
    """Visualize Gabor filter with different theta (orientation) values"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Image not found.")
        return
    
    # 8 orientations: 0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°
    thetas = [i * np.pi / 4 for i in range(8)]
    theta_degrees = [i * 45 for i in range(8)]
    
    ksize = 21
    sigma = 3.0
    lambd = 10.0
    gamma = 0.5
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()
    
    # Show original
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Show different thetas
    for i, (theta, deg) in enumerate(zip(thetas, theta_degrees), 1):
        gabor = apply_gabor_filter(img, ksize, sigma, theta, lambd, gamma)
        axes[i].imshow(gabor, cmap='gray')
        axes[i].set_title(f'Theta = {deg}°')
        axes[i].axis('off')
    
    plt.suptitle('Gabor Filter: Theta (Orientation) Variations\n(σ=3, λ=10, γ=0.5)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def visualize_gabor_lambda_variations(image_path):
    """Visualize Gabor filter with different lambda (wavelength) values"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Image not found.")
        return
    
    lambdas = [3, 5, 8, 10, 15, 20]
    ksize = 21
    sigma = 3.0
    theta = 0
    gamma = 0.5
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    # Show original
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Show different lambdas
    for i, lambd in enumerate(lambdas, 1):
        gabor = apply_gabor_filter(img, ksize, sigma, theta, lambd, gamma)
        axes[i].imshow(gabor, cmap='gray')
        axes[i].set_title(f'Lambda = {lambd}\n(wavelength)')
        axes[i].axis('off')
    
    # Hide last subplot
    axes[7].axis('off')
    
    plt.suptitle('Gabor Filter: Lambda (Wavelength) Variations\n(σ=3, θ=0°, γ=0.5)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def visualize_gabor_gamma_variations(image_path):
    """Visualize Gabor filter with different gamma (aspect ratio) values"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Image not found.")
        return
    
    gammas = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5]
    ksize = 21
    sigma = 3.0
    theta = 0
    lambd = 10.0
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    # Show original
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Show different gammas
    for i, gamma in enumerate(gammas, 1):
        gabor = apply_gabor_filter(img, ksize, sigma, theta, lambd, gamma)
        axes[i].imshow(gabor, cmap='gray')
        axes[i].set_title(f'Gamma = {gamma}\n(aspect ratio)')
        axes[i].axis('off')
    
    # Hide last subplot
    axes[7].axis('off')
    
    plt.suptitle('Gabor Filter: Gamma (Aspect Ratio) Variations\n(σ=3, θ=0°, λ=10)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def visualize_gabor_parameter_grid(image_path):
    """Comprehensive visualization showing sigma and theta combinations"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Image not found.")
        return
    
    sigmas = [1, 3, 5, 7]
    thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    theta_labels = ['0°', '45°', '90°', '135°']
    
    lambd = 10.0
    gamma = 0.5
    
    fig, axes = plt.subplots(len(sigmas), len(thetas), figsize=(16, 16))
    
    for i, sigma in enumerate(sigmas):
        for j, (theta, theta_label) in enumerate(zip(thetas, theta_labels)):
            ksize = max(21, int(6 * sigma) | 1)
            gabor = apply_gabor_filter(img, ksize, sigma, theta, lambd, gamma)
            axes[i, j].imshow(gabor, cmap='gray')
            
            if i == 0:
                axes[i, j].set_title(f'θ = {theta_label}', fontweight='bold')
            if j == 0:
                axes[i, j].set_ylabel(f'σ = {sigma}', fontweight='bold', fontsize=12)
            
            axes[i, j].axis('off')
    
    plt.suptitle('Gabor Filter: Sigma × Theta Grid\n(λ=10, γ=0.5)', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

def fuse_representations(low_freq, mid_freq, high_freq, alpha, beta, gamma):
    """Fuses the three layers"""
    L = low_freq.astype(np.float32)
    M = mid_freq.astype(np.float32)
    H = high_freq.astype(np.float32)
    
    fused = (alpha * L) + (beta * M) + (gamma * H)
    fused_clipped = np.clip(fused, 0, 255).astype(np.uint8)
    return fused_clipped

def show_mixed_versions_subplot(image_path):
    # --- 1. PREPARE THE LAYERS ---
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Image not found.")
        return

    # A. Low Freq (Bilateral)
    bilateral = cv2.bilateralFilter(img, 9, 75, 75)
    
    # B. Mid Freq (Gabor)
    ksize, sigma, theta, lambd, gamma_val = 21, 3.0, np.pi/4, 10.0, 0.5
    kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma_val, 0, ktype=cv2.CV_32F)
    gabor_raw = cv2.filter2D(img, cv2.CV_32F, kernel)
    gabor_norm = normalize_to_255(gabor_raw)

    # C. High Freq (Sobel Gradient)
    grad_x = cv2.Sobel(img, cv2.CV_16S, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_16S, 0, 1, ksize=3)
    abs_grad_x = cv2.convertScaleAbs(grad_x)
    abs_grad_y = cv2.convertScaleAbs(grad_y)
    grad_combined = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
    grad_norm = normalize_to_255(grad_combined)

    # --- 2. DEFINE SCENARIOS ---
    scenarios = [
        ("1. Pure Smoothing\n(Base Only)", 1.0, 0.0, 0.0),
        ("2. Texture Boost\n(Vegetation/Roughness)", 1.0, 0.5, 0.0),
        ("3. Edge Boost\n(Sharp Boundaries)", 1.0, 0.0, 0.5),
        ("4. Balanced Fusion\n(Paper-like Ideal)", 1.0, 0.2, 0.2),
        ("5. Aggressive Detail\n(High Texture & Edge)", 1.0, 0.6, 0.6),
        ("6. Over-Processed\n(Too much noise)", 0.8, 1.2, 1.2) 
    ]

    # --- 3. PREPARE PLOT DATA ---
    images_to_plot = []
    
    images_to_plot.append({
        "image": img,
        "title": "ORIGINAL IMAGE\n(Input)",
        "params": ""
    })

    for title, a, b, g in scenarios:
        mixed = fuse_representations(bilateral, gabor_norm, grad_norm, a, b, g)
        images_to_plot.append({
            "image": mixed,
            "title": title,
            "params": f"α={a}, β={b}, γ={g}"
        })

    # --- 4. GENERATE SUBPLOTS ---
    rows, cols = 2, 4 
    fig, axes = plt.subplots(rows, cols, figsize=(20, 10))
    axes_flat = axes.flatten()

    for i in range(len(axes_flat)):
        ax = axes_flat[i]
        
        if i < len(images_to_plot):
            data = images_to_plot[i]
            ax.imshow(data["image"], cmap='gray')
            
            if data["params"]:
                full_title = f"{data['title']}\n{data['params']}"
            else:
                full_title = data['title']
                
            ax.set_title(full_title)
        
        ax.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    image_path = r'images\19_n838_m312.bmp'
    
    print("Running original filter demonstration...")
    img, bilateral, gabor_img, gradient_img = apply_self_fuse_filters(image_path)
    
    print("\nVisualizing Gabor parameter variations...")
    print("1. Sigma variations (controls filter size/bandwidth)")
    visualize_gabor_sigma_variations(image_path)
    
    print("2. Theta variations (controls orientation sensitivity)")
    visualize_gabor_theta_variations(image_path)
    
    print("3. Lambda variations (controls wavelength/frequency)")
    visualize_gabor_lambda_variations(image_path)
    
    print("4. Gamma variations (controls aspect ratio/ellipticity)")
    visualize_gabor_gamma_variations(image_path)
    
    print("5. Comprehensive sigma × theta grid")
    visualize_gabor_parameter_grid(image_path)
    
    print("\nShowing fusion variations...")
    show_mixed_versions_subplot(image_path)