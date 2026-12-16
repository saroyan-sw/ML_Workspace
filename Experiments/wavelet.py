import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
import sys

# ==========================================
# STEP 1: Load Image
# ==========================================
def load_image(path: str) -> np.ndarray:
    """Load an image from disk and convert to grayscale float in [0, 1]."""
    img = mpimg.imread(path).astype(np.float64)

    # Handle RGBA (4-channel) images
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]

    # Convert RGB to grayscale
    if img.ndim == 3:
        img = 0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2]

    # Normalize to [0, 1] if needed (e.g. uint8 images read as 0-255)
    if img.max() > 1.0:
        img /= 255.0

    return img


# ==========================================
# STEP 2: FFT and Polar Coordinate Grid
# ==========================================
def build_frequency_grid(h: int, w: int):
    """Build polar frequency grids for an image of size (h, w)."""
    u = np.linspace(-np.pi, np.pi, w)
    v = np.linspace(-np.pi, np.pi, h)
    U, V = np.meshgrid(u, v)
    r = np.sqrt(U**2 + V**2)
    theta = np.arctan2(V, U)
    return r, theta


# ==========================================
# STEP 3: VIF-Compliant Mathematical Filters
# ==========================================
def get_radial_donut(r_grid: np.ndarray, scale: int) -> np.ndarray:
    """
    Bandpass radial filter for a given scale.
    Each scale halves the frequency interval.
    """
    high_cut = (np.pi / 2) / (2 ** (scale - 1))
    mid_cut  = (np.pi / 4) / (2 ** (scale - 1))
    low_cut  = (np.pi / 8) / (2 ** (scale - 1))

    B = np.zeros_like(r_grid)

    # Rising sin slope
    mask_inner = (r_grid >= low_cut) & (r_grid < mid_cut)
    B[mask_inner] = np.sin((np.pi / 2) * np.log2(r_grid[mask_inner] / low_cut))

    # Falling cos slope
    mask_outer = (r_grid >= mid_cut) & (r_grid <= high_cut)
    B[mask_outer] = np.cos((np.pi / 2) * np.log2(r_grid[mask_outer] / mid_cut))

    return B


def get_angular_wedge(theta_grid: np.ndarray, target_angle: float) -> np.ndarray:
    """
    Angular bandpass filter (pizza slice) for a given orientation.
    Uses cos^5 weighting — correct for 6 orientations.
    """
    angle_diff = (theta_grid - target_angle + np.pi) % (2 * np.pi) - np.pi
    A = np.zeros_like(theta_grid)

    valid = np.abs(angle_diff) <= np.pi / 2
    A[valid] = np.cos(angle_diff[valid]) ** 5

    # Mirror (symmetric in frequency domain for real-valued filters)
    angle_diff_sym = (theta_grid - (target_angle + np.pi) + np.pi) % (2 * np.pi) - np.pi
    valid_sym = np.abs(angle_diff_sym) <= np.pi / 2
    A[valid_sym] = np.cos(angle_diff_sym[valid_sym]) ** 5

    return A


# ==========================================
# STEP 4: Apply Pyramid to Image
# ==========================================
def apply_vif_pyramid(img: np.ndarray, scales=(1, 2, 3, 4),
                      angles=(0, np.pi/6, np.pi/3, np.pi/2, 2*np.pi/3, 5*np.pi/6)):
    """
    Apply the VIF steerable pyramid to an image.

    Returns a dict keyed by (scale, angle_degrees) → filtered image (same size as input).
    """
    h, w = img.shape
    r, theta = build_frequency_grid(h, w)

    fft_img = np.fft.fftshift(np.fft.fft2(img))

    subbands = {}
    for scale in scales:
        Donut = get_radial_donut(r, scale)
        for angle in angles:
            Wedge = get_angular_wedge(theta, angle)
            Filter = Donut * Wedge

            fft_filtered = fft_img * Filter
            img_filtered = np.real(np.fft.ifft2(np.fft.ifftshift(fft_filtered)))

            # Sanity check: imaginary residual should be small relative to signal
            imag_max = np.max(np.abs(np.imag(
                np.fft.ifft2(np.fft.ifftshift(fft_filtered))
            )))
            real_max = np.max(np.abs(img_filtered)) or 1.0
            if imag_max / real_max > 0.01:
                print(f"  Warning: imag/real ratio {imag_max/real_max:.2e} "
                      f"at scale={scale}, angle={np.degrees(angle):.0f}° — check filter symmetry")

            angle_deg = int(np.degrees(angle))
            subbands[(scale, angle_deg)] = img_filtered

    return subbands


# ==========================================
# STEP 5: Visualise Results
# ==========================================
def visualise(img: np.ndarray, subbands: dict, image_path: str):
    scales  = sorted(set(k[0] for k in subbands))
    angles  = sorted(set(k[1] for k in subbands))

    n_scales = len(scales)
    n_angles = len(angles)

    fig, axes = plt.subplots(n_scales + 1, n_angles + 1,
                             figsize=(3 * (n_angles + 1), 3 * (n_scales + 1)))
    fig.suptitle(f"VIF Steerable Pyramid — {Path(image_path).name}",
                 fontsize=18, weight='bold')

    # Top-left: original image
    axes[0, 0].imshow(img, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title("Original", fontsize=12)
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])

    # Hide unused top-row cells
    for j in range(1, n_angles + 1):
        angle = angles[j - 1]
        axes[0, j].axis('off')
        axes[0, j].set_title(f"{angle}°", fontsize=12)

    # Subband rows
    for i, scale in enumerate(scales):
        row = i + 1
        axes[row, 0].axis('off')
        axes[row, 0].text(0.5, 0.5, f"Scale {scale}\n({2**(scale-1)}x)",
                          ha='center', va='center', fontsize=12,
                          transform=axes[row, 0].transAxes)

        for j, angle in enumerate(angles):
            col = j + 1
            subband = subbands[(scale, angle)]

            # Normalise each subband independently for display
            vmax = np.percentile(np.abs(subband), 99) or 1.0
            axes[row, col].imshow(subband, cmap='gray', vmin=-vmax, vmax=vmax)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)

    out_path = Path(image_path).stem + "_vif_pyramid.png"
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"Saved → {out_path}")
    plt.show()

# ==========================================
# STEP 6: Visualise Histograms (The GSM Reality)
# ==========================================
def visualise_histograms(subbands: dict, image_path: str):
    scales  = sorted(set(k[0] for k in subbands))
    angles  = sorted(set(k[1] for k in subbands))

    n_scales = len(scales)
    n_angles = len(angles)

    fig, axes = plt.subplots(n_scales, n_angles, figsize=(16, 10))
    fig.suptitle(f"Subband Coefficient Histograms (Log Scale) — {Path(image_path).name}", 
                 fontsize=18, weight='bold')

    for i, scale in enumerate(scales):
        for j, angle in enumerate(angles):
            ax = axes[i, j]
            
            # Flatten the 2D image matrix into a 1D list of raw numbers
            coeffs = subbands[(scale, angle)].flatten()

            # Calculate a smart range to ignore extreme outliers that squash the plot
            vmax = np.percentile(np.abs(coeffs), 99.9)

            # Plot the histogram with 100 bins
            ax.hist(coeffs, bins=100, range=(-vmax, vmax), color='steelblue', alpha=0.8)

            # The Secret Sauce: Logarithmic Y-axis!
            # Because the spike at zero is so massive, a normal plot hides the tails.
            # Using a log scale lets us physically see the "Heavy Tails".
            ax.set_yscale('log')

            # Formatting labels
            if i == 0:
                ax.set_title(f"{angle}°", fontsize=14)
            if j == 0:
                ax.set_ylabel(f"Scale {scale}", fontsize=14)

            # Clean up the ticks to keep the grid neat
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.subplots_adjust(top=0.90)
    
    out_path = Path(image_path).stem + "_histograms.png"
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"Saved Histograms → {out_path}")
    plt.show()

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    image_path = r"C:\Users\Erik\Downloads\thanhkhuong128-beautiful-natural-image-1844362_1280.jpg"
    print(f"Loading image: {image_path}")

    img = load_image(image_path)
    print(f"Image shape: {img.shape}, dtype: {img.dtype}, "
          f"range: [{img.min():.3f}, {img.max():.3f}]")

    print("Computing VIF pyramid …")
    subbands = apply_vif_pyramid(img)

    print("Rendering visualisation …")
    visualise(img, subbands, image_path)

    print("Rendering histograms …")
    visualise_histograms(subbands, image_path)