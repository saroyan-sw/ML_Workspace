import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

class ImageBrightnessAnalyzer:
    def __init__(self, root_directory):
        self.root_dir = Path(root_directory)
        self.image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}
        self.results = []
        self.all_brightnesses = []
        
    def find_all_images(self):
        """Recursively find all images in directory and subdirectories"""
        image_files = []
        print(f"Scanning directory: {self.root_dir}")
        
        for ext in self.image_extensions:
            image_files.extend(self.root_dir.rglob(f"*{ext}"))
            image_files.extend(self.root_dir.rglob(f"*{ext.upper()}"))
        
        print(f"Found {len(image_files)} images")
        return image_files
    
    def calculate_brightness(self, image_path):
        """Calculate brightness distribution for a single image"""
        try:
            img = Image.open(image_path).convert('RGB')
            img_array = np.array(img)
            
            # Calculate luminance using standard formula
            # Y = 0.299R + 0.587G + 0.114B
            r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
            # brightness = 0.299 * r + 0.587 * g + 0.114 * b
            brightness = (r + g + b) / 3
            
            # Flatten to 1D array
            brightness_flat = brightness.flatten()
            
            return brightness_flat
        except Exception as e:
            print(f"\nError processing {image_path.name}: {e}")
            return None
    
    def analyze_images(self):
        """Analyze all images in the directory"""
        image_files = self.find_all_images()
        
        if not image_files:
            print("No images found!")
            return
        
        print("\nAnalyzing images...")
        for img_path in tqdm(image_files, desc="Processing images"):
            brightness = self.calculate_brightness(img_path)
            if brightness is not None:
                self.results.append({
                    'path': img_path,
                    'brightness': brightness,
                    'mean': np.mean(brightness),
                    'std': np.std(brightness),
                    'median': np.median(brightness)
                })
                self.all_brightnesses.extend(brightness.tolist())
        
        print(f"\nSuccessfully analyzed {len(self.results)} images")
    
    def gaussian(self, x, mean, std):
        """Calculate Gaussian distribution"""
        return (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)
    
    def plot_individual_distributions(self, num_samples=5):
        """Plot distribution for sample images"""
        print("\nGenerating individual image plots...")
        
        num_to_plot = min(num_samples, len(self.results))
        fig, axes = plt.subplots(num_to_plot, 1, figsize=(12, 4 * num_to_plot))
        
        if num_to_plot == 1:
            axes = [axes]
        
        for idx, ax in enumerate(tqdm(axes, desc="Creating plots")):
            result = self.results[idx]
            brightness = result['brightness']
            mean = result['mean']
            std = result['std']
            
            # Create histogram
            counts, bins, _ = ax.hist(brightness, bins=256, range=(0, 255), 
                                     density=True, alpha=0.7, color='steelblue',
                                     label='Actual Distribution')
            
            # Overlay Gaussian curve
            x = np.linspace(0, 255, 1000)
            gaussian_curve = self.gaussian(x, mean, std)
            ax.plot(x, gaussian_curve, 'r-', linewidth=2, label='Gaussian Curve')
            
            ax.set_xlabel('Brightness Value')
            ax.set_ylabel('Density')
            ax.set_title(f'{result["path"].name}\nMean: {mean:.2f}, Std Dev: {std:.2f}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('individual_distributions.png', dpi=300, bbox_inches='tight')
        print("Saved: individual_distributions.png")
        plt.show()
    
    def plot_aggregate_distribution(self):
        """Plot combined distribution of all images"""
        if not self.all_brightnesses:
            print("No data to plot!")
            return
        
        print("\nGenerating aggregate distribution plot...")
        
        all_bright = np.array(self.all_brightnesses)
        mean = np.mean(all_bright)
        std = np.std(all_bright)
        median = np.median(all_bright)
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create histogram
        counts, bins, _ = ax.hist(all_bright, bins=256, range=(0, 255),
                                 density=True, alpha=0.7, color='steelblue',
                                 label='Actual Distribution')
        
        # Overlay Gaussian curve
        x = np.linspace(0, 255, 1000)
        gaussian_curve = self.gaussian(x, mean, std)
        ax.plot(x, gaussian_curve, 'r-', linewidth=3, label='Gaussian Curve')
        
        ax.set_xlabel('Brightness Value', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'Aggregate Brightness Distribution ({len(self.results)} images)\n' + 
                    f'Mean: {mean:.2f}, Std Dev: {std:.2f}, Median: {median:.2f}',
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('aggregate_distribution.png', dpi=300, bbox_inches='tight')
        print("Saved: aggregate_distribution.png")
        plt.show()
    
    def print_statistics(self):
        """Print summary statistics"""
        if not self.results:
            return
        
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)
        
        means = [r['mean'] for r in self.results]
        stds = [r['std'] for r in self.results]
        
        print(f"\nTotal images analyzed: {len(self.results)}")
        print(f"Total pixels analyzed: {len(self.all_brightnesses):,}")
        
        print(f"\nPer-image statistics:")
        print(f"  Average mean brightness: {np.mean(means):.2f} ± {np.std(means):.2f}")
        print(f"  Average std deviation: {np.mean(stds):.2f} ± {np.std(stds):.2f}")
        
        all_bright = np.array(self.all_brightnesses)
        print(f"\nAggregate statistics (all pixels):")
        print(f"  Mean: {np.mean(all_bright):.2f}")
        print(f"  Std Dev: {np.std(all_bright):.2f}")
        print(f"  Median: {np.median(all_bright):.2f}")
        print(f"  Min: {np.min(all_bright):.2f}")
        print(f"  Max: {np.max(all_bright):.2f}")
        
        print("\n" + "="*60)
    
    def save_results_to_csv(self, filename='brightness_analysis.csv'):
        """Save results to CSV file"""
        import csv
        
        print(f"\nSaving results to {filename}...")
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Image Path', 'Mean', 'Std Dev', 'Median'])
            
            for result in self.results:
                writer.writerow([
                    str(result['path']),
                    f"{result['mean']:.2f}",
                    f"{result['std']:.2f}",
                    f"{result['median']:.2f}"
                ])
        
        print(f"Results saved to {filename}")


def main(directory):
    # Example usage
    print("Image Brightness Distribution Analyzer")
    print("="*60)
    
    # Create analyzer
    analyzer = ImageBrightnessAnalyzer(directory)
    
    # Analyze images
    analyzer.analyze_images()
    
    if not analyzer.results:
        print("No images were successfully analyzed!")
        return
    
    # Print statistics
    analyzer.print_statistics()
    
    # Save to CSV
    analyzer.save_results_to_csv()
    
    # Plot aggregate distribution
    analyzer.plot_aggregate_distribution()
    
    # Ask if user wants individual plots
    show_individual = input("\nDo you want to see individual image distributions? (y/n): ").strip().lower()
    if show_individual == 'y':
        num_samples = input("How many samples to plot? (default 5): ").strip()
        num_samples = int(num_samples) if num_samples.isdigit() else 5
        analyzer.plot_individual_distributions(num_samples)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    directory = r"D:\All Datasets\#Filtered Data  No Folders\#Filtered Data with Noice  No Folders\Noise"
    main(directory)