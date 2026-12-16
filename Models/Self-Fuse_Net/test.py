import torch
import pyiqa
from PIL import Image
import torchvision.transforms as transforms

# 1. Load the Image
# Deep learning metrics require images to be PyTorch Tensors (C, H, W format)
image_path = r"C:\Users\Erik\Downloads\1000_F_549297047_fxiIUIxD1AM6Iaw3GjQQ9ZBRrHJQm21q.jpg"
img_pil = Image.open(image_path).convert('RGB')

# Convert the image to a PyTorch tensor and add a batch dimension (B, C, H, W)
transform = transforms.ToTensor()
img_tensor = transform(img_pil).unsqueeze(0) 

# Move to GPU if you are running heavy Super-Resolution architectures
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
img_tensor = img_tensor.to(device)

# ==========================================
# 2. BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)
# Extracts the AGGD features and feeds them into the pre-trained SVM.
# Lower score = Better Quality
# ==========================================
print("Loading BRISQUE...")
brisque_metric = pyiqa.create_metric('brisque').to(device)
brisque_score = brisque_metric(img_tensor)
print(f"BRISQUE Score: {brisque_score.item():.4f}")


# ==========================================
# 3. NIQE (Natural Image Quality Evaluator)
# Extracts patches, builds the 36x36 Covariance matrix, and calculates Mahalanobis Distance.
# Lower score = Better Quality
# ==========================================
print("Loading NIQE...")
niqe_metric = pyiqa.create_metric('niqe').to(device)
niqe_score = niqe_metric(img_tensor)
print(f"NIQE Score: {niqe_score.item():.4f}")


# ==========================================
# 4. VIF (Visual Information Fidelity)
# *IMPORTANT NOTE:* VIF is a FULL-REFERENCE metric. 
# It calculates the mutual information shared between a distorted image and a perfect ground-truth.
# Higher score = Better Quality (1.0 means perfect information transfer)
# ==========================================
print("Loading VIF...")
vif_metric = pyiqa.create_metric('vif').to(device)

# Because VIF is full-reference, it physically requires a second image to compare against.
# In Self-FuseNet's Image Enhancement Module (Algorithm 1), the authors use VIF to 
# measure how much information the 'enhanced' image retained from the original 'LR' image.
original_lr_tensor = img_tensor # (In reality, load your un-enhanced LR image here)
enhanced_tensor = img_tensor    # (Load your edge-enhanced image here)

vif_score = vif_metric(enhanced_tensor, original_lr_tensor)
print(f"VIF Score: {vif_score.item()}")