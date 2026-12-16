# config.py
import os
import torch

# Սարք (CPU / GPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Հիմնական հիպերպարամետրեր
BATCH_SIZE = 64
Z_DIM = 100          # latent vector-ի չափ
IMG_CHANNELS = 1     # MNIST-ը grayscale է
IMG_SIZE = 28
LR = 1e-4
NUM_EPOCHS = 20
N_CRITIC = 3         # critic-ի update-ների քանակը մեկ generator update-ի համար
LAMBDA_GP = 15       # gradient penalty-ի կշիռը

# Պանակներ
DATA_ROOT = "./data"
SAVE_DIR = "samples_wgan_gp"

os.makedirs(SAVE_DIR, exist_ok=True)