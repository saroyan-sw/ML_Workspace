# main.py
from config import DEVICE
from train import train


if __name__ == "__main__":
    print(f"Օգտագործվող սարք: {DEVICE}")
    train()