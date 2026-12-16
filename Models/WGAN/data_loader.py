# data_loader.py
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import BATCH_SIZE, DATA_ROOT


def get_mnist_dataloader():
    transform = transforms.Compose([
        transforms.ToTensor(),                 # [0, 1]
        transforms.Normalize((0.5,), (0.5,))   # -> [-1, 1]
    ])

    dataset = datasets.MNIST(
        root=DATA_ROOT,
        train=True,
        transform=transform,
        download=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,   # Windows-ի համար ապահով տարբերակ
        pin_memory=True
    )

    return dataloader