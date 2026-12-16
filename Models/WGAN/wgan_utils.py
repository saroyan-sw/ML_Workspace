# wgan_utils.py
import os
import torch
from torchvision import utils as vutils

from config import DEVICE, Z_DIM, SAVE_DIR


def gradient_penalty(critic, real, fake, device):
    """
    WGAN-GP Gradient Penalty:
    GP = E[(||∇_x_hat D(x_hat)||_2 - 1)^2],
    որտեղ x_hat-ը ինտերպոլյացիա է real և fake-ի միջև։
    """
    batch_size, C, H, W = real.shape
    epsilon = torch.rand(batch_size, 1, 1, 1, device=device, requires_grad=True)

    interpolated = epsilon * real + (1 - epsilon) * fake
    interpolated.requires_grad_(True)

    mixed_scores = critic(interpolated)
    grad_outputs = torch.ones_like(mixed_scores)

    gradients = torch.autograd.grad(
        outputs=mixed_scores,
        inputs=interpolated,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)

    gp = ((gradient_norm - 1) ** 2).mean()
    return gp


def save_samples(generator, epoch, fixed_noise, nrow=8):
    """
    Պահպանում է գեներացված նմուշները PNG ֆայլի մեջ։
    """
    generator.eval()
    with torch.no_grad():
        fake = generator(fixed_noise).detach().cpu()
    filepath = os.path.join(SAVE_DIR, f"fake_epoch_{epoch:03d}.png")
    vutils.save_image(
        fake,
        filepath,
        nrow=nrow,
        normalize=True,
        value_range=(-1, 1),
    )
    generator.train()
    print(f"[INFO] Պահպանվեց նմուշ՝ {filepath}")


def get_fixed_noise(num_samples=64):
    """
    Ֆիքսված noise վեկտոր, որ ամեն epoch նույն sample-ները գեներացնես։
    """
    return torch.randn(num_samples, Z_DIM, 1, 1, device=DEVICE)