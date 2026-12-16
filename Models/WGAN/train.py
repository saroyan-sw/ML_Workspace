import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import (
    DEVICE,
    Z_DIM,
    IMG_CHANNELS,
    LR,
    NUM_EPOCHS,
    N_CRITIC,
    LAMBDA_GP,
)
from models import Generator, Critic
from data_loader import get_mnist_dataloader
from wgan_utils import gradient_penalty, save_samples, get_fixed_noise


def train():
    dataloader = get_mnist_dataloader()

    gen = Generator(z_dim=Z_DIM, img_channels=IMG_CHANNELS).to(DEVICE)
    critic = Critic(img_channels=IMG_CHANNELS).to(DEVICE)

    # WGAN-GP-ում հաճախ օգտագործվում է betas=(0.0, 0.9)
    opt_gen = optim.Adam(gen.parameters(), lr=LR, betas=(0.0, 0.9))
    opt_critic = optim.Adam(critic.parameters(), lr=LR, betas=(0.0, 0.9))

    # LR schedulers (ReduceLROnPlateau)՝ ըստ epoch-ի միջին loss-ի
    scheduler_gen = ReduceLROnPlateau(
        opt_gen,
        mode="min",
        factor=0.2,     # նոր_lr = հին_lr * 0.5
        patience=2,     # 3 epoch առանց բարելավման → նվազեցնենք
        threshold=5e-4
    )
    scheduler_critic = ReduceLROnPlateau(
        opt_critic,
        mode="min",
        factor=0.5,
        patience=3,
        threshold=1e-4
    )

    fixed_noise = get_fixed_noise(num_samples=64)

    for epoch in range(NUM_EPOCHS):
        running_loss_gen = 0.0
        running_loss_critic = 0.0
        num_batches = 0

        for batch_idx, (real, _) in enumerate(dataloader):
            real = real.to(DEVICE)
            cur_batch_size = real.size(0)
            num_batches += 1

            # ==========================
            #   Train Critic (N_CRITIC քայլ)
            # ==========================
            for _ in range(N_CRITIC):
                z = torch.randn(cur_batch_size, Z_DIM, 1, 1, device=DEVICE)
                fake = gen(z)

                critic_real = critic(real).view(-1)
                critic_fake = critic(fake.detach()).view(-1)

                gp = gradient_penalty(critic, real, fake.detach(), DEVICE)

                loss_critic = -(critic_real.mean() - critic_fake.mean()) + LAMBDA_GP * gp

                opt_critic.zero_grad(set_to_none=True)
                loss_critic.backward()
                opt_critic.step()

            # ==========================
            #   Train Generator (1 քայլ)
            # ==========================
            z = torch.randn(cur_batch_size, Z_DIM, 1, 1, device=DEVICE)
            fake = gen(z)
            critic_fake_for_g = critic(fake).view(-1)

            loss_gen = -critic_fake_for_g.mean()

            opt_gen.zero_grad(set_to_none=True)
            loss_gen.backward()
            opt_gen.step()

            # կուտակենք epoch-ի միջին loss-ի համար
            running_loss_gen += loss_gen.item()
            running_loss_critic += loss_critic.item()

            # ==========================
            #   Logging (batch-wise)
            # ==========================
            if batch_idx % 100 == 0:
                print(
                    f"Էպոխա [{epoch+1}/{NUM_EPOCHS}] "
                    f"Քայլ [{batch_idx}/{len(dataloader)}] "
                    f"Loss_D: {loss_critic.item():.4f} | Loss_G: {loss_gen.item():.4f}"
                )

        # Epoch-ի միջին loss-եր
        avg_loss_gen = running_loss_gen / num_batches
        avg_loss_critic = running_loss_critic / num_batches

        # Ամեն էպոխից հետո՝ նմուշների պահպանում
        save_samples(gen, epoch + 1, fixed_noise)
        torch.save(gen.state_dict, fr'D:\Checkpoints\Models on Image Data\WGAN\gen_state_{epoch}.pth')
        torch.save(critic.state_dict, fr'D:\Checkpoints\Models on Image Data\WGAN\critic_{epoch}.pth')

        # Scheduler-ների step՝ ըստ միջին loss-ի
        scheduler_gen.step(avg_loss_gen)
        scheduler_critic.step(avg_loss_critic)

        current_lr_gen = opt_gen.param_groups[0]["lr"]
        current_lr_critic = opt_critic.param_groups[0]["lr"]
        print(
            f"📉 Epoch {epoch+1}: "
            f"avg Loss_D={avg_loss_critic:.4f}, avg Loss_G={avg_loss_gen:.4f} | "
            f"LR_gen={current_lr_gen:.6f}, LR_critic={current_lr_critic:.6f}"
        )