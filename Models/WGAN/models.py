# models.py
import torch.nn as nn


class Generator(nn.Module):
    """
    Գեներատոր՝ DCGAN-անման կառուցվածքով.
    Մուտք: z ~ N(0, I), ձև՝ (N, Z_DIM, 1, 1)
    Ելք: պատկերը՝ (N, 1, 28, 28), արժեքները [-1, 1]
    """
    def __init__(self, z_dim=100, img_channels=1, feature_g=64):
        super().__init__()
        self.net = nn.Sequential(
            # input: N x z_dim x 1 x 1
            nn.ConvTranspose2d(z_dim, feature_g * 4, kernel_size=7, stride=1, padding=0, bias=False),  # 7x7
            nn.BatchNorm2d(feature_g * 4),
            nn.ReLU(True),

            # N x (feature_g*4) x 7 x 7
            nn.ConvTranspose2d(feature_g * 4, feature_g * 2, kernel_size=4, stride=2, padding=1, bias=False),  # 14x14
            nn.BatchNorm2d(feature_g * 2),
            nn.ReLU(True),

            # N x (feature_g*2) x 14 x 14
            nn.ConvTranspose2d(feature_g * 2, img_channels, kernel_size=4, stride=2, padding=1, bias=False),    # 28x28
            nn.Tanh(),  # ելքը՝ [-1, 1]
        )

    def forward(self, z):
        return self.net(z)


class Critic(nn.Module):
    """
    Critic (Discriminator)՝ Wasserstein score-ի համար.
    Մուտք: պատկերը՝ (N, 1, 28, 28)
    Ելք: scalar score յուրաքանչյուր sample-ի համար՝ (N, 1)
    """
    def __init__(self, img_channels=1, feature_d=64):
        super().__init__()
        self.net = nn.Sequential(
            # 28x28 -> 14x14
            nn.Conv2d(img_channels, feature_d, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # 14x14 -> 7x7
            nn.Conv2d(feature_d, feature_d * 2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(feature_d * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            # 7x7 -> 3x3
            nn.Conv2d(feature_d * 2, feature_d * 4, kernel_size=3, stride=2, padding=0),
            nn.InstanceNorm2d(feature_d * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Linear(feature_d * 4 * 3 * 3, 1)

    def forward(self, x):
        out = self.net(x)
        out = out.view(out.size(0), -1)  # flatten
        return self.fc(out)