import torch
import torch.nn as nn
import torch.nn.functional as F

def add_noise(tensor, sigma, clamp: bool = False):
    noise = torch.randn_like(tensor) * sigma
    if clamp:
        return torch.clamp(tensor + noise, 0, 1)
    return tensor + noise

class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding="same"):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.act(x)
        return x


class UNet(nn.Module):
    """Custom U-Net architecture for Noise2Noise (see Appendix, Table 2)."""

    def __init__(self, in_channels=3, out_channels=3):
        super(UNet, self).__init__()

        self.c0 = Conv(in_channels, 48, 3, stride=1, padding="same")
        self.c1 = Conv(48, 48, 3, stride=1, padding="same")
        self.c2 = Conv(48, 48, 3, stride=1, padding="same")
        self.c3 = Conv(48, 48, 3, stride=1, padding="same")
        self.c4 = Conv(48, 48, 3, stride=1, padding="same")
        self.c5 = Conv(48, 48, 3, stride=1, padding="same")
        self.c6 = Conv(48, 48, 3, stride=1, padding="same")

        self.dc5a = Conv(96, 96, 3, stride=1, padding="same")
        self.dc5b = Conv(96, 96, 3, stride=1, padding="same")
        self.dc4a = Conv(144, 96, 3, stride=1, padding="same")
        self.dc4b = Conv(96, 96, 3, stride=1, padding="same")
        self.dc3a = Conv(144, 96, 3, stride=1, padding="same")
        self.dc3b = Conv(96, 96, 3, stride=1, padding="same")
        self.dc2a = Conv(144, 96, 3, stride=1, padding="same")
        self.dc2b = Conv(96, 96, 3, stride=1, padding="same")
        self.dc1a = Conv(96 + in_channels, 64, 3, stride=1, padding="same")
        self.dc1b = Conv(64, 32, 3, stride=1, padding="same")
        self.dc1c = nn.Conv2d(32, out_channels, 3, stride=1, padding="same")

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_in', nonlinearity='leaky_relu', a=0.1)
                m.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert len(x.shape) == 4, f"x must be a 4D tensor (format B, C, H, W), got {x.shape}"
        pool0 = x

        x = self.c0(x)
        x = self.c1(x)
        pool1 = F.max_pool2d(x, 2)

        x = self.c2(pool1)
        pool2 = F.max_pool2d(x, 2)

        x = self.c3(pool2)
        pool3 = F.max_pool2d(x, 2)

        x = self.c4(pool3)
        pool4 = F.max_pool2d(x, 2)

        x = self.c5(pool4)
        x = F.max_pool2d(x, 2)
        bottleneck = self.c6(x)
        x = bottleneck

        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = torch.concat((x, pool4), dim=1)
        x = self.dc5a(x)
        x = self.dc5b(x)

        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = torch.concat((x, pool3), dim=1)
        x = self.dc4a(x)
        x = self.dc4b(x)

        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = torch.concat((x, pool2), dim=1)
        x = self.dc3a(x)
        x = self.dc3b(x)

        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = torch.concat((x, pool1), dim=1)
        x = self.dc2a(x)
        x = self.dc2b(x)

        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = torch.concat((x, pool0), dim=1)
        x = self.dc1a(x)
        x = self.dc1b(x)

        x = self.dc1c(x)
        return x, bottleneck


epochs = 200

unet = UNet(in_channels=3)
unet = unet.to(device)

unet.train()
optimizer = torch.optim.AdamW(unet.parameters(), betas=(0.9, 0.99), eps=1e-8, lr=1e-3)
criterion = nn.MSELoss()

avg_epoch_loss = []

for epoch in range(epochs):
    epoch_loss = 0.0

    for batch_idx, x in enumerate(dataloader):
        x: torch.Tensor = x.to(device, non_blocking=True)

        sigma = (torch.rand(1).item() * 50) / 255
        x1 = add_noise(x, sigma)
        x2 = add_noise(x, sigma)

        optimizer.zero_grad()
        denoised_images, _ = unet(x1)

        loss = criterion(denoised_images, x2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)

        optimizer.step()
        epoch_loss += loss.item()

    avg = epoch_loss / len(dataloader)
    avg_epoch_loss.append(avg)

print("Training completed!")
torch.cuda.empty_cache()
