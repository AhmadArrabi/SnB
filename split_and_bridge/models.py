import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, batch_norm=True, activation=nn.ReLU):
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding),
            activation(inplace=False)
        ]
        if batch_norm:
            layers.insert(1, nn.BatchNorm2d(out_ch))
        layers += [
            nn.Conv2d(out_ch, out_ch, kernel_size, padding=padding),
            activation(inplace=False)
        ]
        if batch_norm:
            layers.insert(-1, nn.BatchNorm2d(out_ch))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)
    
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, batch_norm=True, activation=nn.ReLU):
        super().__init__()
        padding = kernel_size // 2
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False))
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(activation(inplace=True))

        layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, bias=False))
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))

        self.conv = nn.Sequential(*layers)

        # shortcut for channel mismatch
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        self.activation = activation(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out += self.shortcut(x)
        return self.activation(out)
    
class UNet_with_encoder(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        base_channels=64,
        depth=4,
        batch_norm=True,
        kernel_size=3,
        activation=nn.ReLU,
        big_time_dim=None,
        residual_blocks=False
    ):
        super().__init__()
        self.depth = depth

        if big_time_dim is not None:
            self.big_time_dim = big_time_dim
            self.big_time_proj = nn.Sequential(
                nn.Linear(1, big_time_dim),
                nn.ReLU(),
                nn.Linear(big_time_dim, big_time_dim)
            )

        self.down_convs = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.channel_reducers = nn.ModuleList()

        # Encoder
        channels = in_channels
        if big_time_dim is not None:
            channels += big_time_dim
        
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            if residual_blocks:
                self.down_convs.append(ResidualBlock(channels, out_ch, kernel_size, batch_norm, activation))
            else:
                self.down_convs.append(ConvBlock(channels, out_ch, kernel_size, batch_norm, activation))
            self.pools.append(nn.MaxPool2d(kernel_size=2))
            channels = out_ch

        # Bottleneck
        if residual_blocks:
            self.bottleneck = ResidualBlock(channels, channels * 2, kernel_size, batch_norm, activation)
        else:
            self.bottleneck = ConvBlock(channels, channels * 2, kernel_size, batch_norm, activation)
        channels = channels * 2

        # Decoder
        for i in reversed(range(depth)):
            out_ch = base_channels * (2 ** i)
            self.upsamples.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True))
            self.channel_reducers.append(nn.Conv2d(channels, out_ch, kernel_size=1))
            if residual_blocks:
                self.up_convs.append(ResidualBlock(out_ch * 2, out_ch, kernel_size, batch_norm, activation))
            else:
                self.up_convs.append(ConvBlock(out_ch * 2, out_ch, kernel_size, batch_norm, activation))
            channels = out_ch

        # Final output layer
        #self.final_conv = nn.Sequential(ConvBlock(channels))
        self.output_encoder = nn.Sequential(
            nn.Conv2d(channels, 128, kernel_size=3, stride=2, padding=1),  # 128 -> 128
            nn.SiLU(inplace=True),
             nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),      # 128 -> 128
            nn.SiLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),       # 128 -> 64
            nn.SiLU(inplace=True),
            nn.Conv2d(256, out_channels, kernel_size=1)                    # final (B, 4, 64, 64)
        )


    def forward(self, x, big_t=None):
        B, _, H, W = x.shape
        
        if big_t is not None:
            big_t_proj = self.big_time_proj(big_t).view(B, self.big_time_dim, 1, 1)  # (B, C_t, 1, 1)
            big_t_proj = big_t_proj.expand(-1, -1, H, W)  # (B, C_t, H, W)
            x_cat = [x, big_t_proj]
            x = torch.cat(x_cat, dim=1)
        
        skip_connections = []

        for down, pool in zip(self.down_convs, self.pools):
            x = down(x)
            skip_connections.append(x)
            x = pool(x)
        
        x = self.bottleneck(x)
        
        for upsample, reduce, up_conv, skip in zip(
            self.upsamples, self.channel_reducers, self.up_convs, reversed(skip_connections)
        ):
            x = upsample(x)
            x = reduce(x)
            if x.size() != skip.size():
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat([x, skip], dim=1)
            x = up_conv(x)
        
        return self.output_encoder(x)

class UNet_with_decoder(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        base_channels=64,
        depth=4,
        batch_norm=True,
        kernel_size=3,
        activation=nn.ReLU,
        big_time_dim=None,
        residual_blocks=False
    ):
        super().__init__()
        self.depth = depth

        if big_time_dim is not None:
            self.big_time_dim = big_time_dim
            self.big_time_proj = nn.Sequential(
                nn.Linear(1, big_time_dim),
                nn.ReLU(),
                nn.Linear(big_time_dim, big_time_dim)
            )

        self.down_convs = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.channel_reducers = nn.ModuleList()

        # Encoder
        channels = in_channels
        if big_time_dim is not None:
            channels += big_time_dim
        
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            if residual_blocks:
                self.down_convs.append(ResidualBlock(channels, out_ch, kernel_size, batch_norm, activation))
            else:
                self.down_convs.append(ConvBlock(channels, out_ch, kernel_size, batch_norm, activation))
            self.pools.append(nn.MaxPool2d(kernel_size=2))
            channels = out_ch

        # Bottleneck
        if residual_blocks:
            self.bottleneck = ResidualBlock(channels, channels * 2, kernel_size, batch_norm, activation)
        else:
            self.bottleneck = ConvBlock(channels, channels * 2, kernel_size, batch_norm, activation)
        channels = channels * 2

        # Decoder
        for i in reversed(range(depth)):
            out_ch = base_channels * (2 ** i)
            self.upsamples.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True))
            self.channel_reducers.append(nn.Conv2d(channels, out_ch, kernel_size=1))
            if residual_blocks:
                self.up_convs.append(ResidualBlock(out_ch * 2, out_ch, kernel_size, batch_norm, activation))
            else:
                self.up_convs.append(ConvBlock(out_ch * 2, out_ch, kernel_size, batch_norm, activation))
            channels = out_ch

        # Final output layer
        self.output_decoder = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),

            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 64 -> 128
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),

            nn.Conv2d(256, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x, big_t=None):
        B, _, H, W = x.shape
        
        if big_t is not None:
            big_t_proj = self.big_time_proj(big_t).view(B, self.big_time_dim, 1, 1)  # (B, C_t, 1, 1)
            big_t_proj = big_t_proj.expand(-1, -1, H, W)  # (B, C_t, H, W)
            x_cat = [x, big_t_proj]
            x = torch.cat(x_cat, dim=1)
        
        skip_connections = []

        for down, pool in zip(self.down_convs, self.pools):
            x = down(x)
            skip_connections.append(x)
            x = pool(x)
        
        x = self.bottleneck(x)
        
        for upsample, reduce, up_conv, skip in zip(
            self.upsamples, self.channel_reducers, self.up_convs, reversed(skip_connections)
        ):
            x = upsample(x)
            x = reduce(x)
            if x.size() != skip.size():
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat([x, skip], dim=1)
            x = up_conv(x)
        
        return self.output_decoder(x)
    
class decoder(nn.Module):
    def __init__(self, in_channels, out_channels, big_time_dim=None):
        super().__init__()
        
        if big_time_dim is not None:
            self.big_time_dim = big_time_dim
            self.big_time_proj = nn.Sequential(
                nn.Linear(1, big_time_dim),
                nn.SiLU(),
                nn.Linear(big_time_dim, big_time_dim)
            )

        channels = in_channels
        if big_time_dim is not None:
            channels += big_time_dim

        self.network = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),

            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 64 -> 128
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),

            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 128 -> 256
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),

            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 256 -> 512
            nn.Conv2d(128, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x, big_t=None):
        B, _, H, W = x.shape
        if big_t is not None:
            big_t_proj = self.big_time_proj(big_t).view(B, self.big_time_dim, 1, 1)  # (B, C_t, 1, 1)
            big_t_proj = big_t_proj.expand(-1, -1, H, W)  # (B, C_t, H, W)
            x_cat = [x, big_t_proj]
            x = torch.cat(x_cat, dim=1)
        return self.network(x)
    
class encoder(nn.Module):
    def __init__(self, in_channels, out_channels, big_time_dim=None):
        super().__init__()
        if big_time_dim is not None:
            self.big_time_dim = big_time_dim
            self.big_time_proj = nn.Sequential(
                nn.Linear(1, big_time_dim),
                nn.SiLU(),
                nn.Linear(big_time_dim, big_time_dim)
            )

        channels = in_channels
        if big_time_dim is not None:
            channels += big_time_dim

        self.network = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, stride=2, padding=1),  # 512 -> 256
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),       # 256 -> 128
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 32, kernel_size=3, stride=2, padding=1),       # 128 -> 64
            nn.SiLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1)                    # final (B, 4, 64, 64)
        )

    def forward(self, x, big_t=None):
        B, _, H, W = x.shape
        if big_t is not None:
            big_t_proj = self.big_time_proj(big_t).view(B, self.big_time_dim, 1, 1)  # (B, C_t, 1, 1)
            big_t_proj = big_t_proj.expand(-1, -1, H, W)  # (B, C_t, H, W)
            x_cat = [x, big_t_proj]
            x = torch.cat(x_cat, dim=1)
        return self.network(x)

class contrastive_resnet(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        base_model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(base_model.children())[:-1])
        self.projection_head = nn.Sequential(
            nn.Linear(512, latent_dim)
        )
        
    def forward(self, x):
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        x = self.projection_head(x)
        return x

if __name__ == "__main__":
    model = UNet_with_decoder(in_channels=3, out_channels=1, base_channels=32, depth=4)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    print(out.shape)

# MultiVae Official Classifiers
class Flatten(torch.nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class ClfImg(nn.Module):
    """MNIST image-to-digit classifier from MultiVae."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(  
            nn.Conv2d(3, 10, kernel_size=4, stride=2, padding=1),  
            nn.Dropout2d(0.5),
            nn.ReLU(),
            nn.Conv2d(10, 20, kernel_size=4, stride=2, padding=1),  
            nn.Dropout2d(0.5),
            nn.ReLU(),
            Flatten(),  
            nn.Linear(980, 128),  
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(128, 10),  
        )

    def forward(self, x):
        h = self.encoder(x)
        return h