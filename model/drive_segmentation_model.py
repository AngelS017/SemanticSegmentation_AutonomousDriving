import torch
import torch.nn as nn
from torchvision.models import resnet34, ResNet34_Weights

from model.blocks import UpsamplingBlock


class U_Net(nn.Module):
    """
    U-Net architecture with a pretrained ResNet34 encoder and a 32-channel
    full-resolution (1:1) skip connection block for semantic segmentation.

    Parameters
    ----------
    dropout_prob : float, optional
        Dropout probability for the decoder blocks, by default 0.2.
    num_classes : int, optional
        Number of output classes, by default 19.
    use_checkpointing : bool | list[bool], optional
        Whether to use gradient checkpointing for each of the 5 decoder stages, by default False.
    freeze_encoder : bool, optional
        Whether to freeze the pretrained ResNet34 encoder weights, by default True.
    """
    def __init__(self, dropout_prob: float = 0.2, num_classes: int = 19,
                 use_checkpointing: bool | list[bool] = False, freeze_encoder: bool = True):
        super().__init__()

        num_stages = 5

        # Checkpointing list logic
        if isinstance(use_checkpointing, bool):
            use_checkpointing = [use_checkpointing] * num_stages

        if len(use_checkpointing) != num_stages:
            raise ValueError(f"use_checkpointing list must have length {num_stages}")

        self.use_checkpointing = any(use_checkpointing)

        # ====================
        # Full-Resolution (1:1) Skip Connection Block
        # ====================
        # Placed outside `self.encoder` so its randomly initialized weights train
        # from epoch 0 alongside the decoder (never frozen with ImageNet weights).
        self.full_res_skip = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        for model_layer in self.full_res_skip.modules():
            if isinstance(model_layer, nn.Conv2d):
                nn.init.kaiming_normal_(model_layer.weight, nonlinearity='relu')
                if model_layer.bias is not None:
                    nn.init.constant_(model_layer.bias, 0)

        # ====================
        # Contracting Path (Encoder - ResNet34)
        # ====================
        resnet = resnet34(weights=ResNet34_Weights.DEFAULT)

        self.encoder = nn.ModuleDict({
            'stem': nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu
            ),
            'maxpool': resnet.maxpool,
            'layer1': resnet.layer1,
            'layer2': resnet.layer2,
            'layer3': resnet.layer3
        })

        # ====================
        # Bottleneck
        # ====================
        self.bottleneck = resnet.layer4

        # ====================
        # Expanding Path (Decoder - ResNet34)
        # ====================
        self.decoder = nn.ModuleList([
            # Up1: 512 -> upsample to 256 + 256 (skip3) -> 256
            UpsamplingBlock(in_channels=512, out_channels=256, skip_channels=256, dropout_prob=dropout_prob,
                            use_checkpointing=use_checkpointing[0]),
            # Up2: 256 -> upsample to 128 + 128 (skip2) -> 128
            UpsamplingBlock(in_channels=256, out_channels=128, skip_channels=128, dropout_prob=dropout_prob,
                            use_checkpointing=use_checkpointing[1]),
            # Up3: 128 -> upsample to 64 + 64 (skip1) -> 64
            UpsamplingBlock(in_channels=128, out_channels=64, skip_channels=64, dropout_prob=dropout_prob,
                            use_checkpointing=use_checkpointing[2]),
            # Up4: 64 -> upsample to 64 + 64 (skip0) -> 64
            UpsamplingBlock(in_channels=64, out_channels=64, skip_channels=64, dropout_prob=dropout_prob,
                            use_checkpointing=use_checkpointing[3]),
            # Up5: 64 -> upsample to 32 + 32 (skip_full) -> 32
            UpsamplingBlock(in_channels=64, out_channels=32, skip_channels=32, dropout_prob=dropout_prob,
                            use_checkpointing=use_checkpointing[4]),
        ])
        self.output_conv = nn.Conv2d(32, num_classes, kernel_size=1)

        # ====================
        # Freeze Encoder (Transfer Learning / Fine-Tuning)
        # ====================
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            for param in self.bottleneck.parameters():
                param.requires_grad = False

    # @torch.compiler.disable
    def _eager_maxpool(self, x: torch.Tensor) -> torch.Tensor:
        """Executes MaxPool2d outside of torch.compile to prevent a torchinductor bug."""
        return self.encoder['maxpool'](x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # PyTorch checkpointing requires at least one input to have requires_grad=True
        if self.use_checkpointing and self.training and not x.requires_grad:
            x.requires_grad_(True)

        # ====================
        # Full-Resolution (1:1) Skip Connection
        # ====================
        skip_full = self.full_res_skip(x)       # H, W, 32 channels

        # ====================
        # Encoder (ResNet34)
        # ====================
        skip0 = self.encoder['stem'](x)         # H/2, W/2, 64 channels

        x = self._eager_maxpool(skip0)          # H/4, W/4, 64 channels
        skip1 = self.encoder['layer1'](x)       # H/4, W/4, 64 channels

        skip2 = self.encoder['layer2'](skip1)   # H/8, W/8, 128 channels
        skip3 = self.encoder['layer3'](skip2)   # H/16, W/16, 256 channels

        bottleneck = self.bottleneck(skip3)     # H/32, W/32, 512 channels

        # ====================
        # Decoder
        # ====================
        x = bottleneck
        x = self.decoder[0](x, skip3)        # Up 1
        x = self.decoder[1](x, skip2)        # Up 2
        x = self.decoder[2](x, skip1)        # Up 3
        x = self.decoder[3](x, skip0)        # Up 4
        x = self.decoder[4](x, skip_full)    # Up 5 (Full-resolution 1:1 skip connection)

        # ====================
        # Final output
        # ====================
        output = self.output_conv(x)

        return output
