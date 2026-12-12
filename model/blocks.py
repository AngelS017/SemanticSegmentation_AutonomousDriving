import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class DownsamplingBlock(nn.Module):
    """
    Downsampling block for the encoder part of the custom U-Net architecture.
    It consists of a convolutional block (Convolutions + BatchNorm + ReLU)
    followed by a max pooling layer and optional dropout.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    dropout_prob : float, optional
        Dropout probability, by default 0.2.
    max_pooling : bool, optional
        Whether to apply max pooling, by default True.
    use_checkpointing : bool, optional
        Whether to use gradient checkpointing, by default False.
    """
    def __init__(self, in_channels: int, out_channels: int, dropout_prob: float = 0.2,
                 max_pooling: bool = True, use_checkpointing: bool = False):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        # Main convolutional block (Convolutions + BatchNorm + ReLU)
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

        # Weight initialization he_normal (Kaiming Normal) for Conv layers
        for model_layer in self.conv_block.modules():
            if isinstance(model_layer, nn.Conv2d):
                nn.init.kaiming_normal_(model_layer.weight, nonlinearity='relu')
                if model_layer.bias is not None:
                    nn.init.constant_(model_layer.bias, 0)

        # Max pooling layer (applied after skip connection)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2) if max_pooling else nn.Identity()

        # Dropout layer (applied after skip connection)
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Convolutions + BatchNorm + ReLU (this output is our skip connection)
        if self.use_checkpointing and self.training:
            skip_connection = checkpoint(self.conv_block, x, use_reentrant=False, preserve_rng_state=False)
        else:
            skip_connection = self.conv_block(x)

        # 2. Max Pooling (run in eager mode to avoid torchinductor bug with MaxPool2d backward + bf16)
        next_layer = self._eager_maxpool(skip_connection)

        # 3. Dropout
        next_layer = self.dropout(next_layer)

        return next_layer, skip_connection

    # @torch.compiler.disable
    def _eager_maxpool(self, x: torch.Tensor) -> torch.Tensor:
        """Executes MaxPool2d outside of torch.compile to prevent a torchinductor bug
        where the fused Triton kernel for max_pool2d_with_indices backward generates
        out-of-bounds indices (assertion: 0 <= index < 4) with bf16 mixed precision."""
        return self.maxpool(x)


class UpsamplingBlock(nn.Module):
    """
    Upsampling block for the decoder part of the U-Net architecture.
    It consists of a transposed convolution layer (Upsampling) followed by a
    convolutional block (Convolutions + BatchNorm + ReLU).

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    skip_channels : int
        Number of skip connection channels.
    dropout_prob : float, optional
        Dropout probability, by default 0.2.
    use_checkpointing : bool, optional
        Whether to use gradient checkpointing, by default False.
    """
    def __init__(self, in_channels: int, out_channels: int, skip_channels: int,
                 dropout_prob: float = 0.2, use_checkpointing: bool = False):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        # Transposed convolution layer (Upsampling)
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

        # Dropout layer (applied after upsampling)
        self.dropout = nn.Dropout2d(p=dropout_prob)

        # Main convolutional block (Convolutions + BatchNorm + ReLU)
        self.conv_block = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

        # Weight initialization he_normal (Kaiming Normal) for Transposed Conv
        nn.init.kaiming_normal_(self.upsample.weight, nonlinearity='relu')
        if self.upsample.bias is not None:
            nn.init.constant_(self.upsample.bias, 0)

        # Weight initialization he_normal (Kaiming Normal) for Conv layers
        for model_layer in self.conv_block.modules():
            if isinstance(model_layer, nn.Conv2d):
                nn.init.kaiming_normal_(model_layer.weight, nonlinearity='relu')
                if model_layer.bias is not None:
                    nn.init.constant_(model_layer.bias, 0)

    def forward(self, expansive_input: torch.Tensor, contractive_input: torch.Tensor = None) -> torch.Tensor:
        # Apply transposed convolution (Upsampling)
        up = self.upsample(expansive_input)
        # Dropout layer (applied after upsampling)
        up = self.dropout(up)

        if contractive_input is not None:
            # Concatenate the upsampled features with the skip connection from the corresponding encoder stage
            # merge = torch.cat([up, contractive_input], dim=1).contiguous()
            merge = torch.cat([up, contractive_input], dim=1)
        else:
            # merge = up.contiguous()
            merge = up

        # Convolutions + BatchNorm + ReLU
        if self.use_checkpointing and self.training:
            conv = checkpoint(self.conv_block, merge, use_reentrant=False, preserve_rng_state=False)
        else:
            conv = self.conv_block(merge)

        return conv
