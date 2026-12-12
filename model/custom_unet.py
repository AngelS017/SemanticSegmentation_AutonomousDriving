import torch
import torch.nn as nn

from model.blocks import DownsamplingBlock, UpsamplingBlock


class Custom_U_Net(nn.Module):
    """
    Custom U-Net architecture trained from scratch with a configurable number of
    encoder and decoder stages (used as the initial baseline prior to Transfer Learning).

    Parameters
    ----------
    filters : list[int], optional
        List of channel sizes for the encoder blocks and bottleneck (last entry),
        by default [32, 64, 128, 512, 1024].
    dropout_prob : float, optional
        Dropout probability for encoder and decoder blocks, by default 0.2.
    in_channels : int, optional
        Number of input image channels, by default 3.
    num_classes : int, optional
        Number of output segmentation classes, by default 19.
    use_checkpointing : bool | list[bool], optional
        Whether to use gradient checkpointing for each stage, by default False.
    freeze_encoder : bool, optional
        Whether to freeze encoder and bottleneck weights, by default False.
    """
    def __init__(self, filters: list[int] | None = None, dropout_prob: float = 0.2, in_channels: int = 3,
                 num_classes: int = 19, use_checkpointing: bool | list[bool] = False, freeze_encoder: bool = False):
        super().__init__()

        if filters is None:
            filters = [32, 64, 128, 512, 1024]

        filters_len = len(filters)

        # Checkpointing list logic
        if isinstance(use_checkpointing, bool):
            use_checkpointing = [use_checkpointing] * filters_len

        if len(use_checkpointing) != filters_len:
            raise ValueError(f"use_checkpointing list must have the same length as filters ({filters_len})")

        self.use_checkpointing = any(use_checkpointing)

        # ====================
        # Contracting Path (Encoder - Custom)
        # ====================
        current_channels = in_channels
        encoder_filters = filters[:-1]
        bottleneck_filter = filters[-1]

        self.encoder = nn.ModuleList()
        for layer, out_channels in enumerate(encoder_filters):
            self.encoder.append(
                DownsamplingBlock(
                    current_channels, out_channels, dropout_prob=dropout_prob,
                    use_checkpointing=use_checkpointing[layer]
                )
            )
            current_channels = out_channels

        # ====================
        # Bottleneck
        # ====================
        self.bottleneck = DownsamplingBlock(
            current_channels, bottleneck_filter, dropout_prob=0,
            max_pooling=False, use_checkpointing=use_checkpointing[-1]
        )
        current_channels = bottleneck_filter

        # ====================
        # Expanding Path (Decoder - Custom)
        # ====================
        self.decoder = nn.ModuleList()
        for layer, out_channels in enumerate(reversed(encoder_filters)):
            self.decoder.append(
                UpsamplingBlock(
                    current_channels, out_channels, skip_channels=out_channels,
                    dropout_prob=dropout_prob, use_checkpointing=use_checkpointing[-(layer + 2)]
                )
            )
            current_channels = out_channels

        self.output_conv = nn.Conv2d(current_channels, num_classes, kernel_size=1)

        # ====================
        # Optional Freeze Encoder
        # ====================
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            for param in self.bottleneck.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # PyTorch checkpointing requires at least one input to have requires_grad=True
        if self.use_checkpointing and self.training and not x.requires_grad:
            x.requires_grad_(True)

        skip_connections = []

        # ====================
        # Encoder
        # ====================
        for encoder_block in self.encoder:
            x, skip = encoder_block(x)
            skip_connections.append(skip)

        # Bottleneck
        _, x = self.bottleneck(x)

        # Reverse the skip connections list
        skip_connections = skip_connections[::-1]

        # ====================
        # Decoder
        # ====================
        for skip, decoder_block in zip(skip_connections, self.decoder):
            x = decoder_block(x, skip)

        # ====================
        # Final output
        # ====================
        return self.output_conv(x)
