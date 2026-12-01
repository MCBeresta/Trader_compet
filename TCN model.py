
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x):
        # x: [batch, channels, time]
        x = F.pad(x, (self.left_padding, 0))
        return self.conv(x)


class TCNBlock(nn.Module):
    def __init__(self, channels, dilation, dropout=0.05):
        super().__init__()

        self.conv1 = CausalConv1d(
            channels, channels, kernel_size=3, dilation=dilation
        )
        self.conv2 = CausalConv1d(
            channels, channels, kernel_size=3, dilation=dilation
        )

        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x

        z = self.conv1(x)
        z = F.gelu(self.norm1(z))
        z = self.dropout(z)

        z = self.conv2(z)
        z = F.gelu(self.norm2(z))
        z = self.dropout(z)

        return residual + z


class TCN(nn.Module):
    def __init__(
        self,
        n_features=112,
        channels=64,
        n_targets=2,
        dropout=0.05,
    ):
        super().__init__()

        self.input_proj = nn.Conv1d(
            n_features, channels, kernel_size=1
        )

        self.blocks = nn.Sequential(*[
            TCNBlock(channels, dilation=2**i, dropout=dropout)
            for i in range(8)
        ])

        self.head = nn.Conv1d(channels, n_targets, kernel_size=1)

    def forward(self, x):
        # Input:  [B, T, 112]
        # Output: [B, T, 2]
        x = x.transpose(1, 2)  # [B, 112, T]
        x = self.input_proj(x)
        x = self.blocks(x)
        x = self.head(x)
        return x.transpose(1, 2)


if __name__ == "__main__":
    model = TCN()
    x = torch.randn(16, 512, 112)
    y = model(x)

    print(y.shape)  # torch.Size([16, 512, 2])