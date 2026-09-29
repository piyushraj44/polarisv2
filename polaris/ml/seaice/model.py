"""ConvLSTM encoder for Antarctic sea-ice concentration forecasting.

Architecture
------------
    input   [B, T, C, H, W]      T days of history, C=5 channels
            (SIC, ERA5 u10, v10, t2m, msl)
      |
    ConvLSTM layer 1  (3x3, hidden_1)
    ConvLSTM layer 2  (3x3, hidden_2)
      |
    final hidden state [B, hidden_2, H, W]
      |
    Conv 3x3 -> GroupNorm -> GELU -> Conv 1x1
      |
    delta head -> clamp(last_observed + delta, 0, 1)
      |
    [B, horizon, H, W]              daily SIC maps for lead days +1..+horizon

Three decisions worth defending.

*Why ConvLSTM.* The task is spatio-temporal: ice is advected and deformed by
winds and currents, so the useful signal is in how the field *changes*, not
just how it looks today. A ConvLSTM carries an explicit recurrent state across
the history window; a U-Net with time stacked into channels has to rediscover
temporal ordering from channel position. This is the hackathon-scale analogue
of the IceNet / ANTSIC-UNet family the problem statement cites.

*Why direct multi-step output rather than autoregressive rollout.* Feeding the
model its own prediction back in compounds error and, worse, needs forecast
atmospheric forcing we do not have at inference time. Emitting all `horizon`
maps from the final encoder state in one shot keeps the model honest about
what it actually conditions on: observed history only.

*Why the head predicts a change rather than a concentration.* Sea ice is
overwhelmingly persistent from one day to the next, so the last observed map is
already a strong forecast and an absolute-output network spends most of its
capacity reproducing an input it was already given. Under an MSE objective it
hedges, and the field comes out blurred. That is not a hypothetical: the
absolute-output version of this model was trained and evaluated first, and it
lost to plain persistence at every lead day with nearly twice the MAE. Emitting
`clamp(last_observed + delta, 0, 1)` with a zero-initialised head makes
persistence the model's starting point instead of its competitor. Both modes
are retained (`predict_delta`) so the comparison stays reproducible.

The network is fully convolutional, so it trains on small random patches and
runs inference on the full 332x316 grid without any change.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# Hemisphere-mean sea-ice concentration over the training split (0.165). Used
# only as the output-bias prior, so the network starts from a sensible guess.
SIC_CHANNEL = 0            # index of concentration in the input stack
CLIMATOLOGICAL_MEAN_SIC = 0.165
PRIOR_LOGIT = math.log(CLIMATOLOGICAL_MEAN_SIC / (1.0 - CLIMATOLOGICAL_MEAN_SIC))


class ConvLSTMCell(nn.Module):
    """Standard ConvLSTM cell (Shi et al., 2015) with the four gates fused."""

    def __init__(self, in_ch: int, hidden_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_ch = hidden_ch
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch + hidden_ch, 4 * hidden_ch,
                              kernel_size, padding=padding, bias=True)
        # Forget-gate bias of 1.0 keeps the cell state alive early in training,
        # which matters on short sequences like a 7-day history.
        nn.init.zeros_(self.conv.bias)
        nn.init.constant_(self.conv.bias[hidden_ch:2 * hidden_ch], 1.0)

    def forward(
        self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        c_next = f * c + i * torch.tanh(g)
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_state(self, batch: int, height: int, width: int,
                   device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (batch, self.hidden_ch, height, width)
        return (torch.zeros(shape, device=device, dtype=dtype),
                torch.zeros(shape, device=device, dtype=dtype))


class SeaIceConvLSTM(nn.Module):
    """Stacked ConvLSTM encoder with a direct multi-lead-day output head."""

    def __init__(
        self,
        in_channels: int = 5,
        hidden_dims: tuple[int, ...] | list[int] = (16, 32),
        horizon: int = 7,
        kernel_size: int = 3,
        predict_delta: bool = True,
        sic_mean: float = 0.0,
        sic_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dims = list(hidden_dims)
        self.horizon = horizon
        self.predict_delta = predict_delta

        # Statistics of the SIC input channel, so the network can recover the
        # raw last observed field from its own normalised input without the
        # caller having to pass it in separately.
        self.register_buffer("sic_mean", torch.tensor(float(sic_mean)))
        self.register_buffer("sic_std", torch.tensor(float(sic_std)))

        cells = []
        prev = in_channels
        for hidden in self.hidden_dims:
            cells.append(ConvLSTMCell(prev, hidden, kernel_size))
            prev = hidden
        self.cells = nn.ModuleList(cells)

        head_ch = max(self.hidden_dims[-1] // 2, 16)
        self.head = nn.Sequential(
            nn.Conv2d(self.hidden_dims[-1], head_ch, 3, padding=1),
            nn.GroupNorm(num_groups=min(8, head_ch), num_channels=head_ch),
            nn.GELU(),
            nn.Conv2d(head_ch, horizon, 1),
        )
        if self.predict_delta:
            # Near-zero head: the predicted change starts at ~1e-3, so an
            # untrained network is persistence to within a thousandth of a
            # concentration unit and training can only improve on it.
            #
            # Deliberately near-zero rather than exactly zero. A zeroed final
            # convolution makes the gradient with respect to everything
            # upstream of it identically zero, so the ConvLSTM cells receive no
            # gradient at all on the first step. It recovers once the head
            # weights move, but there is no reason to start crippled.
            nn.init.normal_(self.head[-1].weight, std=1e-3)
            nn.init.zeros_(self.head[-1].bias)
        else:
            # Absolute mode: start at the logit of the climatological mean
            # rather than zero, which would predict 0.5 everywhere for a field
            # whose mean is about 0.17.
            nn.init.normal_(self.head[-1].weight, std=1e-2)
            nn.init.constant_(self.head[-1].bias, PRIOR_LOGIT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, C, H, W] (normalised) -> concentration [B, horizon, H, W].

        In delta mode the head predicts the CHANGE from the last observed
        field and the output is `clamp(last_observed + delta, 0, 1)`.

        Why. Sea ice is overwhelmingly persistent day to day, so the last
        observed map is already a very strong forecast. Asking the network to
        regenerate the whole field from scratch means spending capacity
        reproducing what it was already handed, and an MSE objective answers
        that by hedging - it blurs. Measured on the held-out test split, the
        absolute-output version lost to plain persistence at every lead day
        with nearly twice the MAE, which is exactly the signature of that
        blurring. Predicting the increment makes persistence the model's
        zero point instead of its competitor.
        """
        if x.dim() != 5:
            raise ValueError(f"expected [B,T,C,H,W], got {tuple(x.shape)}")
        b, t, _, h, w = x.shape
        states = [cell.init_state(b, h, w, x.device, x.dtype) for cell in self.cells]

        for step in range(t):
            inp = x[:, step]
            for li, cell in enumerate(self.cells):
                states[li] = cell(inp, states[li])
                inp = states[li][0]

        raw = self.head(states[-1][0])
        if not self.predict_delta:
            return torch.sigmoid(raw)

        # Recover the un-normalised last observed concentration from the
        # model's own input, so no extra plumbing is needed at any call site.
        last = x[:, -1, SIC_CHANNEL] * self.sic_std + self.sic_mean
        return torch.clamp(last.unsqueeze(1) + raw, 0.0, 1.0)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Concentration in [0, 1], shape [B, horizon, H, W]."""
        return self.forward(x)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config(self) -> dict:
        return {
            "architecture": "SeaIceConvLSTM",
            "in_channels": self.in_channels,
            "hidden_dims": self.hidden_dims,
            "horizon": self.horizon,
            "predict_delta": self.predict_delta,
            "sic_mean": float(self.sic_mean),
            "sic_std": float(self.sic_std),
            "n_parameters": self.n_parameters,
        }


# ------------------------------------------------------------------- loss ---
class MaskedIceLoss(nn.Module):
    """Masked MSE over ocean cells plus an L1 term concentrated on the ice edge.

    Plain MSE over a hemisphere is dominated by cells that are trivially 0 or
    trivially 1 all year. The forecast that matters to a navigator is where the
    edge sits, so the edge term reweights the loss toward the transition zone
    (roughly the 5%-50% concentration band) and stops the network from
    hedging into a smooth grey smear across the marginal ice zone.
    """

    def __init__(self, edge_weight: float = 0.25) -> None:
        super().__init__()
        self.edge_weight = edge_weight

    def forward(
        self,
        pred: torch.Tensor,        # [B, H, h, w], already in [0, 1]
        target: torch.Tensor,      # [B, H, h, w]
        valid: torch.Tensor,       # [B, 1, h, w] or [B, H, h, w], bool/float
    ) -> tuple[torch.Tensor, dict[str, float]]:
        mask = valid.to(pred.dtype)
        if mask.shape[1] == 1:
            mask = mask.expand_as(pred)
        denom = mask.sum().clamp_min(1.0)

        mse = (((pred - target) ** 2) * mask).sum() / denom

        edge = ((target > 0.05) & (target < 0.50)).to(pred.dtype) * mask
        edge_denom = edge.sum().clamp_min(1.0)
        edge_l1 = ((pred - target).abs() * edge).sum() / edge_denom

        total = mse + self.edge_weight * edge_l1
        return total, {
            "loss": float(total.detach()),
            "mse": float(mse.detach()),
            "edge_l1": float(edge_l1.detach()),
        }


def build_model(
    horizon: int,
    hidden_dims: list[int],
    in_channels: int = 5,
    predict_delta: bool = True,
    sic_mean: float = 0.0,
    sic_std: float = 1.0,
) -> SeaIceConvLSTM:
    """Construct the forecaster.

    `sic_mean` / `sic_std` must be the normalisation statistics of the
    concentration channel. Delta mode uses them to undo the input
    normalisation internally; leaving them at the identity would make the
    reconstructed "last observed field" wrong.
    """
    return SeaIceConvLSTM(in_channels=in_channels,
                          hidden_dims=tuple(hidden_dims),
                          horizon=horizon,
                          predict_delta=predict_delta,
                          sic_mean=sic_mean, sic_std=sic_std)
