"""Small pose transformer with a classification head and a masked-pose reconstruction head."""

from __future__ import annotations

import torch
from torch import nn


class PoseEncoder(nn.Module):
    def __init__(self, num_points: int, in_ch: int = 2, seq_len: int = 64, dim: int = 256, depth: int = 4,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_points, self.in_ch = num_points, in_ch
        # per point: in_ch masked coordinates + 1 detection flag
        self.embed = nn.Sequential(nn.Linear(num_points * (in_ch + 1), dim), nn.GELU(), nn.Linear(dim, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, seq_len + 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, xy: torch.Tensor, conf: torch.Tensor, frame_mask: torch.Tensor | None = None):
        """xy (B,T,P,C), conf (B,T,P) in {0,1}; frame_mask (B,T) True = replaced by mask token."""

        b, t, _, _ = xy.shape
        tokens = self.embed(torch.cat([xy * conf.unsqueeze(-1), conf.unsqueeze(-1)], -1).flatten(2))
        if frame_mask is not None:
            tokens = torch.where(frame_mask.unsqueeze(-1), self.mask_token.expand(b, t, -1), tokens)
        tokens = torch.cat([self.cls.expand(b, -1, -1), tokens], 1) + self.pos[:, : t + 1]
        out = self.norm(self.blocks(tokens))
        return out[:, 0], out[:, 1:]


class SignModel(nn.Module):
    def __init__(self, num_points: int, num_classes: int = 0, in_ch: int = 2, **kwargs):
        super().__init__()
        self.encoder = PoseEncoder(num_points, in_ch=in_ch, **kwargs)
        dim = self.encoder.cls.shape[-1]
        self.recon = nn.Linear(dim, num_points * in_ch)
        self.head = nn.Linear(dim, num_classes) if num_classes else None

    def classify(self, xy, conf):
        cls, frames = self.encoder(xy, conf)
        return self.head(0.5 * (cls + frames.mean(1)))

    def reconstruct(self, xy, conf, frame_mask):
        _, frames = self.encoder(xy, conf, frame_mask)
        return self.recon(frames).view(*xy.shape)


def span_mask(batch: int, length: int, ratio: float, generator: torch.Generator, span: int = 4) -> torch.Tensor:
    """Boolean (B,T) mask covering ~``ratio`` of frames with contiguous spans."""

    mask = torch.zeros(batch, length, dtype=torch.bool)
    n_spans = max(1, round(length * ratio / span))
    starts = torch.randint(0, length - span + 1, (batch, n_spans), generator=generator)
    for offset in range(span):
        mask.scatter_(1, starts + offset, True)
    return mask
