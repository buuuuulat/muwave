"""Student models for distilling REVE on PhysioNet-MI.

Every student maps `x` [B, C, T] (EEG trial) and `pos` [C, 3] (electrode xyz in meters) to logits [B, n_classes].

    EEGNet    compact CNN (Lawhern et al., 2018)             pos: none | mlp
    MiniREVE  REVE (El Ouahidi et al., 2025), ~1000x smaller  pos: none | mlp | reve

`build_student("eegnet-4k", pos="mlp")` builds one of the sizes listed in STUDENTS.
`python -m muwave.models.students` prints the parameter count of every size and position mode.
"""

import json
import math
from itertools import count
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


HEAD_RADIUS = 0.1  # meters: pos / HEAD_RADIUS is O(1), a friendlier input scale for a plain MLP


def mlp(d_in: int, d_out: int, d_hidden: int = 32) -> nn.Sequential:
    """The "simple MLP" used by both students to turn coordinates into weights or embeddings."""
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


# ---------------------------------------------------------------------------------------------------------------
# EEGNet
# ---------------------------------------------------------------------------------------------------------------


def max_norm_(weight: torch.Tensor, max_norm: float):
    """Projects every output unit of `weight` onto the L2 ball of radius `max_norm`, in place (Keras constraint)."""
    with torch.no_grad():
        weight.copy_(torch.renorm(weight, p=2, dim=0, maxnorm=max_norm))


class SpatialFilter(nn.Module):
    """EEGNet's depthwise spatial convolution: `d` spatial filters (weights over channels) per temporal filter.

    pos="none"  one free weight per channel index, as in the paper. The channel order is baked into the weights.
    pos="mlp"   the weight of a channel is a function of its position, w = MLP(xyz): a filter becomes a smooth
                map over the scalp and the layer works with any set and order of electrodes.

    An additive positional embedding would be a no-op here: the convolution is linear in the channels, so the
    embedding turns into a per-filter constant that the following BatchNorm removes. Positions can only matter
    through the filter weights. Filters are kept at L2 norm <= 1 (the paper's max-norm constraint) in both modes.
    """

    def __init__(self, n_filters: int, d: int, n_chans: int, pos: str):
        super().__init__()
        self.groups = n_filters
        if pos == "mlp":
            self.weight, self.mlp = None, mlp(3, n_filters * d)
        else:
            self.weight, self.mlp = nn.Parameter(torch.empty(n_filters * d, n_chans)), None
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))  # default init of nn.Conv2d

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:  # [B, F1, C, T] -> [B, F1 * d, 1, T]
        if self.mlp is None:
            max_norm_(self.weight, 1.0)
            weight = self.weight
        else:
            weight = torch.renorm(self.mlp(pos / HEAD_RADIUS).T, p=2, dim=0, maxnorm=1.0)
        return F.conv2d(x, weight[:, None, :, None], groups=self.groups)


class EEGNet(nn.Module):
    """EEGNet-`f1`,`d` (Lawhern et al., 2018, https://arxiv.org/abs/1611.08024).

    Block 1: `f1` temporal filters (0.5 s kernel) -> `d` spatial filters each -> ELU -> average pool to sfreq / 4.
    Block 2: separable convolution (0.5 s depthwise kernel + pointwise to `f2`) -> ELU -> average pool to sfreq / 32.
    Head:    linear on the flattened features, max-norm 0.25.

    Kernel lengths follow the paper's rule of 0.5 s, so sfreq=128 gives the paper's exact 64 and 16.
    """

    pos_modes = ("none", "mlp")

    def __init__(
        self,
        n_chans: int = 64,
        n_times: int = 800,
        n_classes: int = 4,
        sfreq: int = 200,
        f1: int = 8,
        d: int = 2,
        f2: int | None = None,
        dropout: float = 0.25,  # the paper's value for cross-subject classification
        pos: str = "none",
    ):
        super().__init__()
        assert pos in self.pos_modes, f"EEGNet supports pos in {self.pos_modes}, got {pos!r}"
        f2 = f2 or f1 * d
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, (1, sfreq // 2), padding="same", bias=False),
            nn.BatchNorm2d(f1),
        )
        self.spatial = SpatialFilter(f1, d, n_chans, pos)
        self.pool1 = nn.Sequential(nn.BatchNorm2d(f1 * d), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.separable = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, sfreq // 8), padding="same", groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, 1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(f2 * (n_times // 32), n_classes)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x[:, None])  # [B, f1, C, T]
        x = self.pool1(self.spatial(x, pos))  # [B, f1 * d, 1, T / 4]
        x = self.separable(x)  # [B, f2, 1, T / 32]
        max_norm_(self.head.weight, 0.25)
        return self.head(x.flatten(1))


# ---------------------------------------------------------------------------------------------------------------
# MiniREVE
# ---------------------------------------------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Attention(nn.Module):
    """Pre-norm multi-head self-attention without biases, as in REVE."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} is not divisible by heads {heads}"
        self.heads = heads
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, N, D]
        b, n, _ = x.shape
        q, k, v = self.to_qkv(self.norm(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)  # 3 x [B, H, N, d]
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class FeedForward(nn.Module):
    """Pre-norm GEGLU feed-forward without biases, as in REVE: out = W2 (h * gelu(gate)), [h, gate] = W1 x."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.proj_in = nn.Linear(dim, hidden * 2, bias=False)
        self.proj_out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, gate = self.proj_in(self.norm(x)).chunk(2, dim=-1)
        return self.proj_out(h * F.gelu(gate))


class FourierPos4D(nn.Module):
    """REVE's Fourier embedding of p = (x, y, z, t): cos and sin of 2 pi k.(p + margin) / (1 + 2 margin).

    REVE takes every integer frequency vector k in {0..n-1}^4 and truncates the list when it is longer than
    dim / 2, which at small widths drops whole axes (x first). Here the n^4 vectors are sorted from low to high
    frequency before truncation, so all four axes are covered at any width; dim = 2 n^4 is exactly REVE's set.
    """

    def __init__(self, dim: int, margin: float = 0.4):
        super().__init__()
        assert dim % 2 == 0, "the Fourier embedding needs an even dim"
        n = next(n for n in count(1) if 2 * n**4 >= dim)
        grid = sorted(torch.cartesian_prod(*[torch.arange(n)] * 4).tolist(), key=lambda k: (sum(k), max(k), k))
        self.margin = margin
        self.register_buffer("freqs", torch.tensor(grid[: dim // 2]) * 2 * math.pi / (1 + 2 * margin))

    def forward(self, p: torch.Tensor) -> torch.Tensor:  # [..., 4] -> [..., dim]
        phase = (p + self.margin) @ self.freqs.T
        return torch.cat([phase.cos(), phase.sin()], dim=-1)


class PositionEncoding(nn.Module):
    """Embedding of every token's place (x, y, z, index of the time patch), added to the patch embeddings.

    pos="reve"  LayerNorm(Fourier(p) + MLP(p)) with REVE's one-layer MLP and units (meters, 0.1 per patch).
    pos="mlp"   the simple MLP alone, on coordinates scaled to O(1).

    With pos="none" the model has no PositionEncoding at all and sees an unordered bag of patches: it cannot
    tell electrodes or time steps apart, which makes it the lower bound of this ablation.
    """

    def __init__(self, dim: int, pos: str):
        super().__init__()
        self.pos = pos
        if pos == "reve":
            self.fourier = FourierPos4D(dim)
            self.mlp = nn.Sequential(nn.Linear(4, dim, bias=False), nn.GELU(), nn.LayerNorm(dim))
            self.norm = nn.LayerNorm(dim)
        else:
            self.mlp = mlp(4, dim)

    def forward(self, pos: torch.Tensor, n_patches: int) -> torch.Tensor:  # [C, 3] -> [C, P, D]
        xyz_scale, t_scale = (1.0, 0.1) if self.pos == "reve" else (1 / HEAD_RADIUS, 1.0)
        xyz = (pos * xyz_scale)[:, None].expand(-1, n_patches, -1)  # [C, P, 3]
        t = torch.arange(n_patches, device=pos.device, dtype=pos.dtype) * t_scale
        p = torch.cat([xyz, t[None, :, None].expand(len(pos), -1, -1)], dim=-1)  # [C, P, 4]
        return self.norm(self.fourier(p) + self.mlp(p)) if self.pos == "reve" else self.mlp(p)


class MiniREVE(nn.Module):
    """REVE (El Ouahidi et al., 2025, https://arxiv.org/abs/2510.21585) at a ~1000x smaller width and depth.

    Same pipeline as REVE-Base (dim 512, depth 22, 8 heads): every channel is cut into 1 s patches with 0.1 s
    overlap, a linear layer embeds each patch, a 4D position encoding is added, bias-free pre-RMSNorm transformer
    blocks with GEGLU mix all C * P tokens, and a learned query pools them for the linear head (the "last"
    pooling the teachers were trained with).
    """

    pos_modes = ("none", "mlp", "reve")

    def __init__(
        self,
        n_classes: int = 4,
        dim: int = 32,
        depth: int = 5,
        heads: int = 4,
        mlp_ratio: float = 2.66,
        patch_size: int = 200,
        patch_overlap: int = 20,
        dropout: float = 0.1,  # on the pooled features only, as in REVE's classifier
        pos: str = "reve",
    ):
        super().__init__()
        assert pos in self.pos_modes, f"MiniREVE supports pos in {self.pos_modes}, got {pos!r}"
        self.patch_size, self.patch_step = patch_size, patch_size - patch_overlap
        self.patch_embed = nn.Linear(patch_size, dim)
        self.pos_encoding = PositionEncoding(dim, pos) if pos != "none" else None
        self.blocks = nn.ModuleList(
            nn.ModuleList([Attention(dim, heads), FeedForward(dim, int(dim * mlp_ratio))]) for _ in range(depth)
        )
        self.query = nn.Parameter(torch.randn(dim))
        self.head = nn.Sequential(RMSNorm(dim), nn.Dropout(dropout), nn.Linear(dim, n_classes))

    def encode(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokens after the transformer [B, C * P, D] and their pooling weights [B, C * P] (channel-major order)."""
        patches = x.unfold(-1, self.patch_size, self.patch_step)  # [B, C, P, patch_size]
        tokens = self.patch_embed(patches)  # [B, C, P, D]
        if self.pos_encoding is not None:
            tokens = tokens + self.pos_encoding(pos, patches.shape[2])
        tokens = tokens.flatten(1, 2)  # [B, C * P, D]
        for attention, feed_forward in self.blocks:
            tokens = tokens + attention(tokens)
            tokens = tokens + feed_forward(tokens)
        return tokens, (tokens @ self.query / tokens.shape[-1] ** 0.5).softmax(dim=1)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        tokens, weights = self.encode(x, pos)
        return self.head((weights[..., None] * tokens).sum(1))


# ---------------------------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------------------------

# Named by nominal size: the exact parameter count depends a little on the position mode.
# REVE-Base has 69M parameters, so "68k" is the 1000x smaller point; "4k" is the original EEGNet-8,2.
STUDENTS: dict[str, tuple[type[nn.Module], dict]] = {
    "eegnet-4k": (EEGNet, {"f1": 8, "d": 2}),
    "eegnet-17k": (EEGNet, {"f1": 16, "d": 4}),
    "eegnet-68k": (EEGNet, {"f1": 44, "d": 4}),
    # dim 10 / 22 / 32 hold exactly the Fourier frequency vectors with |k|_1 <= 1 / <= 2 / all of {0, 1}^4
    "reve-4k": (MiniREVE, {"dim": 10, "depth": 2, "heads": 2}),
    "reve-17k": (MiniREVE, {"dim": 22, "depth": 2, "heads": 2}),
    "reve-68k": (MiniREVE, {"dim": 32, "depth": 5, "heads": 4}),
}


def pos_modes(name: str) -> tuple[str, ...]:
    return STUDENTS[name][0].pos_modes


def build_student(name: str, pos: str = "none", *, n_times: int = 800, **kwargs) -> nn.Module:
    cls, config = STUDENTS[name]
    if cls is EEGNet:
        kwargs["n_times"] = n_times
    return cls(pos=pos, **config, **kwargs)


def load_student(run_dir: Path) -> nn.Module:
    """The student of a finished training run (`runs/<exp>/<run>/seed<s>/`) at its best checkpoint, in eval mode."""
    config = json.loads((run_dir / "config.json").read_text())
    model = build_student(config["model"], config["pos"], n_times=config.get("n_times", 800))
    model.load_state_dict(torch.load(run_dir / "model_best.pt", map_location="cpu"))
    return model.eval()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for name in STUDENTS:
        sizes = ", ".join(f"pos={pos}: {count_params(build_student(name, pos)):,}" for pos in pos_modes(name))
        print(f"{name:11} {sizes}")
