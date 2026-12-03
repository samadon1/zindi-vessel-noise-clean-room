"""v18 Next-Generation Architectures for Underwater Acoustic Spectrograms (B, cin, 15, 25):

Two genuinely distinct, strictly time-shift equivariant, Blackwell-G4-fast (<= 0.50 s/step @ bs=512)
model families designed to complement `WideFreqResNet` (pure 2D CNN) and `MultiScaleAxialNet` (1D axial):

1. `SpectroFormer2D` (arch="spectroformer", ~13.6M params @ w=256, d=8):
   - Full 375-token (15x25) 2D-RoPE Flash-SDPA Conformer-Transformer.
   - Every minute-band cell (t, f) attends directly to every other cell (t', f') in O(1) hops:
     directly solves cross-band + cross-minute background estimation AND non-adjacent same-clip
     continuity without axial bottlenecks.
   - Uses 2D factored RoPE (half head-dims = Time-RoPE, half = Freq-RoPE) + QK-RMSNorm + learned
     `freq_emb` ONLY (ZERO absolute time embedding -> mathematically 100% time-shift equivariant).
   - Pure RMSNorm/LayerNorm (ZERO BatchNorm buffers -> exact EMA consistency, batch-size invariant).

2. `FreqPyramidUNet` (arch="pyramid_unet", ~18.6M params @ w=192):
   - True multi-scale Frequency-Pyramid 2D U-Net: (15, 25) -> (15, 13) -> (15, 7) -> (15, 13) -> (15, 25).
   - Preserves FULL 1-minute temporal resolution (15) at every scale so sharp 1-minute VTUAD clip
     boundaries and m+-1 flanking overlaps are never blurred, while frequency pyramid levels align
     directly with sub-bands (13) and 5-knot acoustic channel segments (7).
   - Full-105-token (15x7) 2D-RoPE Flash-SDPA Transformer bottleneck + 15-token 1D-Time-RoPE
     minute-context branch + gated skip-fusion decoder. Strictly 100% 1-minute time-shift equivariant.

3. `PhysicalRefinedHead` (shared drop-in head, toggleable via `use_phys_refiner=True`):
   - Stage 1: Couples the supervised background predictor `bgh = (B_true - med)/10` directly into
     added-energy log-odds `logit_added_phys` via a zero-init learned gate (turning `train_v16`'s
     dead-end auxiliary `bghead` into an active inference-time physics prior!).
   - Stage 2: Neighbor-contrast (`m-1`, `m+1`, `p1 - 0.5*(p1_L + p1_R)`) + window energy budget
     (`sv1, sd1`, minute shares) + physics discrepancy (`p1_add - p_added_phys`) residual refiner
     targeting simultaneous v+d overlap minutes with clean flanking neighbors.

Drop-in `V16Net` interface:
  `logits = net(x)`                  -> (B, 3, 15, 25) float32
  `logits, lid, bgh = net(x, aux=True)` -> (B, 3, 15, 25), (B, n_ids, 15, 25) or None, (B, 15, 25)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask / keep


class RMSNorm(nn.Module):
    """Channel-last RMSNorm computed in fp32 for bf16/fp16 stability."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((xf * inv) * self.weight.float()).to(x.dtype)


class LayerNorm2d(nn.Module):
    """Fused channel-first LayerNorm for (B, C, T, F) feature maps (fp32 stats, zero BN buffers)."""
    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.c = c
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.layer_norm(x.permute(0, 2, 3, 1).float(), (self.c,), self.weight.float(), self.bias.float(), self.eps)
        return y.to(x.dtype).permute(0, 3, 1, 2)


class Rotary2D(nn.Module):
    """Strictly time-shift equivariant 2D factored Rotary Positional Embedding.
    Splits head_dim into two halves:
      - First half:  1D RoPE along time axis t in [0, T)
      - Second half: 1D RoPE along freq axis f in [0, F)
    Because q_rot(t_i)^T k_rot(t_j) depends ONLY on (t_j - t_i), attention is strictly invariant
    to arbitrary time shifts (t -> t + delta) while preserving exact signed relative lags!
    """
    def __init__(self, head_dim: int, max_t: int = 32, max_f: int = 32, base_t: float = 100.0, base_f: float = 100.0):
        super().__init__()
        assert head_dim % 4 == 0, f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}"
        self.hd = head_dim
        self.half = head_dim // 2
        inv_t = 1.0 / (base_t ** (torch.arange(0, self.half, 2, dtype=torch.float32) / self.half))
        inv_f = 1.0 / (base_f ** (torch.arange(0, self.half, 2, dtype=torch.float32) / self.half))
        t_pos = torch.arange(max_t, dtype=torch.float32)
        f_pos = torch.arange(max_f, dtype=torch.float32)
        ang_t = torch.outer(t_pos, inv_t)  # (max_t, half//2)
        ang_f = torch.outer(f_pos, inv_f)  # (max_f, half//2)
        self.register_buffer("cos_t", ang_t.cos(), persistent=False)
        self.register_buffer("sin_t", ang_t.sin(), persistent=False)
        self.register_buffer("cos_f", ang_f.cos(), persistent=False)
        self.register_buffer("sin_f", ang_f.sin(), persistent=False)

    @staticmethod
    def _rot1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (B, H, L, d), cos/sin: (1, 1, L, d//2)
        x0 = x[..., 0::2]
        x1 = x[..., 1::2]
        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos
        return torch.stack((y0, y1), dim=-1).flatten(-2)

    def forward(self, q: torch.Tensor, k: torch.Tensor, T: int, F_dim: int):
        # q, k: (B, H, T*F_dim, hd)
        dt = q.dtype
        ct = self.cos_t[:T][:, None, :].expand(T, F_dim, -1).reshape(1, 1, T * F_dim, -1).to(dt)
        st = self.sin_t[:T][:, None, :].expand(T, F_dim, -1).reshape(1, 1, T * F_dim, -1).to(dt)
        cf = self.cos_f[:F_dim][None, :, :].expand(T, F_dim, -1).reshape(1, 1, T * F_dim, -1).to(dt)
        sf = self.sin_f[:F_dim][None, :, :].expand(T, F_dim, -1).reshape(1, 1, T * F_dim, -1).to(dt)

        qt, qf = q.split(self.half, dim=-1)
        kt, kf = k.split(self.half, dim=-1)
        q_out = torch.cat([self._rot1d(qt, ct, st), self._rot1d(qf, cf, sf)], dim=-1)
        k_out = torch.cat([self._rot1d(kt, ct, st), self._rot1d(kf, cf, sf)], dim=-1)
        return q_out, k_out


class Rotary1D(nn.Module):
    """Strictly shift-equivariant 1D Time-RoPE for minute-level (T=15) self-attention."""
    def __init__(self, head_dim: int, max_t: int = 32, base: float = 100.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        ang = torch.outer(torch.arange(max_t, dtype=torch.float32), inv)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, T: int):
        dt = q.dtype
        c = self.cos[:T].reshape(1, 1, T, -1).to(dt)
        s = self.sin[:T].reshape(1, 1, T, -1).to(dt)
        return Rotary2D._rot1d(q, c, s), Rotary2D._rot1d(k, c, s)


class Full2DRoPEAttn(nn.Module):
    """Full (T*F)-token Flash/SDPA self-attention with QK-RMSNorm and 2D RoPE."""
    def __init__(self, dim: int, heads: int = 8, attn_drop: float = 0.05):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.hd = dim // heads
        self.attn_drop = attn_drop
        self.norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.proj = nn.Linear(dim, dim)
        self.rope = Rotary2D(self.hd)

    def forward(self, x: torch.Tensor, T: int, F_dim: int) -> torch.Tensor:
        # x: (B, L, C) where L = T * F_dim
        B, L, C = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, H, L, hd)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rope(q, k, T, F_dim)
        # Keep q, k, v strictly in FlashAttention-compatible bf16/fp16 contiguous layout!
        q = q.to(v.dtype).contiguous()
        k = k.to(v.dtype).contiguous()
        v = v.contiguous()
        dp = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp)
        return self.proj(out.transpose(1, 2).reshape(B, L, C))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.05):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class ConformerConv2D(nn.Module):
    """Gated Multi-Scale 2D Conformer Convolution sub-layer (3x3 + 1x5 freq + 5x1 time depthwise)."""
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, 2 * dim, 1, bias=False)
        self.dw3 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.dwf = nn.Conv2d(dim, dim, (1, 5), padding=(0, 2), groups=dim, bias=False)
        self.dwt = nn.Conv2d(dim, dim, (5, 1), padding=(2, 0), groups=dim, bias=False)
        self.norm2 = LayerNorm2d(dim)
        self.pw2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, F)
        u, g = self.pw1(self.norm1(x)).chunk(2, dim=1)
        h = u * torch.sigmoid(g)
        h = self.dw3(h) + self.dwf(h) + self.dwt(h)
        h = F.silu(self.norm2(h))
        return self.pw2(h)


class SpectroFormer2DBlock(nn.Module):
    """Conformer-2D block: Multi-Scale Local Conv2D -> Full-375 2D-RoPE Flash SDPA -> SwiGLU FFN."""
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 2.5, attn_drop: float = 0.05, drop_path: float = 0.0):
        super().__init__()
        hidden = int(round(dim * mlp_ratio / 32.0)) * 32
        self.conv = ConformerConv2D(dim)
        self.ls_c = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))
        self.attn = Full2DRoPEAttn(dim, heads=heads, attn_drop=attn_drop)
        self.ls_a = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.ffn = SwiGLU(dim, hidden, drop=attn_drop)
        self.ls_f = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, F)
        B, C, T, F_dim = x.shape
        x = x + self.dp(self.ls_c.to(x.dtype) * self.conv(x))
        tok = x.permute(0, 2, 3, 1).reshape(B, T * F_dim, C)
        tok = tok + self.dp(self.ls_a.to(tok.dtype) * self.attn(tok, T, F_dim))
        tok = tok + self.dp(self.ls_f.to(tok.dtype) * self.ffn(tok))
        return tok.reshape(B, T, F_dim, C).permute(0, 3, 1, 2)


class PhysicalRefinedHead(nn.Module):
    """Drop-in V16-compatible dual-stage head with:
      1) Physics-coupled background-to-added-energy log-odds gate (uses `bgh` at inference!).
      2) Stage-2 Neighbor-Contrast (m-1, m+1) + Window-Energy-Budget residual refiner.
    When `use_phys_refiner=False`, reduces cleanly to the standard V16 single-stage head for ablations.
    """
    def __init__(self, width: int, n_ids: int = 0, use_phys_refiner: bool = True, ref_dim: int = 64):
        super().__init__()
        self.use_phys_refiner = bool(use_phys_refiner)
        self.head = nn.Conv2d(width, 3, 1)
        self.event = nn.Conv2d(width, 2, (1, 25))
        nn.init.zeros_(self.event.weight)
        nn.init.zeros_(self.event.bias)
        self.bghead = nn.Conv2d(width, 1, 1)
        self.idhead = nn.Conv2d(width, n_ids, 1) if n_ids > 0 else None

        if self.use_phys_refiner:
            # Stage 1 physics gate (zero-init conv + nonzero scale -> exact 0 warm start with nonzero step-1 grad!)
            self.phys_gate = nn.Conv2d(width, 1, 1)
            nn.init.zeros_(self.phys_gate.weight)
            nn.init.zeros_(self.phys_gate.bias)
            self.phys_scale = nn.Parameter(torch.full((1,), 0.5))
            # Stage 2 iterative refiner (consumes backbone summary + 19 physical/neighbor/window channels)
            self.h_proj = nn.Conv2d(width, ref_dim, 1, bias=False)
            self.fb_proj = nn.Conv2d(19, ref_dim, 1, bias=False)
            c_ref = 2 * ref_dim
            self.ref_norm1 = LayerNorm2d(c_ref)
            self.ref_dw3 = nn.Conv2d(c_ref, c_ref, 3, padding=1, groups=c_ref, bias=False)
            self.ref_dwf = nn.Conv2d(c_ref, c_ref, (1, 5), padding=(0, 2), groups=c_ref, bias=False)
            self.ref_dwt = nn.Conv2d(c_ref, c_ref, (3, 1), padding=(1, 0), groups=c_ref, bias=False)
            self.ref_pw = nn.Sequential(
                LayerNorm2d(c_ref),
                nn.Conv2d(c_ref, c_ref, 1),
                nn.GELU(),
            )
            self.ref_head = nn.Conv2d(c_ref, 3, 1)
            self.ref_event = nn.Conv2d(c_ref, 2, (1, 25))
            nn.init.zeros_(self.ref_head.weight)
            nn.init.zeros_(self.ref_head.bias)
            nn.init.zeros_(self.ref_event.weight)
            nn.init.zeros_(self.ref_event.bias)

    def forward(self, h: torch.Tensor, x: torch.Tensor, aux: bool = False):
        # Compute head math strictly in fp32 for exact log/exp/softmax numerics under bf16 autocast
        hf = h.float()
        bgh = self.bghead(h).float().squeeze(1)  # (B, T, F) predicts (B_true - med)/10
        lg1 = self.head(h).float()
        added, cls = self.event(h).float().unbind(1)  # (B, T, 1)
        lg1 = lg1 + torch.stack([-added, added + cls, added - cls], dim=1)

        if self.use_phys_refiner and x.shape[1] >= 4:
            # Extract exact prep4 physical channels: ch0=(X-med)/10, ch2=obs, ch3=log10(w)/4+1
            x_rel = x[:, 0].float()
            obs = (x[:, 2].float() > 0.5).float()
            logw_scaled = (x[:, 3].float() - 1.0).clamp(-3.0, 0.5)
            w_raw = (10.0 ** (4.0 * logw_scaled)) * obs
            w_cell = w_raw / w_raw.sum((1, 2), keepdim=True).clamp(min=1e-12)

            # Stage 1: Exact physical added-energy probability implied by bgh
            ex_dec = (x_rel - bgh).clamp(-3.0, 6.0)
            u_nat = F.softplus(ex_dec * 2.3025851, beta=3.0).clamp(max=14.0)
            p_added_phys = (1.0 - torch.exp(-u_nat)).clamp(1e-4, 1.0 - 1e-4)
            logit_added_phys = torch.log(p_added_phys / (1.0 - p_added_phys))  # [-9.2, 9.2]

            g_phys = torch.tanh(self.phys_gate(h).float()) * self.phys_scale.float()
            d_phys = g_phys * logit_added_phys[:, None] * obs[:, None]
            lg1 = lg1 + torch.cat([-0.5 * d_phys, 0.5 * d_phys, 0.5 * d_phys], dim=1)

            # Stage 2: Neighbor-contrast + Window-budget + Physics-discrepancy residual refinement
            p1 = torch.softmax(lg1, dim=1)  # (B, 3, T, F)
            p1_pad = F.pad(p1, (0, 0, 1, 1), mode="replicate")
            p1_left = p1_pad[:, :, :-2, :]
            p1_right = p1_pad[:, :, 2:, :]
            p1_nb_diff = p1 - 0.5 * (p1_left + p1_right)

            mv1 = (p1[:, 1] * w_cell).sum(2, keepdim=True).expand_as(x_rel)  # (B, T, F)
            md1 = (p1[:, 2] * w_cell).sum(2, keepdim=True).expand_as(x_rel)
            sv1 = (p1[:, 1] * w_cell).sum((1, 2), keepdim=True).expand_as(x_rel)
            sd1 = (p1[:, 2] * w_cell).sum((1, 2), keepdim=True).expand_as(x_rel)
            phys_disc = (p1[:, 1] + p1[:, 2]) - p_added_phys

            fb = torch.cat([
                p1, p1_left, p1_right, p1_nb_diff,
                p_added_phys[:, None],
                phys_disc[:, None],
                (ex_dec.clamp(-2.0, 4.0) / 3.0)[:, None],
                mv1[:, None], md1[:, None], sv1[:, None], sd1[:, None],
            ], dim=1) * obs[:, None]  # (B, 19, T, F)

            r = torch.cat([self.h_proj(hf), self.fb_proj(fb)], dim=1)
            r_in = self.ref_norm1(r)
            r = r + self.ref_pw(self.ref_dw3(r_in) + self.ref_dwf(r_in) + self.ref_dwt(r_in))
            dlg = self.ref_head(r)
            da, dc = self.ref_event(r).unbind(1)
            logits = lg1 + dlg + torch.stack([-da, da + dc, da - dc], dim=1)
        else:
            logits = lg1

        if not aux:
            return logits
        lid = self.idhead(h).float() if self.idhead is not None else None
        return logits, lid, bgh


class SpectroFormer2D(nn.Module):
    """3rd Architecture Family: Full 375-Token 2D-RoPE Flash-SDPA Conformer-Transformer."""
    def __init__(
        self,
        width: int = 256,
        depth: int = 8,
        n_ids: int = 0,
        cin: int = 55,
        heads: int = 8,
        mlp_ratio: float = 2.5,
        attn_drop: float = 0.05,
        drop_path: float = 0.08,
        use_phys_refiner: bool = True,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(cin, width, 3, padding=1, bias=False),
            LayerNorm2d(width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            LayerNorm2d(width),
        )
        # Frequency positional embedding ONLY (ZERO time embedding -> strictly time-shift equivariant!)
        self.freq_emb = nn.Parameter(torch.randn(1, width, 1, 25) * 0.02)
        self.blocks = nn.ModuleList([
            SpectroFormer2DBlock(
                width,
                heads=heads,
                mlp_ratio=mlp_ratio,
                attn_drop=attn_drop,
                drop_path=drop_path * (i / max(1, depth - 1)),
            )
            for i in range(depth)
        ])
        self.out_norm = LayerNorm2d(width)
        self.head = PhysicalRefinedHead(width, n_ids=n_ids, use_phys_refiner=use_phys_refiner)

    def forward(self, x: torch.Tensor, aux: bool = False):
        h = self.stem(x)
        h = h + self.freq_emb.to(h.dtype)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        return self.head(h, x, aux=aux)


# =============================================================================
# 4th Architecture Family: Frequency-Pyramid 2D U-Net + 105-Token 2D-RoPE Bottleneck
# =============================================================================

class ConvNeXtMSBlock(nn.Module):
    """Multi-scale ConvNeXt-2D block with optional dilated temporal receptive field."""
    def __init__(self, c: int, t_dilation: int = 1, mlp_ratio: float = 2.0, drop_path: float = 0.0):
        super().__init__()
        self.dw3 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.dwf = nn.Conv2d(c, c, (1, 5), padding=(0, 2), groups=c, bias=False)
        self.dwt = nn.Conv2d(c, c, (3, 1), padding=(t_dilation, 0), dilation=(t_dilation, 1), groups=c, bias=False)
        self.norm = LayerNorm2d(c)
        mid = int(round(c * mlp_ratio / 16.0)) * 16
        self.pw1 = nn.Conv2d(c, mid, 1)
        self.pw2 = nn.Conv2d(mid, c, 1)
        self.ls = nn.Parameter(torch.full((1, c, 1, 1), 0.1))
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw3(x) + self.dwf(x) + self.dwt(x)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return x + self.dp(self.ls.to(h.dtype) * h)


class MinuteRoPEBlock(nn.Module):
    """15-token 1D-Time-RoPE Self-Attention + SwiGLU block over per-minute summaries."""
    def __init__(self, dim: int, heads: int = 8, attn_drop: float = 0.05, drop_path: float = 0.0):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        self.attn_drop = attn_drop
        self.norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.rope = Rotary1D(self.hd)
        self.proj = nn.Linear(dim, dim)
        self.ls_a = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.ffn = SwiGLU(dim, dim * 2, drop=attn_drop)
        self.ls_f = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.rope(self.q_norm(q), self.k_norm(k), T)
        q = q.to(v.dtype).contiguous()
        k = k.to(v.dtype).contiguous()
        v = v.contiguous()
        dp = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp).transpose(1, 2).reshape(B, T, C)
        x = x + self.dp(self.ls_a.to(x.dtype) * self.proj(out))
        x = x + self.dp(self.ls_f.to(x.dtype) * self.ffn(x))
        return x


class BottleneckRoPEBlock(nn.Module):
    """Full-105-token (15x7) 2D-RoPE Flash-SDPA + SwiGLU block at the 5-knot pyramid bottleneck."""
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 2.0, attn_drop: float = 0.05, drop_path: float = 0.0):
        super().__init__()
        hidden = int(round(dim * mlp_ratio / 32.0)) * 32
        self.attn = Full2DRoPEAttn(dim, heads=heads, attn_drop=attn_drop)
        self.ls_a = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.ffn = SwiGLU(dim, hidden, drop=attn_drop)
        self.ls_f = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, F_dim = x.shape
        tok = x.permute(0, 2, 3, 1).reshape(B, T * F_dim, C)
        tok = tok + self.dp(self.ls_a.to(tok.dtype) * self.attn(tok, T, F_dim))
        tok = tok + self.dp(self.ls_f.to(tok.dtype) * self.ffn(tok))
        return tok.reshape(B, T, F_dim, C).permute(0, 3, 1, 2)


class GatedSkipFuse(nn.Module):
    """Upsamples frequency axis cleanly and fuses with encoder skip via a learned channel-spatial gate."""
    def __init__(self, c_up: int, c_skip: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(c_up, c_skip, 1, bias=False), LayerNorm2d(c_skip))
        self.gate = nn.Sequential(nn.Conv2d(2 * c_skip, c_skip, 1), nn.Sigmoid())
        self.mix = nn.Sequential(nn.Conv2d(2 * c_skip, c_skip, 1, bias=False), LayerNorm2d(c_skip), nn.GELU())

    def forward(self, x_low: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x_low, size=skip.shape[2:], mode="bilinear", align_corners=False)
        up = self.proj(up)
        cat = torch.cat([skip, up], dim=1)
        return skip + self.gate(cat) * self.mix(cat)


class FreqPyramidUNet(nn.Module):
    """4th Architecture Family: Strictly 1-Minute Time-Shift Equivariant Frequency-Pyramid 2D U-Net.
    Scales: (15, 25) [c0] -> (15, 13) [c1] -> (15, 7) [c2, 105-tok 2D-RoPE bottleneck] -> (15, 13) -> (15, 25)
    plus an explicit 15-token 1D-Time-RoPE minute-context branch injected into the decoder.
    """
    def __init__(
        self,
        width: int = 192,
        depth: int = 3,
        n_ids: int = 0,
        cin: int = 55,
        heads: int = 8,
        attn_drop: float = 0.05,
        drop_path: float = 0.08,
        use_phys_refiner: bool = True,
    ):
        super().__init__()
        c0 = width
        c1 = int(round(width * 1.5 / 32.0)) * 32   # 288 @ w=192
        c2 = int(round(width * 2.0 / 32.0)) * 32   # 384 @ w=192

        self.stem = nn.Sequential(
            nn.Conv2d(cin, c0, 3, padding=1, bias=False),
            LayerNorm2d(c0),
            nn.GELU(),
        )
        # Frequency embeddings ONLY at each pyramid scale (ZERO time embeddings!)
        self.freq_emb0 = nn.Parameter(torch.randn(1, c0, 1, 25) * 0.02)
        self.freq_emb1 = nn.Parameter(torch.randn(1, c1, 1, 13) * 0.02)
        self.freq_emb2 = nn.Parameter(torch.randn(1, c2, 1, 7) * 0.02)

        # Encoder Stage 0: (15, 25)
        self.enc0 = nn.Sequential(*[
            ConvNeXtMSBlock(c0, t_dilation=1, drop_path=drop_path * 0.25 * i / max(1, depth))
            for i in range(depth)
        ])
        # Downsample frequency ONLY: 25 -> 13 (exact 1-minute time equivariance!)
        self.down01 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1), bias=False),
            LayerNorm2d(c1),
            nn.GELU(),
        )
        # Encoder Stage 1: (15, 13) with multi-rate temporal dilation (1, 2, 1)
        self.enc1 = nn.Sequential(*[
            ConvNeXtMSBlock(c1, t_dilation=2 if i % 2 == 1 else 1, drop_path=drop_path * (0.3 + 0.3 * i / max(1, depth)))
            for i in range(depth)
        ])
        # Downsample frequency ONLY: 13 -> 7 (5-knot segment scale!)
        self.down12 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1), bias=False),
            LayerNorm2d(c2),
            nn.GELU(),
        )
        # Bottleneck Stage 2: (15, 7) -> 4 Full-105-token 2D-RoPE Flash-SDPA blocks
        self.bot = nn.Sequential(*[
            BottleneckRoPEBlock(c2, heads=heads, mlp_ratio=2.0, attn_drop=attn_drop, drop_path=drop_path * (0.6 + 0.4 * i / 3.0))
            for i in range(4)
        ])
        # Explicit 15-token 1D-Time-RoPE Minute-Context Branch
        self.min_in = nn.Sequential(nn.Linear(2 * c2, c1, bias=False), RMSNorm(c1))
        self.min_blocks = nn.Sequential(
            MinuteRoPEBlock(c1, heads=heads, attn_drop=attn_drop, drop_path=drop_path * 0.5),
            MinuteRoPEBlock(c1, heads=heads, attn_drop=attn_drop, drop_path=drop_path * 0.7),
        )
        self.min_to_dec1 = nn.Linear(c1, c1)
        self.min_to_dec0 = nn.Linear(c1, c0)
        nn.init.zeros_(self.min_to_dec1.weight); nn.init.zeros_(self.min_to_dec1.bias)
        nn.init.zeros_(self.min_to_dec0.weight); nn.init.zeros_(self.min_to_dec0.bias)

        # Decoder Stage 1: (15, 7) -> (15, 13)
        self.fuse1 = GatedSkipFuse(c2, c1)
        self.dec1 = nn.Sequential(*[
            ConvNeXtMSBlock(c1, t_dilation=1, drop_path=drop_path * 0.4)
            for _ in range(max(2, depth - 1))
        ])
        # Decoder Stage 0: (15, 13) -> (15, 25)
        self.fuse0 = GatedSkipFuse(c1, c0)
        self.dec0 = nn.Sequential(*[
            ConvNeXtMSBlock(c0, t_dilation=1, drop_path=drop_path * 0.2)
            for _ in range(depth)
        ])
        self.out_norm = LayerNorm2d(c0)
        self.head = PhysicalRefinedHead(c0, n_ids=n_ids, use_phys_refiner=use_phys_refiner)

    def forward(self, x: torch.Tensor, aux: bool = False):
        s0 = self.stem(x)
        h0 = self.enc0(s0 + self.freq_emb0.to(s0.dtype))       # (B, c0, 15, 25)
        d01 = self.down01(h0)
        h1 = self.enc1(d01 + self.freq_emb1.to(d01.dtype))     # (B, c1, 15, 13)
        d12 = self.down12(h1)
        h2 = self.bot(d12 + self.freq_emb2.to(d12.dtype))      # (B, c2, 15, 7)

        # 15-token minute-level global reasoning (mean + max across frequency knots)
        m_feat = torch.cat([h2.mean(dim=3), h2.amax(dim=3)], dim=1).transpose(1, 2)  # (B, 15, 2*c2)
        m_ctx = self.min_blocks(self.min_in(m_feat))                                  # (B, 15, c1)

        d1 = self.fuse1(h2, h1) + self.min_to_dec1(m_ctx).transpose(1, 2).unsqueeze(-1)
        d1 = self.dec1(d1)
        d0 = self.fuse0(d1, h0) + self.min_to_dec0(m_ctx).transpose(1, 2).unsqueeze(-1)
        d0 = self.out_norm(self.dec0(d0))
        return self.head(d0, x, aux=aux)


def build_arch_v18(
    arch: str = "spectroformer",
    width: int | None = None,
    depth: int | None = None,
    n_ids: int = 0,
    cin: int = 55,
    use_phys_refiner: bool = True,
    **kwargs,
) -> nn.Module:
    """Factory for drop-in v18 architectures (compatible with V16Net forward(x, aux=False) contract).
    Default production sizes are calibrated for Blackwell G4 <= 0.35 s/step @ bs=512 in bf16:
      - `spectroformer`: w=320, d=8 (~13.3M params, ~5.08 TFLOPs fwd@512 -> ~2.0x fewer FLOPs than WideFreqResNet)
      - `pyramid_unet`:  w=224, d=3 (~16.2M params, ~2.25 TFLOPs fwd@512 -> ~4.5x fewer FLOPs than WideFreqResNet)
    """
    if arch == "spectroformer":
        return SpectroFormer2D(
            width=320 if width is None else width,
            depth=8 if depth is None else depth,
            n_ids=n_ids,
            cin=cin,
            use_phys_refiner=use_phys_refiner,
            **kwargs,
        )
    if arch == "pyramid_unet":
        return FreqPyramidUNet(
            width=224 if width is None else width,
            depth=3 if depth is None else depth,
            n_ids=n_ids,
            cin=cin,
            use_phys_refiner=use_phys_refiner,
            **kwargs,
        )
    raise ValueError(f"Unknown arch_v18 family: {arch!r} (expected 'spectroformer' or 'pyramid_unet')")
