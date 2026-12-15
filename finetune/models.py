"""Self-contained PyTorch module definitions for all 12 Pleias-OCR v2.0.0 submodels.

Every module matches the shipped FP32 ONNX weights in `onnx/` to < 4e-5 max absolute error.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_SCRIPT = 5
NB_REL = 4096
N_CLASSES_REL = 25


# ---------------------------------------------------------------------------
# 1. Page & Line Orientation Classifiers (orient2_page, orient2_line)
# ---------------------------------------------------------------------------
class OrientCNN(nn.Module):
    def __init__(self, chs: list[int], nout: int, masked: bool = False):
        super().__init__()
        self.masked = masked
        layers: list[nn.Module] = []
        ci = 1
        for co in chs:
            layers += [
                nn.Conv2d(ci, co, 3, 2, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(),
                nn.Conv2d(co, co, 3, 1, 1, groups=co, bias=False), nn.BatchNorm2d(co), nn.ReLU(),
            ]
            ci = co
        self.f = nn.Sequential(*layers)
        self.h = nn.Linear(ci, nout)

    def forward(self, x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        y = self.f(x)
        if self.masked and w is not None:
            T = y.shape[-1]
            stride = 2 ** (len(self.f) // 6)
            lens = torch.clamp((w + stride - 1) // stride, min=1, max=T)
            m = (torch.arange(T, device=x.device)[None] < lens[:, None]).float()[:, None, None, :]
            pooled = (y * m).sum(dim=(2, 3)) / (m.sum(dim=(2, 3)) * y.shape[2]).clamp(min=1.0)
            return self.h(pooled).squeeze(-1)
        return self.h(y.mean(dim=(2, 3)))


# ---------------------------------------------------------------------------
# 2. Stride-2 Text-Line & Region Detector (DetFast m3_p2)
# ---------------------------------------------------------------------------
class IR3(nn.Module):
    def __init__(self, cin: int, cout: int, s: int, e: int = 2, k: int = 3):
        super().__init__()
        m = cin * e
        self.f = nn.Sequential(
            nn.Conv2d(cin, m, 1, bias=False), nn.BatchNorm2d(m), nn.Hardswish(),
            nn.Conv2d(m, m, k, s, k // 2, groups=m, bias=False), nn.BatchNorm2d(m), nn.Hardswish(),
            nn.Conv2d(m, cout, 1, bias=False), nn.BatchNorm2d(cout),
        )
        self.res = (s == 1 and cin == cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.f(x)
        return x + y if self.res else y


class DetFast(nn.Module):
    def __init__(self, variant: str = "m3_p2", nreg: int = 10):
        super().__init__()
        self.use_p2 = variant.endswith("_p2")
        if variant == "m3_p2":
            ch, d, nb = (24, 32, 56, 88, 112), 32, (2, 3, 3, 2)
        elif variant in ("s3", "s3_p2"):
            ch, d, nb = (16, 24, 40, 64, 80), 32, (2, 3, 3, 2)
        elif variant == "t3":
            ch, d, nb = (16, 24, 32, 48, 64), 32, (2, 2, 2, 2)
        else:
            raise ValueError(f"Unknown DetFast variant: {variant}")
        self.stem = nn.Sequential(nn.Conv2d(1, ch[0], 3, 2, 1, bias=False), nn.BatchNorm2d(ch[0]), nn.Hardswish())
        self.st = nn.ModuleList()
        for i in range(1, len(ch)):
            blocks = [IR3(ch[i - 1], ch[i], 2, e=2, k=3)]
            for _ in range(nb[i - 1] - 1):
                blocks.append(IR3(ch[i], ch[i], 1, e=2, k=3))
            self.st.append(nn.Sequential(*blocks))
        self.lat = nn.ModuleList(nn.Conv2d(c, d, 1) for c in ch[1:])
        dws_ps = lambda co: nn.Sequential(
            nn.Conv2d(d, d, 3, 1, 1, groups=d, bias=False), nn.BatchNorm2d(d), nn.Hardswish(),
            nn.Conv2d(d, d, 1, bias=False), nn.BatchNorm2d(d), nn.Hardswish(),
            nn.Conv2d(d, co * 4, 1), nn.PixelShuffle(2),
        )
        if self.use_p2:
            d2 = 24
            self.lat_p2 = nn.Conv2d(ch[0], d2, 1, bias=False)
            self.up_p2 = nn.Conv2d(d, d2, 1, bias=False)
            self.head = nn.Sequential(
                nn.Conv2d(d2, d2, 3, 1, 1, groups=d2, bias=False), nn.BatchNorm2d(d2), nn.Hardswish(),
                nn.Conv2d(d2, d2, 1, bias=False), nn.BatchNorm2d(d2), nn.Hardswish(),
                nn.Conv2d(d2, d2, 3, 1, 1, groups=d2, bias=False), nn.BatchNorm2d(d2), nn.Hardswish(),
                nn.Conv2d(d2, 3, 1),
            )
        else:
            self.head = dws_ps(3)
        self.reg = dws_ps(nreg) if nreg else None

    def forward(self, x: torch.Tensor):
        fs = [self.stem(x)]
        for st in self.st:
            fs.append(st(fs[-1]))
        y = self.lat[-1](fs[-1])
        for f, l in zip(reversed(fs[1:-1]), reversed(self.lat[:-1])):
            y = l(f) + F.interpolate(y, size=f.shape[-2:], mode="nearest")
        o = self.head(self.lat_p2(fs[0]) + F.interpolate(self.up_p2(y), size=fs[0].shape[-2:], mode="nearest")) if self.use_p2 else self.head(y)
        if self.reg is not None:
            return o[:, :1], F.softplus(o[:, 1:]) * 8.0, self.reg(y)
        return o[:, :1], F.softplus(o[:, 1:]) * 8.0


# ---------------------------------------------------------------------------
# 3. Unified Page-Level Router (RouteV2)
# ---------------------------------------------------------------------------
class RouteV2Enc(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        self.dim = dim
        ch = [1, 24, 48, 96, dim]
        self.convs = nn.ModuleList([nn.Conv2d(i, o, 3, padding=1, bias=False) for i, o in zip(ch, ch[1:])])
        self.bns = nn.ModuleList([nn.BatchNorm2d(o) for o in ch[1:]])
        self.proj = nn.Linear(dim * 2, dim)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
        h = F.avg_pool2d(x, 2)
        for conv, bn in zip(self.convs, self.bns):
            h = F.max_pool2d(F.relu(bn(conv(h)), inplace=True), 2)
        h = h.mean(dim=2)
        T = h.shape[-1]
        n = torch.div(widths, 32, rounding_mode="floor").clamp(min=1, max=T)
        m = (torch.arange(T, device=x.device)[None, :] < n[:, None]).to(h.dtype)[:, None, :]
        h_mean = (h * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        h_max = (h - (1.0 - m) * 1e4).max(dim=-1).values
        return self.ln(self.proj(torch.cat([h_mean, h_max], dim=-1)))


class _ExplicitMHA(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, drop: float = 0.0):
        super().__init__()
        self.dim, self.nh, self.hd = dim, n_heads, dim // n_heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.nh, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        w = self.drop(F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1))
        return self.out(torch.matmul(w, v).transpose(1, 2).reshape(B, L, C))


class _RoutePreLN(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, ffn: int = 256, drop: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = _ExplicitMHA(dim, n_heads=n_heads, drop=drop)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Dropout(drop), nn.Linear(ffn, dim), nn.Dropout(drop))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


class RouteV2Page(nn.Module):
    def __init__(self, dim: int = 128, n_heads: int = 4, n_layers: int = 2, geo_dim: int = 8):
        super().__init__()
        self.dim = dim
        self.geo = nn.Linear(geo_dim, dim)
        self.page_tok = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.blocks = nn.ModuleList([_RoutePreLN(dim, n_heads=n_heads, ffn=dim * 2) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(dim)
        self.head_script = nn.Linear(dim, N_SCRIPT)
        self.head_ink = nn.Linear(dim, 1)
        self.head_math = nn.Linear(dim, 1)
        self.head_hw_page = nn.Linear(dim, 1)

    def forward(self, emb: torch.Tensor, geo: torch.Tensor):
        x = (emb + self.geo(geo)).unsqueeze(0)
        z = torch.cat([self.page_tok, x], dim=1)
        for blk in self.blocks:
            z = blk(z)
        z = self.ln_out(z)
        zl = z[0, 1:]
        return self.head_script(zl), self.head_ink(zl)[:, 0], self.head_math(zl)[:, 0], self.head_hw_page(z[0, 0])


class RouteV2(nn.Module):
    def __init__(self, dim: int = 128, n_heads: int = 4, n_layers: int = 2, geo_dim: int = 8):
        super().__init__()
        self.enc = RouteV2Enc(dim=dim)
        self.page = RouteV2Page(dim=dim, n_heads=n_heads, n_layers=n_layers, geo_dim=geo_dim)


# ---------------------------------------------------------------------------
# 4. Printed Line Recognizers (RecFast: base, cjk, rtl, world)
# ---------------------------------------------------------------------------
class Conv1dBlock(nn.Module):
    def __init__(self, d: int = 192, k: int = 9, exp: int = 2, se_red: int = 4):
        super().__init__()
        m = d * exp
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.n = nn.BatchNorm1d(d)
        self.up = nn.Conv1d(d, m, 1)
        self.down = nn.Conv1d(m, d, 1)
        self.se = nn.Sequential(nn.Conv1d(m, m // se_red, 1), nn.ReLU(), nn.Conv1d(m // se_red, m, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.n(self.dw(x * mask))
        y = F.hardswish(self.up(y))
        s = (y * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1)
        return x + self.down(y * self.se(s))


class RecFast(nn.Module):
    def __init__(self, ncls: int, d: int = 192, nblocks: int = 10, stem: str = "ir1", emb_out: int = 192):
        super().__init__()
        self.d, self.nblocks, self.fstride, self.emb_out = d, nblocks, 4, emb_out
        if stem == "ir1":
            self.stem = nn.Sequential(
                nn.Conv2d(1, 48, (16, 4), (16, 4), bias=False), nn.BatchNorm2d(48), nn.Hardswish(),
                IR3(48, 48, 1, e=2, k=3),
            )
            cin = 48 * 4
        elif stem in ("band4", "band4dw"):
            self.stem = nn.Sequential(
                nn.Conv2d(1, 32, (16, 4), (16, 4), bias=False), nn.BatchNorm2d(32), nn.Hardswish(),
                nn.Conv2d(32, 32, 3, 1, 1, groups=32, bias=False), nn.BatchNorm2d(32), nn.Hardswish(),
            )
            cin = 32 * 4
        elif stem == "band2":
            self.stem = nn.Sequential(nn.Conv2d(1, 64, (32, 4), (32, 4), bias=False), nn.BatchNorm2d(64), nn.Hardswish())
            cin = 64 * 2
        else:
            raise ValueError(stem)
        self.proj = nn.Sequential(nn.Conv1d(cin, d, 1, bias=False), nn.BatchNorm1d(d), nn.Hardswish())
        self.blocks = nn.ModuleList([Conv1dBlock(d, k=9, exp=2, se_red=4) for _ in range(nblocks)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, ncls)
        self.ink = nn.Linear(d, 2)
        self.emb_proj = nn.Linear(d, emb_out) if emb_out != d else nn.Identity()

    def forward(self, x: torch.Tensor, widths: torch.Tensor):
        f = self.stem(x)
        B, C, H, T = f.shape
        f = self.proj(f.reshape(B, C * H, T))
        lens = torch.div(widths + 3, 4, rounding_mode="floor").clamp(max=T, min=1)
        m = (torch.arange(T, device=x.device)[None] < lens[:, None]).float()
        for b in self.blocks:
            f = b(f, m[:, None])
        f = self.norm(f.transpose(1, 2))
        emb = (f * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return self.head(f), lens, self.ink(emb), self.emb_proj(emb)


# ---------------------------------------------------------------------------
# 5. Handwriting Specialist (rec_hw_latin v11 d320) & LineNet v4
# ---------------------------------------------------------------------------
class _IR2d(nn.Module):
    def __init__(self, cin: int, cout: int, sh: int, exp: int = 2):
        super().__init__()
        m = cin * exp
        self.f = nn.Sequential(
            nn.Conv2d(cin, m, 1, bias=False), nn.BatchNorm2d(m), nn.Hardswish(),
            nn.Conv2d(m, m, 3, (sh, 1), 1, groups=m, bias=False), nn.BatchNorm2d(m), nn.Hardswish(),
            nn.Conv2d(m, cout, 1, bias=False), nn.BatchNorm2d(cout),
        )
        self.res = (sh == 1 and cin == cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.f(x)
        return x + y if self.res else y


class HWRecognizer(nn.Module):
    def __init__(self, ncls: int, d: int = 320, nblocks: int = 10, nattn: int = 2, heads: int = 8, H: int = 64, stem: str = "patch"):
        super().__init__()
        self.fstride = 4
        self.hout = 4
        self.stem = nn.Sequential(nn.Conv2d(1, 64, (16, 4), (16, 4), bias=False), nn.BatchNorm2d(64), nn.Hardswish())
        self.s2d = nn.Sequential(_IR2d(64, 64, 1), _IR2d(64, 64, 1))
        self.proj = nn.Conv1d(64 * 4, d, 1)
        self.blocks = nn.ModuleList([Conv1dBlock(d, k=9, exp=2, se_red=4) for _ in range(nblocks)])
        self.attn = nn.ModuleList([
            nn.TransformerEncoderLayer(d, heads, 2 * d, 0.0, batch_first=True, norm_first=True)
            for _ in range(nattn)
        ])
        self.norm = nn.LayerNorm(d)
        self.ctc = nn.Linear(d, ncls)
        self.ink = nn.Linear(d, 2)

    def forward(self, x: torch.Tensor, widths: torch.Tensor):
        f = self.s2d(self.stem(x))
        B, C, H, T = f.shape
        f = self.proj(f.reshape(B, C * H, T))
        lens = torch.div(widths + 3, 4, rounding_mode="floor").clamp(max=T, min=1)
        m = (torch.arange(T, device=x.device)[None] < lens[:, None]).float()
        for blk in self.blocks:
            f = blk(f, m[:, None])
        h = f.transpose(1, 2)
        pad = m < 0.5
        for ly in self.attn:
            h = ly(h, src_key_padding_mask=pad)
        h = self.norm(h)
        emb = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return self.ctc(h), lens, self.ink(emb), emb


class _DSBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 5, padding=2, groups=c, bias=False)
        self.n1 = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c, 2 * c, 1, bias=False)
        self.n2 = nn.BatchNorm2d(2 * c)
        self.pw2 = nn.Conv2d(2 * c, c, 1, bias=False)
        self.n3 = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.n3(self.pw2(F.gelu(self.n2(self.pw(self.n1(self.dw(x)))))))


class LineNet(nn.Module):
    def __init__(self, ch=(24, 32, 64, 96, 128), nb=(1, 2, 2, 3, 2), stride: int = 2, lat: int = 48):
        super().__init__()
        self.lvl = 0 if stride == 2 else 1
        self.enc = nn.ModuleList()
        ci = 1
        for c, n in zip(ch, nb):
            down = nn.Sequential(nn.Conv2d(ci, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.GELU())
            self.enc.append(nn.Sequential(down, *[_DSBlock(c) for _ in range(n)]))
            ci = c
        self.lat = nn.ModuleList([nn.Conv2d(c, lat, 1) for c in ch])
        self.dec = nn.ModuleList([nn.Sequential(_DSBlock(lat)) for _ in ch[:-1]])
        self.head = nn.Sequential(nn.Conv2d(lat, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fs = []
        for e in self.enc:
            x = e(x)
            fs.append(x)
        y = self.lat[-1](fs[-1])
        for i in range(len(fs) - 2, self.lvl - 1, -1):
            y = self.dec[i](F.interpolate(y, size=fs[i].shape[-2:], mode="bilinear", align_corners=False) + self.lat[i](fs[i]))
        y = self.head(y)
        if self.lvl:
            y = F.interpolate(y, size=fs[0].shape[-2:], mode="bilinear", align_corners=False)
        return y


# ---------------------------------------------------------------------------
# 6. Formula Reader (Math1D v2, H=96, KV-cache)
# ---------------------------------------------------------------------------
def _sincos_1d(max_t: int, d: int) -> torch.Tensor:
    pos = torch.arange(max_t, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(max_t, d, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Math1DV2(nn.Module):
    def __init__(self, nvoc: int = 2048, d: int = 192, blocks: int = 6, enc_layers: int = 2,
                 dec_layers: int = 3, heads: int = 8, ffn: int = 768, max_len: int = 320, H: int = 96, max_t: int = 512):
        super().__init__()
        self.d, self.heads, self.dec_layers = d, heads, dec_layers
        n_bands = H // 16  # H=96 -> 6 bands -> 384 channels
        self.s1 = nn.Sequential(nn.Conv2d(1, 32, 3, (2, 2), 1, bias=False), nn.BatchNorm2d(32), nn.Hardswish())
        self.s2 = nn.Sequential(nn.Conv2d(32, 64, 3, (2, 2), 1, bias=False), nn.BatchNorm2d(64), nn.Hardswish())
        self.s3 = nn.Sequential(nn.Conv2d(64, 96, 3, (1, 2), 1, bias=False), nn.BatchNorm2d(96), nn.Hardswish())
        self.r2d = nn.Sequential(
            nn.Conv2d(96, 96, 3, 1, 1, groups=96, bias=False), nn.BatchNorm2d(96), nn.Hardswish(),
            nn.Conv2d(96, 96, 1, bias=False), nn.BatchNorm2d(96),
        )
        self.bands = nn.Sequential(nn.Conv2d(96, 64, (4, 1), (4, 1), bias=False), nn.BatchNorm2d(64), nn.Hardswish())
        self.band_proj = nn.Sequential(nn.Conv1d(64 * n_bands, d, 1, bias=False), nn.BatchNorm1d(d), nn.Hardswish())
        self.blocks = nn.ModuleList([Conv1dBlock(d, k=9, exp=2, se_red=4) for _ in range(blocks)])
        self.register_buffer("enc_pe", _sincos_1d(max_t, d), persistent=False)
        self.enc = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, ffn, 0.0, batch_first=True, norm_first=True) for _ in range(enc_layers)])
        self.enc_norm = nn.LayerNorm(d)
        self.tok_emb = nn.Embedding(nvoc, d)
        self.pos_emb = nn.Embedding(max_len, d)
        self.dec = nn.ModuleList([nn.TransformerDecoderLayer(d, heads, ffn, 0.0, batch_first=True, norm_first=True) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, nvoc)

    def encode_kv(self, x: torch.Tensor, widths: torch.Tensor):
        f = self.s3(self.s2(self.s1(x)))
        f = F.hardswish(f + self.r2d(f))
        f = self.bands(f)
        B, C, Hb, T = f.shape
        f = self.band_proj(f.reshape(B, C * Hb, T))
        lens = torch.div(widths + 7, 8, rounding_mode="floor").clamp(max=T, min=1)
        valid = torch.arange(T, device=x.device)[None] < lens[:, None]
        vf = valid.float()
        for blk in self.blocks:
            f = blk(f, vf[:, None])
        f = f.transpose(1, 2) + self.enc_pe[:T].unsqueeze(0).to(f.dtype)
        pad_mask = ~valid
        for ly in self.enc:
            f = ly(f, src_key_padding_mask=pad_mask)
        mem = self.enc_norm(f)
        nh, hd = self.heads, self.d // self.heads
        ck_l, cv_l = [], []
        for ly in self.dec:
            w_kv = ly.multihead_attn.in_proj_weight[self.d:]
            b_kv = ly.multihead_attn.in_proj_bias[self.d:]
            kv = F.linear(mem, w_kv, b_kv).reshape(B, T, 2, nh, hd)
            ck_l.append(kv[:, :, 0].transpose(1, 2))
            cv_l.append(kv[:, :, 1].transpose(1, 2))
        cmask = pad_mask.float() * (-1e9)
        return torch.stack(ck_l, 0), torch.stack(cv_l, 0), cmask

    def decode_step(self, tok, pos_t, sk, sv, ck, cv, cmask):
        B = tok.shape[0]
        nh, hd = self.heads, self.d // self.heads
        scale = hd ** -0.5
        h = (self.tok_emb(tok) + self.pos_emb(pos_t)).unsqueeze(1)  # [B, 1, d]
        nsk, nsv = [], []
        for li, ly in enumerate(self.dec):
            u = ly.norm1(h)
            qkv = F.linear(u, ly.self_attn.in_proj_weight, ly.self_attn.in_proj_bias).reshape(B, 1, 3, nh, hd)
            q = qkv[:, :, 0].transpose(1, 2)
            k = torch.cat([sk[li], qkv[:, :, 1].transpose(1, 2)], dim=2)
            v = torch.cat([sv[li], qkv[:, :, 2].transpose(1, 2)], dim=2)
            nsk.append(k); nsv.append(v)
            att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
            ctx = torch.matmul(att, v).transpose(1, 2).reshape(B, 1, self.d)
            h = h + ly.self_attn.out_proj(ctx)

            u2 = ly.norm2(h)
            q2 = F.linear(u2, ly.multihead_attn.in_proj_weight[:self.d], ly.multihead_attn.in_proj_bias[:self.d])
            q2 = q2.reshape(B, 1, nh, hd).transpose(1, 2)
            att2 = torch.matmul(q2, ck[li].transpose(-2, -1)) * scale + cmask[:, None, None, :]
            att2 = torch.softmax(att2, dim=-1)
            ctx2 = torch.matmul(att2, cv[li]).transpose(1, 2).reshape(B, 1, self.d)
            h = h + ly.multihead_attn.out_proj(ctx2)

            h = h + ly.linear2(F.relu(ly.linear1(ly.norm3(h))))
        lg = self.head(self.dec_norm(h[:, 0]))
        return lg, torch.stack(nsk, 0), torch.stack(nsv, 0)


# ---------------------------------------------------------------------------
# 7. Relational Layout, Reading-Order & Table Transformer (RelV2Geo)
# ---------------------------------------------------------------------------
def _pair_geo_feats(f: torch.Tensor) -> torch.Tensor:
    x0, y0, x1, y1 = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    w = (x1 - x0).clamp(min=1e-4)
    h = (y1 - y0).clamp(min=1e-4)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx = cx[:, None, :] - cx[:, :, None]
    dy = cy[:, None, :] - cy[:, :, None]
    dx_l = x0[:, None, :] - x0[:, :, None]
    dx_r = x1[:, None, :] - x1[:, :, None]
    gap_x = x0[:, None, :] - x1[:, :, None]
    gap_y = y0[:, None, :] - y1[:, :, None]
    y_ov = (torch.minimum(y1[:, :, None], y1[:, None, :]) - torch.maximum(y0[:, :, None], y0[:, None, :])).clamp(min=0.0) / torch.minimum(h[:, :, None], h[:, None, :])
    x_ov = (torch.minimum(x1[:, :, None], x1[:, None, :]) - torch.maximum(x0[:, :, None], x0[:, None, :])).clamp(min=0.0) / torch.minimum(w[:, :, None], w[:, None, :])
    dy_h = (dy / h[:, :, None]).clamp(-10.0, 10.0) * 0.1
    gx_h = (gap_x / h[:, :, None]).clamp(-10.0, 10.0) * 0.1
    return torch.stack([dx, dy, dx_l, dx_r, gap_x, gap_y, y_ov, x_ov, dy_h, gx_h], dim=-1)


class RelV2Geo(nn.Module):
    def __init__(self, d: int = 192, layers: int = 6, heads: int = 6, nf: int = 34, emb_dim: int = 192):
        super().__init__()
        self.d, self.heads = d, heads
        self.f = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d))
        self.g = nn.EmbeddingBag(NB_REL, d, mode="mean")
        self.rec_proj = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, d))
        self.tf = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, F.gelu, batch_first=True, norm_first=True),
            layers, enable_nested_tensor=False,
        )
        self.ln = nn.LayerNorm(d)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.end, self.start = nn.Linear(d, 1), nn.Linear(d, 1)
        self.sa, self.sb = nn.Linear(d, d), nn.Linear(d, d)
        self.ca, self.cb = nn.Linear(d, d), nn.Linear(d, d)
        self.ra, self.rb = nn.Linear(d, d), nn.Linear(d, d)
        self.ka, self.kb = nn.Linear(d, d), nn.Linear(d, d)
        self.cls = nn.Linear(d, N_CLASSES_REL)
        self.ba, self.bb = nn.Linear(d, d), nn.Linear(d, d)
        self.cspan = nn.Linear(d, 3)
        self.rspan = nn.Linear(d, 2)
        self.pair_attn = nn.Sequential(nn.Linear(10, 48), nn.GELU(), nn.Linear(48, layers * heads))
        self.pair_out = nn.Sequential(nn.Linear(10, 48), nn.GELU(), nn.Linear(48, 6))

    def forward_single(self, f: torch.Tensor, ge: torch.Tensor, rec_emb: torch.Tensor, has_emb: torch.Tensor):
        B, N, _ = f.shape
        x = self.f(f) + ge + self.rec_proj(rec_emb) * has_emb.unsqueeze(-1)
        pg = _pair_geo_feats(f)
        ab = self.pair_attn(pg).permute(0, 3, 1, 2)
        hd = self.d // self.heads
        ascale = hd ** -0.5
        for li, ly in enumerate(self.tf.layers):
            h = ly.norm1(x)
            qkv = F.linear(h, ly.self_attn.in_proj_weight, ly.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, N, self.heads, hd).transpose(1, 2)
            k = k.view(B, N, self.heads, hd).transpose(1, 2)
            v = v.view(B, N, self.heads, hd).transpose(1, 2)
            att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * ascale + ab[:, li * self.heads:(li + 1) * self.heads], dim=-1)
            ctx = torch.matmul(att, v).transpose(1, 2).reshape(B, N, self.d)
            x = x + ly.self_attn.out_proj(ctx)
            x = x + ly.linear2(F.gelu(ly.linear1(ly.norm2(x))))
        x = self.ln(x)
        sc = self.d ** -0.5
        po = self.pair_out(pg)
        succ = torch.cat([self.q(x) @ self.k(x).transpose(1, 2) * sc + po[..., 0], self.end(x)], -1)
        same = self.sa(x) @ self.sb(x).transpose(1, 2) * sc + po[..., 1]
        cell = self.ca(x) @ self.cb(x).transpose(1, 2) * sc + po[..., 2]
        row = self.ra(x) @ self.rb(x).transpose(1, 2) * sc + po[..., 3]
        col = self.ka(x) @ self.kb(x).transpose(1, 2) * sc + po[..., 4]
        ba_x, bb_x = self.ba(x), self.bb(x)
        p_bf = po[..., 5]
        before = (ba_x @ bb_x.transpose(1, 2) - bb_x @ ba_x.transpose(1, 2)) * sc + (p_bf - p_bf.transpose(1, 2))
        return succ, self.start(x)[..., 0], same, cell, self.cls(x), row, col, before, self.cspan(x), self.rspan(x)
