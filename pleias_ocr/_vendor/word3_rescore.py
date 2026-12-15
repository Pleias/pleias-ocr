"""Zero-neural-param statistical Word 1/2/3-gram + fast pure-Python blank-skipping CTC prefix beam search."""
from __future__ import annotations

import heapq
import math
import pickle
import re
import numpy as np

WORD_RE = re.compile(r"[A-Za-z0-9\x27&]+|[^\sA-Za-z0-9\x27&]")
WORD_RE_UNI = re.compile(r"[^\W_]+|[\x27\u2019]|[^\s\w]", re.UNICODE)


def tok_words(s: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(s)]


def tok_words_unicode(s: str) -> list[str]:
    return [w.lower() for w in WORD_RE_UNI.findall(s)]


class Word3LM:
    def __init__(self, u_logp, b_logp, t_logp, unk_lp, lambdas=(0.55, 0.30, 0.15), unicode_words=False):
        self.u = u_logp
        self.b = b_logp
        self.t = t_logp
        self.unk = unk_lp
        self.l3, self.l2, self.l1 = lambdas
        self.unicode_words = unicode_words

    def tokenize(self, text: str) -> list[str]:
        if getattr(self, "unicode_words", False):
            return tok_words_unicode(text)
        return tok_words(text)

    def score_line(self, text: str, prev_words=()) -> float:
        ws = self.tokenize(text)
        if not ws:
            return -50.0
        ctx = list(prev_words[-2:])
        while len(ctx) < 2:
            ctx.insert(0, "<s>")
        tot = 0.0
        u, b, t, unk = self.u, self.b, self.t, self.unk
        l3, l2, l1 = self.l3, self.l2, self.l1
        w1, w2 = ctx[-2], ctx[-1]
        for w in ws:
            lp1 = u.get(w, unk - 0.8 * len(w))
            lp2 = b.get((w2, w))
            lp3 = t.get((w1, w2, w))
            p = l1 * math.exp(lp1)
            if lp2 is not None:
                p += l2 * math.exp(lp2)
            else:
                p += l2 * 0.25 * math.exp(lp1)
            if lp3 is not None:
                p += l3 * math.exp(lp3)
            elif lp2 is not None:
                p += l3 * 0.5 * math.exp(lp2)
            else:
                p += l3 * 0.15 * math.exp(lp1)
            tot += math.log(max(p, 1e-12))
            w1, w2 = w2, w
        return tot


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Word3LM":
            return Word3LM
        return super().find_class(module, name)


def load_word3(pkl_path: str) -> Word3LM:
    with open(pkl_path, "rb") as f:
        return _CompatUnpickler(f).load()


def _lse(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def beam_decode_nbest_fast(lp, chars, lm, alpha=0.5, beta=1.5, bw=16, cutoff=-6.0, fold_fn=None, top_k=6):
    """Optimized pure-Python CTC prefix beam search with blank-frame collapsing and top-k pruning."""
    NEG = -math.inf
    if fold_fn is None:
        fold_fn = lambda s: s
    nm1 = lm.n - 1
    ctx0 = " " * nm1
    fc_map = [fold_fn(c) for c in chars]
    logp_fn = lm.logp
    lp_cache = {}

    def get_lm_delta(ctx, fc):
        if not fc:
            return 0.0, ctx
        key = (ctx, fc)
        v = lp_cache.get(key)
        if v is not None:
            return v
        if len(fc) == 1:
            d = logp_fn(ctx, fc)
            nctx = (ctx + fc)[-nm1:]
        else:
            d = 0.0
            c = ctx
            for ch in fc:
                d += logp_fn(c, ch)
                c = (c + ch)[-nm1:]
            nctx = c
        lp_cache[key] = (d, nctx)
        return d, nctx

    beams = {"": (0.0, NEG, 0.0, ctx0, -1)}
    T_steps, V = lp.shape
    lse = _lse
    nonblank = lp[:, 2:]
    has_tok = (nonblank > cutoff).any(axis=1)
    b0_arr = lp[:, 0]

    for t in range(T_steps):
        b0 = float(b0_arr[t])
        if not has_tok[t]:
            for pre, (pb, pnb, lmv, ctx, lci) in beams.items():
                tot = lse(pb, pnb)
                beams[pre] = (tot + b0, NEG, lmv, ctx, lci)
            continue

        row = lp[t]
        idxs = np.nonzero(nonblank[t] > cutoff)[0]
        if len(idxs) > top_k:
            part = np.argpartition(nonblank[t, idxs], -top_k)[-top_k:]
            idxs = idxs[part]
        top_list = [(int(i) + 2, chars[int(i)], fc_map[int(i)], float(row[int(i) + 2])) for i in idxs]

        nb = {}
        for pre, (pb, pnb, lmv, ctx, lci) in beams.items():
            tot = lse(pb, pnb)
            pb_new = tot + b0
            o = nb.get(pre)
            if o is None:
                nb[pre] = [pb_new, NEG, lmv, ctx, lci]
            else:
                o[0] = lse(o[0], pb_new)
            if lci >= 2 and lci < V and pnb != NEG:
                r_lp = float(row[lci])
                if r_lp > cutoff - 2.0:
                    nb[pre][1] = lse(nb[pre][1], pnb + r_lp)
            for ci, ch, fc, q in top_list:
                new = pre + ch
                add_pnb = (pb + q) if (ci == lci) else (tot + q)
                if add_pnb == NEG:
                    continue
                o2 = nb.get(new)
                if o2 is None:
                    d_lm, nctx = get_lm_delta(ctx, fc)
                    nb[new] = [NEG, add_pnb, lmv + alpha * d_lm + beta, nctx, ci]
                else:
                    o2[1] = lse(o2[1], add_pnb)

        if len(nb) > bw:
            top_items = heapq.nlargest(bw, nb.items(), key=lambda kv: lse(kv[1][0], kv[1][1]) + kv[1][2])
            beams = {k: tuple(v) for k, v in top_items}
        else:
            beams = {k: tuple(v) for k, v in nb.items()}

    ranked = sorted(beams.items(), key=lambda kv: lse(kv[1][0], kv[1][1]) + kv[1][2], reverse=True)
    out = []
    seen = set()
    for pre, (pb, pnb, lmv, ctx, lci) in ranked:
        s = pre.strip()
        if s and s not in seen:
            seen.add(s)
            out.append((s, lse(pb, pnb)))
    return out
