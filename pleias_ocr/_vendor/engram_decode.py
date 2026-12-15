"""engram_decode (08/12): Zero-Rule Multilingual Engram Decoder (Formulation B+).

Architecture (ZERO router rules, ZERO thresholds, ZERO stopword lists):
  1. Continuous Bayesian Page Posterior over K per-language Word3LM tables plus
     an uninformative Null Prior P_0 (pure CTC / no lexical boost):
         w_k proportional to pi_k * exp(beta * sum_m log P_k(y_m))
     - Monolingual pages drive w_{L*} -> 1.0 smoothly.
     - Bilingual/code-switched pages naturally split mass across active languages.
     - Uncovered languages, pure-number tables, or 1-word stamps smoothly place
       mass on P_0 (w_null -> 1.0), scaling beam & word weights continuously by
       w_active = 1 - w_null with zero hard cutoffs.
  2. Un-diluted Per-Language Char6 Beam Search (Formulation B+, LRU-cached):
     - On a monolingual page, proposes N-best CTC candidates with the single
       un-diluted Char6[L*] (zero K-way dilution, matching per-language Oracle!).
     - On a bilingual/mixed page, uses an exact convex log-mixture MixtureCharLM
       over the active languages (w_k >= 1e-3).
     - Falls back to pool_char6.pkl automatically if a pack has no char6/ dir.
  3. N-best candidates are rescored with the exact Bayesian log-mixture of
     Word3LMs + active Char6 + CTC log-likelihood, cross-line conditioned on
     the previous line's last 2 words.
"""
from __future__ import annotations

import collections
import json
import math
import os
import pickle
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from . import charlm as CLM
from .word3_rescore import Word3LM, load_word3, beam_decode_nbest_fast


class _CharLMUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "CharLM":
            return CLM.CharLM
        return super().find_class(module, name)


def _load_char6(path: str):
    with open(path, "rb") as f:
        return _CharLMUnpickler(f).load()

# Apostrophe-preserving Unicode word tokenizer: keeps Hunt's, don't, l'homme, d'un intact!
WORD_RE_ENGRAM = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\s\w]", re.UNICODE)


def tok_engram(s: str) -> List[str]:
    return [w.lower() for w in WORD_RE_ENGRAM.findall(s)]


def _score_word3_tokens(wm: Word3LM, ws: Sequence[str], prev_words: Sequence[str] = ()) -> float:
    if not ws:
        return -50.0
    ctx = list(prev_words[-2:])
    while len(ctx) < 2:
        ctx.insert(0, "<s>")
    tot = 0.0
    u, b, t, unk = wm.u, wm.b, wm.t, wm.unk
    l3, l2, l1 = wm.l3, wm.l2, wm.l1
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


class _MixtureCharLM:
    """Exact convex log-mixture of 2+ per-language CharLM tables for bilingual pages."""

    def __init__(self, weighted_lms: Sequence[Tuple[float, object]]):
        z = sum(w for w, _ in weighted_lms)
        self.items = [(math.log(w / z), lm) for w, lm in weighted_lms if w > 0]
        self.n = weighted_lms[0][1].n
        self.glyphs = any(bool(getattr(lm, "glyphs", False)) for _, lm in weighted_lms)

    def logp(self, ctx: str, ch: str) -> float:
        terms = [lw + lm.logp(ctx, ch) for lw, lm in self.items]
        m = max(terms)
        return m + math.log(sum(math.exp(max(t - m, -60.0)) for t in terms))


class EngramDecoder:
    """Zero-Rule Formulation B+ Multilingual Engram Decoder."""

    def __init__(
        self,
        word3_by_lang: Dict[str, Word3LM],
        char6_dir: Optional[str] = None,
        pool_c6=None,
        lru_max: int = 6,
        beta: float = 0.25,
        pi_null: float = 0.10,
        null_unk: float = -12.5,
        wc: float = 0.25,
        ww: float = 0.35,
        wl: float = 1.5,
        a6: float = 0.5,
        b6: float = 1.5,
        top_k: int = 6,
    ):
        self.word3 = dict(word3_by_lang)
        self.lang_keys = sorted(self.word3.keys())
        self.char6_dir = char6_dir
        self.pool_c6 = pool_c6
        self.lru_max = int(lru_max)
        self._c6_cache: "collections.OrderedDict[str, object]" = collections.OrderedDict()
        self.beta = float(beta)
        self.pi_null = float(pi_null)
        self.null_unk = float(null_unk)
        self.wc = float(wc)
        self.ww = float(ww)
        self.wl = float(wl)
        self.a6 = float(a6)
        self.b6 = float(b6)
        self.top_k = int(top_k)

    @classmethod
    def load(cls, pack_dir: str, lru_max: int = 6) -> "EngramDecoder":
        man_path = os.path.join(pack_dir, "manifest.json")
        meta = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else {}
        hp = meta.get("hyperparams", {})
        c6_dir = os.path.join(pack_dir, "char6")
        if not os.path.isdir(c6_dir):
            c6_dir = None
        c6_pool_path = os.path.join(pack_dir, "pool_char6.pkl")
        pool_c6 = None
        if c6_dir is None and os.path.exists(c6_pool_path):
            pool_c6 = _load_char6(c6_pool_path)
        w3_dir = os.path.join(pack_dir, "word3")
        word3_by_lang = {}
        for fn in sorted(os.listdir(w3_dir)):
            if not fn.endswith(".pkl"):
                continue
            lg = fn[:-4]
            word3_by_lang[lg] = load_word3(os.path.join(w3_dir, fn))
        return cls(
            word3_by_lang=word3_by_lang,
            char6_dir=c6_dir,
            pool_c6=pool_c6,
            lru_max=lru_max,
            beta=hp.get("beta", 0.25),
            pi_null=hp.get("pi_null", 0.10),
            null_unk=hp.get("null_unk", -12.5),
            wc=hp.get("wc", 0.25),
            ww=hp.get("ww", 0.35),
            wl=hp.get("wl", 1.5),
            a6=hp.get("a6", 0.5),
            b6=hp.get("b6", 1.5),
            top_k=hp.get("top_k", 6),
        )

    def _get_char6(self, lg: str):
        if lg in self._c6_cache:
            self._c6_cache.move_to_end(lg)
            return self._c6_cache[lg]
        if self.char6_dir is not None:
            p = os.path.join(self.char6_dir, f"{lg}.pkl")
            if os.path.exists(p):
                lm = _load_char6(p)
                self._c6_cache[lg] = lm
                while len(self._c6_cache) > self.lru_max:
                    self._c6_cache.popitem(last=False)
                return lm
        return self.pool_c6

    def _active_char6(self, weights: Dict[str, float]):
        if self.char6_dir is None:
            return self.pool_c6
        active = [(w, lg) for lg, w in weights.items() if lg != "__null__" and w >= 1e-3]
        if not active:
            return self.pool_c6
        active.sort(reverse=True)
        if len(active) == 1:
            return self._get_char6(active[0][1])
        lms = []
        for w, lg in active[:3]:
            lm = self._get_char6(lg)
            if lm is not None:
                lms.append((w, lm))
        if not lms:
            return self.pool_c6
        if len(lms) == 1:
            return lms[0][1]
        return _MixtureCharLM(lms)

    def _score_null_tokens(self, ws: Sequence[str]) -> float:
        if not ws:
            return -50.0
        nu = self.null_unk
        return sum(nu - 0.8 * len(w) for w in ws)

    def compute_page_posterior(self, greedy_lines: Sequence[str]) -> Dict[str, float]:
        """Continuous Bayesian posterior over K languages + __null__ (0 rules, 0 cutoffs)."""
        tok_lines = [tok_engram(t) for t in greedy_lines if t]
        tok_lines = [ws for ws in tok_lines if ws]
        if not tok_lines or not self.lang_keys:
            return {"__null__": 1.0}

        beta = self.beta
        null_ll = sum(self._score_null_tokens(ws) for ws in tok_lines)
        scores = {"__null__": math.log(max(self.pi_null, 1e-9)) + beta * null_ll}

        pi_k = (1.0 - self.pi_null) / len(self.lang_keys)
        log_pi_k = math.log(max(pi_k, 1e-9))
        for lg in self.lang_keys:
            wm = self.word3[lg]
            ll = 0.0
            pw: Tuple[str, ...] = ()
            for ws in tok_lines:
                ll += _score_word3_tokens(wm, ws, pw)
                pw = tuple(ws[-2:])
            scores[lg] = log_pi_k + beta * ll

        m = max(scores.values())
        exps = {k: math.exp(max(v - m, -60.0)) for k, v in scores.items()}
        z = sum(exps.values())
        return {k: v / z for k, v in exps.items()}

    def _score_mixture_tokens(
        self,
        ws: Sequence[str],
        active_weights: Sequence[Tuple[str, float]],
        prev_words: Sequence[str] = (),
    ) -> float:
        terms = []
        for k, w in active_weights:
            sc = self._score_null_tokens(ws) if k == "__null__" else _score_word3_tokens(self.word3[k], ws, prev_words)
            terms.append(math.log(w) + sc)
        if not terms:
            return self._score_null_tokens(ws)
        m = max(terms)
        return m + math.log(sum(math.exp(max(t - m, -60.0)) for t in terms))

    def prepare_chars(self, chars: Sequence[str], weights: Optional[Dict[str, float]] = None) -> None:
        CLM.set_chars(list(chars))
        c6 = self._active_char6(weights) if weights is not None else self.pool_c6
        if c6 is not None:
            CLM.GLYPHS[0] = c6.glyphs

    def decode_line(
        self,
        lp,
        greedy_text: str,
        chars: Sequence[str],
        weights: Dict[str, float],
        prev_words: Tuple[str, ...] = (),
        bw: int = 16,
        active_c6=None,
    ) -> Tuple[str, Tuple[str, ...]]:
        """Decode one line under a precomputed page posterior."""
        w_active = 1.0 - weights.get("__null__", 0.0)
        if w_active < 1e-3 or len(lp) == 0:
            ws = tok_engram(greedy_text)
            return greedy_text, tuple(ws[-2:]) if ws else prev_words

        c6 = active_c6 if active_c6 is not None else self._active_char6(weights)
        if c6 is None:
            ws = tok_engram(greedy_text)
            return greedy_text, tuple(ws[-2:]) if ws else prev_words
        CLM.GLYPHS[0] = c6.glyphs

        active_weights = [(k, w) for k, w in weights.items() if w >= 1e-4]
        nb = beam_decode_nbest_fast(
            lp,
            chars,
            c6,
            self.a6 * w_active,
            self.b6 * w_active,
            bw,
            -6.0,
            fold_fn=CLM.fold,
            top_k=self.top_k,
        )
        if not nb:
            ws = tok_engram(greedy_text)
            return greedy_text, tuple(ws[-2:]) if ws else prev_words

        nm1 = c6.n - 1
        ctxpad = " " * nm1
        wc = self.wc * w_active
        ww = self.ww * w_active
        wl = self.wl * w_active
        best_s = nb[0][0]
        best_sc = -1e18
        for text, ctc_lp in nb:
            ft = CLM.fold(text)
            cs = sum(c6.logp((ctxpad + ft)[j : j + nm1], ft[j]) for j in range(len(ft)))
            ws_cand = tok_engram(text)
            w3s = self._score_mixture_tokens(ws_cand, active_weights, prev_words)
            sc = ctc_lp + wc * cs + ww * w3s + wl * len(text)
            if sc > best_sc:
                best_sc = sc
                best_s = text
        ws = tok_engram(best_s)
        return best_s or greedy_text, tuple(ws[-2:]) if ws else prev_words

    def decode_page(
        self,
        lps: Sequence,
        greedy_lines: Sequence[str],
        chars: Sequence[str],
        bw: int = 16,
    ) -> Tuple[List[str], Dict[str, float]]:
        """Full zero-rule Formulation B+ page decode."""
        weights = self.compute_page_posterior(greedy_lines)
        c6 = self._active_char6(weights)
        CLM.set_chars(list(chars))
        if c6 is not None:
            CLM.GLYPHS[0] = c6.glyphs
        preds: List[str] = []
        pw: Tuple[str, ...] = ()
        for lp, gtxt in zip(lps, greedy_lines):
            s, pw = self.decode_line(lp, gtxt, chars, weights, prev_words=pw, bw=bw, active_c6=c6)
            preds.append(s)
        return preds, weights
