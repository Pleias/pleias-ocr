"""Character n-gram language models for CTC decoding, one per language, trained on our own synthetic texts only (the
LLM fill pools and newspaper plans the renders were made from; never eval text).

  build:  python model/charlm.py build --fills out/fill_bk7k out/fill_books_x --news out/news_q3 --out lm/v1 [--order 6]
  use:    lms = load_lms("lm/v1"); lang = pick_lang(lms, greedy_texts); text = beam_decode(logp, lms[lang], alpha, beta)

Model: Witten-Bell interpolation over orders 1..N on case-kept NFC text. v1 folded glyphs (long s -> s, r rotunda -> r,
superscript e -> umlaut); --keep-glyphs (the joint-model convention, PC 02/11: ſ is output as ſ) keeps them and only
decomposes ligatures and drops soft hyphens. --pool NAME builds one model over all languages (one LM per script group).
Decoding: CTC prefix beam search, score = log P_ctc + alpha log P_lm + beta |y|.
"""
from __future__ import annotations

import argparse, collections, glob, json, math, os, pickle, re, sys, unicodedata
from pathlib import Path

import numpy as np

FOLD = {"ſ": "s", "ꝛ": "r", "­": "", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "æ": "æ"}
KEEP = {"­": "", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "ſt", "ﬆ": "st"}
GLYPHS = [False]                                            # set by the loaded models: keep ſ, ꝛ, superscript e
LANG3 = {"fr": "fra", "en": "eng", "de": "deu", "la": "lat", "nl": "nld", "it": "ita", "es": "spa", "sv": "swe",
         "cs": "ces", "fi": "fin", "pl": "pol", "da": "dan", "pt": "por", "ger": "deu", "fre": "fra", "eng": "eng"}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    if GLYPHS[0]:
        return re.sub(r"\s+", " ", "".join(KEEP.get(c, c) for c in s))
    s = "".join(FOLD.get(c, c) for c in s)
    s = re.sub("([aouAOU])ͤ", lambda m: {"a": "ä", "o": "ö", "u": "ü", "A": "Ä", "O": "Ö", "U": "Ü"}[m.group(1)], s)
    return re.sub(r"\s+", " ", s)


class CharLM:
    def __init__(self, order=6, glyphs=False):
        self.n, self.glyphs = order, glyphs
        self.c = [collections.defaultdict(collections.Counter) for _ in range(order)]   # c[k][ctx of len k][char]
        self.V = 1

    def fit(self, texts):
        for t in texts:
            t = " " * (self.n - 1) + fold(t)
            for i in range(self.n - 1, len(t)):
                ch = t[i]
                for k in range(self.n):
                    self.c[k][t[i - k:i]][ch] += 1
        self.finish()

    def finish(self, prune=1):
        top = self.c[-1]                                    # singletons at the top order cost memory, add little
        for ctx in list(top):
            cc = top[ctx]
            for ch in [ch for ch, v in cc.items() if v <= prune]:
                del cc[ch]
            if not cc:
                del top[ctx]
        self.V = len(self.c[0][""]) + 1
        self.tot = [{ctx: (sum(cc.values()), len(cc)) for ctx, cc in ck.items()} for ck in self.c]
        self.cache = {}

    def logp(self, ctx: str, ch: str) -> float:
        ctx = ctx[-(self.n - 1):] if self.n > 1 else ""
        key = (ctx, ch)
        v = self.cache.get(key)
        if v is None:
            p = 1.0 / self.V
            for k in range(0, len(ctx) + 1):                # interpolate upwards: order k uses the last k chars
                cx = ctx[len(ctx) - k:]
                tt = self.tot[k].get(cx)
                if not tt:
                    break
                n, t = tt
                p = (self.c[k][cx].get(ch, 0) + t * p) / (n + t)
            v = math.log(p)
            if len(self.cache) < 2_000_000:
                self.cache[key] = v
        return v

    def score(self, text: str) -> float:
        """Mean log-prob per character (language identification)."""
        t = fold(text)
        if not t:
            return -99.0
        ctx, s = " " * (self.n - 1), 0.0
        for ch in t:
            s += self.logp(ctx, ch); ctx = (ctx + ch)[-(self.n - 1):]
        return s / len(t)

    def __getstate__(self):
        return {"n": self.n, "c": [{k: dict(v) for k, v in ck.items()} for ck in self.c], "V": self.V, "glyphs": self.glyphs}

    def __setstate__(self, d):
        self.n, self.V, self.glyphs = d["n"], d["V"], d.get("glyphs", False)
        self.c = [{k: v for k, v in ck.items()} for ck in d["c"]]
        self.tot = [{ctx: (sum(cc.values()), len(cc)) for ctx, cc in ck.items()} for ck in self.c]
        self.cache = {}


def load_lms(d, min_bytes=4e6) -> dict:
    """Languages with enough synthetic text only (pickle size as proxy): thin models win language picks on garbage."""
    lms = {Path(f).stem: pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{d}/*.pkl")) if os.path.getsize(f) >= min_bytes}
    GLYPHS[0] = any(m.glyphs for m in lms.values())
    return lms


def pick_lang(lms: dict, texts: list[str]) -> str:
    t = " ".join(texts)[:4000]
    return max(lms, key=lambda k: lms[k].score(t))


def _lse(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def beam_decode(lp: np.ndarray, chars: list[str], lm: CharLM, alpha=0.5, beta=0.5, bw=8, cut=-6.0) -> str:
    """lp: [T, V] log-probs (0 blank, 1 unknown, i >= 2 -> chars[i - 2]). CTC prefix beam search with a char LM.
    Only symbols above exp(cut) at a frame are expanded; most frames carry one candidate, so beams stay small."""
    NEG = -math.inf
    beams = {"": (0.0, NEG, 0.0)}                           # prefix -> (log p ending in blank, in non-blank, lm part)
    ctxpad = " " * (lm.n - 1)
    for t in range(lp.shape[0]):
        row = lp[t]
        cand = [int(i) for i in np.nonzero(row > cut)[0] if i > 1]
        pbl = float(row[0])
        nb = {}
        def add(p, pb, pn, lmv):
            o = nb.get(p)
            nb[p] = (pb, pn, lmv) if o is None else (_lse(o[0], pb), _lse(o[1], pn), lmv)
        for pre, (pb, pn, lmv) in beams.items():
            tot = _lse(pb, pn)
            add(pre, tot + pbl, NEG, lmv)                   # blank
            last = pre[-1] if pre else None
            if last is not None:
                li = VOC.get(last)
                if li is not None:
                    add(pre, NEG, pn + float(row[li]), lmv)  # the last symbol held
            for i in cand:
                ch = chars[i - 2]
                q = float(row[i])
                new = pre + ch
                ctx = fold(ctxpad + pre)[-(lm.n - 1):]
                fc = fold(ch)
                l = sum(lm.logp((ctx + fc[:j])[-(lm.n - 1):], fc[j]) for j in range(len(fc))) if fc else 0.0
                lnew = lmv + alpha * l + beta
                if ch == last:
                    add(new, NEG, pb + q, lnew)             # a repeat needs a blank in between
                else:
                    add(new, NEG, tot + q, lnew)
        beams = dict(sorted(nb.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]) + kv[1][2], reverse=True)[:bw])
    best = max(beams.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]) + kv[1][2])
    return best[0]


VOC = {}


def set_chars(chars):
    VOC.clear(); VOC.update({c: i + 2 for i, c in enumerate(chars)})


def iter_strings(o, skip=("id", "kind", "synopsis", "prompt", "model", "skel_id", "role", "size", "chars", "t")):
    if isinstance(o, str):
        yield o
    elif isinstance(o, list):
        for x in o:
            yield from iter_strings(x, skip)
    elif isinstance(o, dict):
        for k, v in o.items():
            if k not in skip:
                yield from iter_strings(v, skip)


NONBASE = re.compile("[\u0590-\u08ff\u0e00-\u0eff\u1100-\u11ff\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")
MATH = [re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]", re.S), re.compile(r"\$[^$\n]{1,300}\$|\\\(.*?\\\)", re.S),
        re.compile(r"\\[A-Za-z]+\*?|[{}]")]                   # text commands: the argument stays


def base_script(t: str, frac=0.02) -> bool:
    """base group = Latin incl. historic, Greek, Cyrillic, IPA, Devanagari, symbols; no CJK / Hangul / RTL / Thai."""
    return len(NONBASE.findall(t)) <= frac * len(t)


def strip_math(t: str) -> str:
    for r in MATH:
        t = r.sub(" ", t)
    return re.sub(r"[ \t]+", " ", t)


def jsonl_texts(files, cap, skip=("id", "type", "layout", "level", "kind", "style", "role")):
    """Answer pools of the other sessions: one {"id", "raw": <json string>} per line; markup stripped."""
    out, n = [], 0
    for f in files:
        for line in open(f, encoding="utf-8"):
            if n > cap:
                return out
            try:
                o = json.loads(line); r = o.get("raw", o)
                r = json.loads(r) if isinstance(r, str) else r
            except Exception:
                continue
            for s in iter_strings(r, skip):
                s = strip_math(s).strip()
                if len(s) > 20:
                    out.append(s); n += len(s)
    return out


def corpus(fills, news, cap):
    by = collections.defaultdict(list); n = collections.Counter()
    for d in fills:
        for f in glob.glob(f"{d}/*.json"):
            try:
                j = json.load(open(f))
            except Exception:
                continue
            m = re.search(r"language (\w+)", j.get("prompt") or "")
            lang = LANG3.get(m.group(1), m.group(1)) if m else None
            if not lang or n[lang] > cap:
                continue
            for s in iter_strings(j.get("texts")):
                if len(s) > 20:
                    by[lang].append(s); n[lang] += len(s)
    for d in news:
        for f in glob.glob(f"{d}/*.json"):
            try:
                j = json.load(open(f))
            except Exception:
                continue
            lang = LANG3.get((j.get("theta") or {}).get("lang", "")[:3], LANG3.get((j.get("theta") or {}).get("lang", "")[:2]))
            if not lang or n[lang] > cap:
                continue
            for s in iter_strings(j.get("plan")):
                if len(s) > 20:
                    by[lang].append(s); n[lang] += len(s)
    return by, n


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--fills", nargs="*", default=[])
    ap.add_argument("--news", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--cap", type=float, default=12e6, help="characters per language")
    ap.add_argument("--min", type=float, default=3e5, help="skip languages with less text")
    ap.add_argument("--keep-glyphs", action="store_true", help="no ſ/ꝛ/superscript-e folds (joint-model convention)")
    ap.add_argument("--pool", default="", help="one model over all languages, saved as NAME.pkl")
    ap.add_argument("--jsonl", nargs="*", default=[], help="other sessions' answer pools ({id, raw} lines), added to --pool")
    ap.add_argument("--jsonl-cap", type=float, default=40e6, help="characters per --jsonl group (comma-joined globs count as one)")
    ap.add_argument("--script", default="", help="base: keep only base-group strings (drops CJK, RTL, Thai...)")
    a = ap.parse_args()
    GLYPHS[0] = a.keep_glyphs
    os.makedirs(a.out, exist_ok=True)
    by, n = corpus(a.fills, a.news, a.cap)
    print({k: v for k, v in sorted(n.items(), key=lambda kv: -kv[1])}, flush=True)
    if a.pool:
        texts = [t for lang in by if n[lang] >= a.min for t in by[lang]]
        for grp in a.jsonl:                                 # one group = comma-separated globs sharing a cap
            fs = sorted(f for g in grp.split(",") for f in glob.glob(g))
            add = jsonl_texts(fs, a.jsonl_cap); texts += add
            print(grp, len(fs), "files", sum(map(len, add)), "chars", flush=True)
        if a.script == "base":
            k = len(texts); texts = [t for t in texts if base_script(t)]
            print("base script filter kept", len(texts), "of", k, "strings", flush=True)
        by = {a.pool: texts}; n[a.pool] = sum(map(len, texts))
        print(a.pool, n[a.pool], "chars", flush=True)
    for lang, texts in by.items():
        if n[lang] < a.min:
            continue
        import charlm as _self                         # pickled as charlm.CharLM, not __main__.CharLM
        _self.GLYPHS[0] = a.keep_glyphs
        lm = _self.CharLM(a.order, a.keep_glyphs); lm.fit(texts)
        pickle.dump(lm, open(f"{a.out}/{lang}.pkl", "wb"), protocol=4)
        print(lang, n[lang], "chars", sum(len(x) for x in lm.c[-1].values()), "top-order entries", flush=True)


if __name__ == "__main__":
    main()
