"""Does the prune rule matter? This project's rule vs naive "least frequent" pruning.

    python src/prune_baselines.py

Csaki et al. (2023) freed slots by dropping the *least frequent* tokens of
the base vocabulary. This project frees a slot only if (1) the token is never
produced on English, Python code or Thai, and (2) no kept token is built from
it (the merge-dependency rule in retrofit.prune_order). This script holds
everything else fixed - the same base (Mistral-7B), the same added Thai
tokens and merges (the cached Week 4 merges), the same budgets - and changes
only which entries are removed:

  ours            retrofit.py's rule, English + code protected (K <= 2,483)
  ours (EN only)  same rule, English protected only (K <= 4,339)
  least used      lowest usage on the same English + code + Thai corpora
                  first, ties highest id first; no dependency rule
  last ids        highest id first (the rarest BPE merges, no corpus at all);
                  no dependency rule

The naive rules keep only what any working tokenizer needs: special, byte-
fallback and base-byte tokens, and every token the new Thai merges use.

Measured on held-out text only: English Wikipedia after the prune corpus,
OPUS-100 English, Python from codeparrot-clean-valid, the Thai evaluation
slice, and Korean / Russian / Chinese / Japanese Wikipedia. Also counted:
"orphans", kept tokens that can no longer be produced because a part they are
built from was removed (the vocabulary still holds them, the tokenizer can
never emit them - the same failure as Qwen2.5's 1,578 dead Thai rows).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from corpora import CACHE, load_parallel, load_thai_domain  # noqa: E402
from retrofit import (ENGLISH_PRUNE_DOCS, CODE_PRUNE_DOCS, BPE_CHAR_CAP, _protected,  # noqa: E402
                      build, load_bpe, prune_order, usage_counts)

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
DOMAINS = ["wikipedia", "news", "social"]
BUDGETS = [2483, 3219, 4339]
ENGLISH_EVAL_SKIP, ENGLISH_EVAL_DOCS = 8000, 4000
BOOT = 1000


def counts(tk, texts: list[str]) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 256):
        out += [len(e.ids) for e in tk.encode_batch(texts[i:i + 256], add_special_tokens=False)]
    return np.array(out, dtype=np.int64)


def ids_identical(a, b, texts: list[str]) -> float:
    same = 0
    for i in range(0, len(texts), 256):
        ea = a.encode_batch(texts[i:i + 256], add_special_tokens=False)
        eb = b.encode_batch(texts[i:i + 256], add_special_tokens=False)
        same += sum(x.ids == y.ids for x, y in zip(ea, eb))
    return same / len(texts)


def boot_ci(num: np.ndarray, den: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(num), size=(BOOT, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return float(np.percentile(r, 2.5) - 1), float(np.percentile(r, 97.5) - 1)


def reachable(tk, bpe) -> set[str]:
    """Multi-symbol tokens this tokenizer's BPE model produces as one piece
    when given exactly their own string."""
    model = tk.model
    return {t for t, i in bpe.vocab.items()
            if len(t) >= 2 and not _protected(bpe, t, i) and len(model.tokenize(t)) == 1}


def orphans(tk, bpe, pruned: set[str], base_reachable: set[str]) -> int:
    """Kept tokens the base could produce and the new tokenizer cannot."""
    return len((base_reachable - pruned) - reachable(tk, bpe))


def main() -> None:
    from registry import load_all
    from robustness import other_language_texts
    from candidates import train_texts

    rng = np.random.default_rng(0)
    tok = load_all(verbose=False, only=["Mistral-7B"])[0][0]
    bpe = load_bpe(tok)
    base_tk = tok.raw.backend_tokenizer

    english = load_thai_domain("english_raw", n_docs=ENGLISH_PRUNE_DOCS).texts
    code = load_thai_domain("code", n_docs=CODE_PRUNE_DOCS).texts
    thai_train = [t for d in DOMAINS for t in train_texts(d)]
    used_en, used_code, used_th = (usage_counts(tok, x) for x in (english, code, thai_train))
    used_all = used_en + used_code + used_th

    cache = json.loads((CACHE / f"merges_mistral-7b_cap{BPE_CHAR_CAP}.json").read_text(encoding="utf-8"))
    atoms, merges, took, new_tokens = cache["atoms"], [tuple(m) for m in cache["merges"]], cache["took_slot"], cache["new_tokens"]
    # tokens the new merges build from or land on must stay in every variant
    needed = {s for a, b in merges for s in (a, b, a + b)} & set(bpe.vocab)
    reused = [a + b for (a, b), t in zip(merges, took) if not t and (a + b) in bpe.vocab]

    def ours(with_code: bool) -> list[int]:
        u = used_en + used_th + (used_code if with_code else 0)
        u = u.copy()
        for t in reused:
            u[bpe.vocab[t]] += 1
        return prune_order(bpe, u)

    candidates = [(t, i) for t, i in bpe.vocab.items() if not _protected(bpe, t, i) and t not in needed]
    orders = {
        "ours": ours(True),
        "ours (EN only)": ours(False),
        "least used": [i for t, i in sorted(candidates, key=lambda x: (used_all[x[1]], -x[1]))],
        "last ids": [i for t, i in sorted(candidates, key=lambda x: -x[1])],
    }
    print({k: len(v) for k, v in orders.items()}, flush=True)

    sets = {
        "en_wikipedia": load_thai_domain("english_raw", n_docs=ENGLISH_EVAL_DOCS, skip=ENGLISH_EVAL_SKIP).texts,
        "en_opus": load_parallel(n_pairs=3000).english,
        "code": other_language_texts("code"),
        **{f"th_{d}": load_thai_domain(d, n_docs=1200).texts for d in DOMAINS},
        **{lang: other_language_texts(lang) for lang in ("ko", "ru", "zh", "ja")},
    }
    base_counts = {k: counts(base_tk, v) for k, v in sets.items()}
    base_reach = reachable(base_tk, bpe)

    rows = []
    for k in BUDGETS:
        n_new = k - len(atoms)
        toks_k = atoms + new_tokens[:n_new]
        merges_k, slots = [], 0
        for mg, t in zip(merges, took):
            if slots >= n_new:
                break
            merges_k.append(mg)
            slots += t
        for name, order in orders.items():
            if len(order) < k:
                rows.append({"variant": name, "k": k, "possible": False, "max_k": len(order)})
                continue
            tk, pruned = build(bpe, order, toks_k, merges_k)
            pruned_set = set(pruned)
            ids = [bpe.vocab[t] for t in pruned]
            row = {"variant": name, "k": k, "possible": True,
                   "pruned_used_by_english": int((used_en[ids] > 0).sum()),
                   "pruned_used_by_code": int((used_code[ids] > 0).sum()),
                   "pruned_used_by_thai": int((used_th[ids] > 0).sum()),
                   "orphans": orphans(tk, bpe, pruned_set, base_reach),
                   "en_wikipedia_identical": ids_identical(base_tk, tk, sets["en_wikipedia"])}
            for s, texts in sets.items():
                c = counts(tk, texts)
                row[f"{s}_change"] = float(c.sum() / base_counts[s].sum() - 1)
                if s in ("en_wikipedia", "code") or s.startswith("th_"):
                    row[f"{s}_ci"] = boot_ci(c, base_counts[s], rng)
            rows.append(row)
            print(f"  K={k} {name:15} EN {row['en_wikipedia_change']:+.3%}  code {row['code_change']:+.2%}  "
                  f"TH wiki {row['th_wikipedia_change']:+.1%}  orphans {row['orphans']}  "
                  f"pruned-used EN/code/TH {row['pruned_used_by_english']}/{row['pruned_used_by_code']}/{row['pruned_used_by_thai']}",
                  flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "prune_baselines.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    md = ["# Does the prune rule matter? (Csaki-style baselines)\n",
          "Generated by `src/prune_baselines.py`. Base Mistral-7B, the same added Thai tokens and merges in every "
          "row; only the rule that picks which entries to remove changes. Changes are against base Mistral-7B on "
          "held-out text; brackets are 95% bootstrap intervals over documents. *Orphans* are kept entries the "
          "tokenizer can no longer produce, because a piece they are built from was removed.\n",
          "\n## English, code and orphans\n",
          "| K | Rule | English Wikipedia | OPUS EN | Python | EN docs identical | Removed entries English used | ...code used | Orphans |",
          "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        if not r["possible"]:
            md.append(f"| {r['k']:,} | {r['variant']} | not possible: this rule frees at most {r['max_k']:,} | | | | | | |")
            continue
        md.append(f"| {r['k']:,} | {r['variant']} | {r['en_wikipedia_change']:+.2%} | {r['en_opus_change']:+.2%} | "
                  f"{r['code_change']:+.2%} | {r['en_wikipedia_identical']:.1%} | {r['pruned_used_by_english']:,} | "
                  f"{r['pruned_used_by_code']:,} | {r['orphans']:,} |")
    md += ["\n## Thai and other languages\n",
           "| K | Rule | TH wiki | TH news | TH social | Korean | Russian | Chinese | Japanese |",
           "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        if not r["possible"]:
            continue
        md.append(f"| {r['k']:,} | {r['variant']} | " + " | ".join(f"{r[f'th_{d}_change']:+.1%}" for d in DOMAINS)
                  + " | " + " | ".join(f"{r[f'{l}_change']:+.1%}" for l in ("ko", "ru", "zh", "ja")) + " |")
    (RESULTS / "PRUNE_BASELINES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
