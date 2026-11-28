"""Can the retrofitted model *write* Thai? English -> Thai translation, scored and timed.

    python src/translate_eval.py --kind qwen --name qwen_original
    python src/translate_eval.py --kind qwen --model models/qwen2.5-0.5b-instruct-control_gpu2000 --name qwen_control_gpu2000
    python src/translate_eval.py --kind mistral --adapter models/mistral-7b-qlora-retrofit-mistral-7b-th2483_s1000 --name mistral_retrofit_s1000
    python src/translate_eval.py --summary

Bits per character and Belebele both measure *reading*. This measures
writing: each model translates FLORES-200 English passages (the passages
Belebele is built on, taken from Belebele's parallel eng_Latn / tha_Thai
configs, so no gated download) into Thai with a one-shot prompt and greedy
decoding. Same prompt, same passages, same stopping rule for every arm.

Quality: chrF (sacrebleu), a character n-gram F-score that needs no Thai
word segmentation and does not depend on any tokenizer. Retrofit vs control
is compared with a paired bootstrap over passages (1,000 resamples).

Speed: every generation is timed on the GPU (batch size 1, after one
untimed warm-up), giving Thai characters per second and GPU-seconds per
1,000 Thai characters - the self-hosting cost of Thai output. The budget of
new tokens is the same amount of *text* for every arm: 1.5x the reference's
length in that arm's own tokens, plus 16.
"""

from __future__ import annotations

from versions import rev

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "translate"
PROMPT = "Translate the English passage into Thai.\n\nEnglish: {en1}\nThai: {th1}\n\nEnglish: {en}\nThai:"


def passages() -> list[tuple[str, str]]:
    """(English, Thai) FLORES passages, one per Belebele link, in order."""
    from datasets import load_dataset

    out, by_link = [], {}
    en = load_dataset("facebook/belebele", "eng_Latn", split="test", revision=rev("facebook/belebele"))
    th = load_dataset("facebook/belebele", "tha_Thai", split="test", revision=rev("facebook/belebele"))
    for r in th:
        by_link.setdefault(r["link"], r["flores_passage"])
    seen = set()
    for r in en:
        if r["link"] in seen or r["link"] not in by_link:
            continue
        seen.add(r["link"])
        out.append((r["flores_passage"].strip(), by_link[r["link"]].strip()))
    return out


class StopAtNewline:
    """Stop once a generated token contains a newline (the end of the passage)."""

    def __init__(self, tok, start: int):
        self.start = start
        self.nl = {i for i in range(len(tok)) if "\n" in tok.decode([i])}

    def __call__(self, input_ids, scores, **kw) -> bool:
        return input_ids.shape[1] > self.start and int(input_ids[0, -1]) in self.nl


def run_arm(args) -> None:
    from transformers import StoppingCriteriaList

    from belebele_eval import load

    dev = torch.device("cuda")
    model, tok, _ = load(args.kind, args.model, args.adapter, dev, args.base)
    data = passages()
    demo, test = data[0], data[1:1 + args.n]
    nl_ids = None
    items, t_total, tok_total, ch_total = [], 0.0, 0, 0

    def gen(en: str, ref: str, timed: bool) -> dict:
        nonlocal nl_ids
        prompt = PROMPT.format(en1=demo[0], th1=demo[1], en=en)
        ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        budget = int(1.5 * len(tok.encode(ref, add_special_tokens=False))) + 16
        stop = StopAtNewline(tok, ids.shape[1])
        if nl_ids is None:
            nl_ids = stop.nl
        else:
            stop.nl = nl_ids
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=budget,
                                 do_sample=False, stopping_criteria=StoppingCriteriaList([stop]),
                                 pad_token_id=tok.eos_token_id or 0)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new = out[0, ids.shape[1]:].tolist()
        text = tok.decode(new, skip_special_tokens=True).split("\n")[0].strip()
        return {"hyp": text, "ref": ref, "new_tokens": len(new), "budget": budget, "seconds": dt,
                "chars": len(text), "prompt_tokens": int(ids.shape[1])}

    gen(test[0][0], test[0][1], False)  # warm-up, not recorded
    t_start = time.time()
    for i, (en, ref) in enumerate(test):
        r = gen(en, ref, True)
        items.append(r)
        t_total += r["seconds"]
        tok_total += r["new_tokens"]
        ch_total += r["chars"]
        if i % 10 == 0:
            print(f"  {args.name} {i + 1}/{len(test)}: {r['chars']} ch {r['new_tokens']} tok {r['seconds']:.1f}s "
                  f"| so far {ch_total / t_total:.1f} ch/s ({time.time() - t_start:.0f}s)", flush=True)
    import sacrebleu

    chrf = sacrebleu.CHRF().corpus_score([x["hyp"] for x in items], [[x["ref"] for x in items]]).score
    out = {"name": args.name, "kind": args.kind, "model": args.model, "adapter": args.adapter, "base": args.base,
           "gpu": torch.cuda.get_device_name(0), "n": len(items), "chrf": chrf,
           "seconds": t_total, "new_tokens": tok_total, "chars": ch_total,
           "chars_per_s": ch_total / t_total, "tokens_per_s": tok_total / t_total,
           "gpu_s_per_1k_chars": t_total / ch_total * 1000,
           "tokens_per_100_chars_out": tok_total / max(1, ch_total) * 100,
           "hit_budget": sum(x["new_tokens"] >= x["budget"] for x in items), "items": items}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {args.name}: chrF {chrf:.1f}, {out['chars_per_s']:.1f} Thai ch/s, {out['tokens_per_s']:.1f} tok/s, "
          f"{out['gpu_s_per_1k_chars']:.1f} GPU-s per 1k chars, hit budget {out['hit_budget']}/{len(items)}", flush=True)


def trimmed(r: dict) -> dict:
    """The same run with each translation cut to 1.2x its reference's length
    in characters, so a model that loops past the end of the passage is not
    scored on the loop. Tokenizer-independent, the same rule for every arm."""
    import sacrebleu

    items = [{**x, "hyp": x["hyp"][: int(1.2 * len(x["ref"]))]} for x in r["items"]]
    chrf = sacrebleu.CHRF().corpus_score([x["hyp"] for x in items], [[x["ref"] for x in items]]).score
    return {**r, "items": items, "chrf": chrf}


def paired_bootstrap(a: dict, b: dict, n: int = 1000, seed: int = 0) -> dict:
    """chrF(b) - chrF(a) with passages resampled together; p = share of
    resamples where the sign flips (two-sided)."""
    import sacrebleu

    m = sacrebleu.CHRF()
    k = min(len(a["items"]), len(b["items"]))  # arms may differ in n: compare the shared passages
    a = {**a, "items": a["items"][:k]}
    b = {**b, "items": b["items"][:k]}
    assert [x["ref"] for x in a["items"]] == [x["ref"] for x in b["items"]]
    import numpy as np

    refs = [[x["ref"] for x in a["items"]]]
    # corpus chrF is computed from summed per-sentence n-gram statistics, so a
    # resample is a sum of rows - identical to rescoring, far faster
    st = {}
    for key, r in (("a", a), ("b", b)):
        st[key] = np.array(m._extract_corpus_statistics([x["hyp"] for x in r["items"]], refs), dtype=np.float64)
        r["chrf"] = m._compute_score_from_stats(list(st[key].sum(0))).score
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, k, size=k)
        diffs.append(m._compute_score_from_stats(list(st["b"][idx].sum(0))).score
                     - m._compute_score_from_stats(list(st["a"][idx].sum(0))).score)
    diffs.sort()
    d = b["chrf"] - a["chrf"]
    flip = sum((x <= 0) if d > 0 else (x >= 0) for x in diffs) / n
    return {"diff": d, "ci95": [diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]], "p": min(1.0, 2 * flip)}


GROUPS = [
    ("Qwen2.5-0.5B-Instruct (2,000 GPU steps)", "qwen_original", "qwen_control_gpu2000", "qwen_retrofit_gpu2000", []),
    ("Qwen2.5-3B-Instruct, 4-bit (2,000 GPU steps)", "qwen3b_original", "qwen3b_control_gpu2000", "qwen3b_retrofit_gpu2000", []),
    ("Mistral-7B, 4-bit (1,000 steps QLoRA)", "mistral_original", "mistral_control_s1000", "mistral_retrofit_s1000",
     ["mistral_retrofit_s1000_kl1"]),
]


def summary(gpu_hour_usd: float) -> None:
    res = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*.json")}
    md = ["# Writing Thai: English -> Thai translation, quality and speed\n",
          "Generated by `src/translate_eval.py`. FLORES-200 passages (from Belebele's parallel configs), one-shot "
          "prompt, greedy decoding, one passage at a time on the GPU named below. **chrF** is a character n-gram "
          "score (0-100, higher is better) that does not depend on the tokenizer. Speed is measured on the "
          "translations themselves. Retrofit vs control: paired bootstrap over passages, 95% interval.\n",
          "*chrF, loops cut* scores each translation cut to 1.2x its reference's length in characters, so a "
          "model that keeps going past the end of the passage (often repeating itself) is not scored on the loop. "
          "*Ran to the length limit* counts passages where the model never stopped by itself.\n",
          f"Cost column: GPU time for one million Thai characters of output, at an assumed ${gpu_hour_usd:.2f} per "
          "GPU-hour (it scales linearly with the price).\n"]
    stats = {}
    for title, orig, ctl, ret, extra in GROUPS:
        arms = [(n, lab) for n, lab in ((orig, "original"), (ctl, "control"), (ret, "retrofit"))] + \
               [(e, "retrofit + English KL" if "kl1" in e else e) for e in extra]
        arms = [(n, lab) for n, lab in arms if n in res]
        if not arms:
            continue
        r0 = res[arms[0][0]]
        md += [f"\n## {title}\n", f"{r0['n']} passages, {r0['gpu']}.\n",
               "| Arm | chrF | chrF, loops cut | Thai chars/s | tokens/s | tokens per 100 Thai chars written | "
               "GPU-s per 1k Thai chars | $ per 1M Thai chars | ran to the length limit |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for n, lab in arms:
            r = res[n]
            usd = r["gpu_s_per_1k_chars"] * 1000 / 3600 * gpu_hour_usd
            md.append(f"| {lab} | {r['chrf']:.1f} | {trimmed(r)['chrf']:.1f} | {r['chars_per_s']:.1f} | {r['tokens_per_s']:.1f} | "
                      f"{r['tokens_per_100_chars_out']:.1f} | {r['gpu_s_per_1k_chars']:.1f} | {usd:.2f} | "
                      f"{r['hit_budget']}/{r['n']} |")
        comps = []
        if ctl in res and ret in res:
            comps.append(("retrofit vs control", ctl, ret))
        for e in extra:
            if ctl in res and e in res:
                comps.append(("retrofit + KL vs control", ctl, e))
        if orig in res and ret in res:
            comps.append(("retrofit vs original", orig, ret))
        for lab, a, b in comps:
            bs = paired_bootstrap(res[a], res[b])
            bt = paired_bootstrap(trimmed(res[a]), trimmed(res[b]))
            sp = res[b]["chars_per_s"] / res[a]["chars_per_s"]
            stats[f"{title}: {lab}"] = {**bs, "trimmed": bt, "speedup": sp}
            md.append(f"\n- **{lab}:** chrF {bs['diff']:+.1f} [{bs['ci95'][0]:+.1f}, {bs['ci95'][1]:+.1f}], "
                      f"p = {bs['p']:.2f}; loops cut {bt['diff']:+.1f} [{bt['ci95'][0]:+.1f}, {bt['ci95'][1]:+.1f}], "
                      f"p = {bt['p']:.2f}; Thai written {sp:.2f}x as fast.")
    (RESULTS / "translate_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (RESULTS / "TRANSLATE.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["mistral", "qwen"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base", default=None)
    ap.add_argument("--name")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--gpu-hour-usd", type=float, default=1.0)
    args = ap.parse_args()
    if args.summary:
        summary(args.gpu_hour_usd)
    else:
        torch.manual_seed(0)
        run_arm(args)


if __name__ == "__main__":
    main()
