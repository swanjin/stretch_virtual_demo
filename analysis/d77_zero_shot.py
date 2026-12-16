# -*- coding: utf-8 -*-
"""Zero-shot baseline on D77 with an OpenAI chat model: same prompt as eval_models.py, input = what the
visitor said before the choice. One request per stop, cached in analysis/d77_zeroshot_<model>.json.
Also writes analysis/d77_texts.json (id + text, no labels) for a Claude run.

  python analysis/d77_zero_shot.py --model gpt-6-sol
"""
from __future__ import annotations
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_models as EM
import eval_embedders as E


def texts():
    return [{"id": i, "text": r["cum"] if r["cum"] != E.EMPTY else "(the visitor has said nothing yet)"} for i, r in enumerate(E.d77_rows())]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default=""); a = ap.parse_args()
    T = texts()
    (HERE / "d77_texts.json").write_text(json.dumps({"prompt": EM.ZS_PROMPT, "items": T}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("texts:", len(T))
    if not a.model: return
    EM.load_env(); cl = EM.client()
    cp = HERE / f"d77_zeroshot_{a.model}.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
    usage = {"in": 0, "out": 0, "req": 0}

    def ask(t):
        k = str(t["id"])
        if k in cache: return k, cache[k]
        for attempt in range(3):
            try:
                usage["req"] += 1
                r = cl.chat.completions.create(model=a.model, max_completion_tokens=2000,
                                               messages=[{"role": "system", "content": EM.ZS_PROMPT}, {"role": "user", "content": t["text"]}])
                usage["in"] += r.usage.prompt_tokens; usage["out"] += r.usage.completion_tokens
                ans = (r.choices[0].message.content or "").strip().upper()[:1]
                if ans in ("A", "B"): return k, ans
            except Exception as e:
                if attempt == 2: print("failed:", k, str(e)[:200])
                time.sleep(2 * (attempt + 1))
        return k, None
    with ThreadPoolExecutor(6) as ex:
        for k, ans in ex.map(ask, T):
            if ans: cache[k] = ans
    cp.write_text(json.dumps(cache), encoding="utf-8")
    print(f"{a.model}: answered {len(cache)}/{len(T)}, requests {usage['req']}, tokens in {usage['in']} out {usage['out']}")


if __name__ == "__main__":
    main()
