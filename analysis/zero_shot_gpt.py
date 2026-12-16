"""Zero-shot baseline with a chosen OpenAI chat model, same prompt and same input as eval_models.py
(everything the visitor said before the choice; the Q&A is not used). One request per stop, cached.

  python analysis/zero_shot_gpt.py --data data/claude_sim_20261209 --model gpt-6-sol

Writes <data>/labels/gpt_zeroshot_<model>.csv (episode_id, stop_no, pred, model) and prints the accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_models as EM  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True)
    a = ap.parse_args()
    data = Path(a.data); tab = data / "tables"
    sess = {s["episode_id"]: s for s in EM.read(tab / "sessions.csv") if s["use"] == "1" and s["excluded"] != "1" and s["complete"] == "1"}
    stops = [s for s in EM.read(tab / "stops.csv") if s["episode_id"] in sess]
    turns = {}
    for t in EM.read(tab / "turns.csv"):
        if t["episode_id"] in sess: turns.setdefault(t["episode_id"], []).append(t)
    rows = []
    for s in sorted(stops, key=lambda s: (s["participant_id"], int(s["stop_no"]))):
        ts = turns.get(s["episode_id"], [])
        cut = next((i for i, t in enumerate(ts) if t["stop_key"] == s["stop_key"] and t["segment"] in ("script", "qa")), len(ts))
        txt = " ".join(t["text"].strip() for t in ts[:cut] if t["role"] == "user" and t["phase"] in EM.WALK_PHASES and t["text"].strip())
        rows.append((s, txt or "(the visitor has said nothing yet)"))
    cache_path = data / "labels" / f"gpt_zeroshot_{a.model}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    cl = EM.client()
    usage = {"in": 0, "out": 0}

    def ask(item):
        s, txt = item
        key = f'{s["episode_id"]}|{s["stop_no"]}'
        if key in cache: return key, cache[key]
        for attempt in range(3):
            try:
                r = cl.chat.completions.create(model=a.model, max_completion_tokens=2000,
                                               messages=[{"role": "system", "content": EM.ZS_PROMPT}, {"role": "user", "content": txt}])
                usage["in"] += r.usage.prompt_tokens; usage["out"] += r.usage.completion_tokens
                ans = (r.choices[0].message.content or "").strip().upper()[:1]
                if ans in ("A", "B"): return key, ans
            except Exception as e:
                err = str(e)[:200]
                if attempt == 2: print("failed:", key, err)
                time.sleep(2 * (attempt + 1))
        return key, None

    todo = sum(f'{s["episode_id"]}|{s["stop_no"]}' not in cache for s, _ in rows)
    with ThreadPoolExecutor(6) as ex:
        for key, ans in ex.map(ask, rows):
            if ans: cache[key] = ans
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    with open(data / "labels" / f"gpt_zeroshot_{a.model}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["episode_id", "stop_no", "pred", "model"])
        for s, _ in rows:
            w.writerow([s["episode_id"], s["stop_no"], cache.get(f'{s["episode_id"]}|{s["stop_no"]}', ""), a.model])
    got = [(cache.get(f'{s["episode_id"]}|{s["stop_no"]}'), s["label"], s["switched"] == "1") for s, _ in rows]
    ok = [(p == y, ch) for p, y, ch in got if p]
    acc = sum(c for c, _ in ok) / len(ok) if ok else float("nan")
    chg = [c for c, ch in ok if ch]
    print(f"{a.model}: answered {len(ok)}/{len(rows)}, accuracy {acc:.4f}, changed stops {sum(chg)}/{len(chg)}, "
          f"predicted B {sum(p == 'B' for p, _, _ in got)}, new requests {todo}, tokens in {usage['in']} out {usage['out']}")


if __name__ == "__main__":
    main()
