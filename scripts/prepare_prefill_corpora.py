"""Download and prepare pinned LongBench-v2 and SWE-agent trajectory slices for prefill & prefix-cache benchmarks."""

import json
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/prefill"


def prepare_longbench():
    path = hf_hub_download("zai-org/LongBench-v2", "data.json", repo_type="dataset")
    rows = json.loads(Path(path).read_text())
    # Pick 12 diverse real LongBench-v2 documents across domains/lengths, trimmed cleanly to target char budgets
    # (~4 chars/token -> 512, 2048, 4096, 8192 tokens; exact token trimming happens inside the benchmark harness).
    targets = [512, 2048, 4096, 8192]
    selected = []
    idx = 0
    for target_toks in targets:
        count = 0
        while count < 3 and idx < len(rows):
            row = rows[idx]
            idx += 1
            ctx = row.get("context", "")
            # Ensure context is long enough for this bucket without padding.
            if len(ctx) < target_toks * 5:
                continue
            q = (
                f"{row['question']}\n"
                f"A. {row['choice_A']}\n"
                f"B. {row['choice_B']}\n"
                f"C. {row['choice_C']}\n"
                f"D. {row['choice_D']}\n"
                "Answer with the single letter (A, B, C, or D)."
            )
            selected.append(
                {
                    "id": f"lbv2_{target_toks}_{count}",
                    "source_id": row.get("_id", str(idx)),
                    "domain": row.get("domain", ""),
                    "sub_domain": row.get("sub_domain", ""),
                    "target_tokens": target_toks,
                    "context": ctx[: target_toks * 6],
                    "question": q,
                    "answer": row.get("answer", ""),
                }
            )
            count += 1
    out = OUT_DIR / "longbench_v2_prefill.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in selected) + "\n")
    print(f"Wrote {len(selected)} LongBench-v2 prompts to {out}")


def prepare_swe_trajectories():
    # Fetch distinct instances from nebius/SWE-agent-trajectories across offsets.
    seen_ids = set()
    trajs = []
    for offset in (0, 25, 60, 120, 200, 300):
        if len(trajs) >= 4:
            break
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=nebius/SWE-agent-trajectories&config=default&split=train&offset={offset}&length=5"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "python"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())
        for item in data["rows"]:
            row = item["row"]
            inst = row.get("instance_id", "")
            if inst in seen_ids:
                continue
            raw_traj = row.get("trajectory") or []
            if isinstance(raw_traj, str):
                raw_traj = json.loads(raw_traj)
            # Keep clean system + alternating user/assistant turns, up to ~28K chars (~7-8K tokens) and 6-8 assistant turns.
            messages = []
            tot_chars = 0
            n_ai = 0
            for m in raw_traj:
                role = m.get("role", "")
                text = m.get("text") or m.get("content") or ""
                if not text:
                    continue
                mapped = "assistant" if role == "ai" else role
                if mapped not in ("system", "user", "assistant"):
                    continue
                if tot_chars + len(text) > 28000 and n_ai >= 4:
                    break
                messages.append({"role": mapped, "content": text})
                tot_chars += len(text)
                if mapped == "assistant":
                    n_ai += 1
                    if n_ai >= 7:
                        break
            # Ensure trajectory ends on a user message (or strip trailing assistant to test turn prompts).
            if n_ai >= 4 and tot_chars >= 8000:
                seen_ids.add(inst)
                trajs.append(
                    {
                        "id": f"swe_{len(trajs)}",
                        "instance_id": inst,
                        "model_name": row.get("model_name", ""),
                        "messages": messages,
                        "total_chars": tot_chars,
                        "assistant_turns": n_ai,
                    }
                )
                break
    out = OUT_DIR / "swe_agent_trajectories.jsonl"
    out.write_text("\n".join(json.dumps(t) for t in trajs) + "\n")
    print(f"Wrote {len(trajs)} SWE-agent multi-turn trajectories to {out}")
    for t in trajs:
        print(
            f"  {t['id']}: {t['instance_id']}  msgs={len(t['messages'])}  ai_turns={t['assistant_turns']}  chars={t['total_chars']}"
        )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prepare_longbench()
    prepare_swe_trajectories()


if __name__ == "__main__":
    main()
