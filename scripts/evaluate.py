"""Evaluate the agent on all synthetic cases against their answer keys.

  uv run python scripts/evaluate.py --extractor llm      # Gemini
  uv run python scripts/evaluate.py --extractor rules    # regex baseline
  uv run python scripts/evaluate.py --extractor llm --cases C09 C13
  uv run python scripts/evaluate.py --scanned --cases C09 C20   # documents degraded into scans/photos

Runs each case end to end (start -> upload late docs if asked -> review pause)
with an in-memory checkpointer, scores four things per case and writes
eval_results/<extractor>.json plus a markdown table for the README.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from claimsense import service
from claimsense.extractors import get_extractor
from claimsense.graph import build_graph

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "data" / "claims"
OUT = ROOT / "eval_results"
METRICS = ["missing_docs", "decision", "flags", "payable"]


def load(files: list[Path], extractor, scanned: bool) -> list:
    if not scanned:
        return [service.upload_from_path(f) for f in files]
    from make_scans import scan_file

    return service.read_uploads([scan_file(f) for f in files], extractor)


def run_case(graph, case_id: str, extractor=None, scanned: bool = False) -> dict:
    folder = CLAIMS / case_id
    exp = json.loads((folder / "case.json").read_text())["expected"]
    t0 = time.time()
    got: dict = {}
    try:
        s = service.start(graph, case_id, load(sorted(folder.glob("*.pdf")), extractor, scanned))
        got["missing_documents"] = s["missing_documents"]
        if s["status"] == "awaiting_documents":
            late = load(sorted((folder / "late").glob("*.pdf")), extractor, scanned)
            s = service.add_documents(graph, case_id, late)
        a = s["assessment"] or {}
        got |= {"decision": a.get("decision"), "flags": a.get("flags"), "payable": a.get("payable_amount"),
                "warnings": (s["claim"] or {}).get("warnings", []),
                "medical_reasoning": (s["claim"] or {}).get("reasoning"),
                "claim": s["claim"], "scanned_documents": s["scanned_documents"]}
        error = None
    except Exception as e:  # noqa: BLE001 - a failed case is a data point, not a crash
        error = f"{type(e).__name__}: {str(e)[:300]}"
    scores = {
        "missing_docs": got.get("missing_documents") == exp["missing_documents"],
        "decision": got.get("decision") == exp["decision"],
        "flags": got.get("flags") == exp["flags"],
        "payable": got.get("payable") == exp["payable_amount"],
    }
    return {"case_id": case_id, "seconds": round(time.time() - t0, 1), "scores": scores,
            "all_correct": all(scores.values()), "expected": exp, "got": got, "error": error}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--extractor", choices=["rules", "llm"], default="llm")
    p.add_argument("--cases", nargs="*")
    p.add_argument("--scanned", action="store_true", help="turn each PDF into a degraded scan or photo first")
    args = p.parse_args()

    extractor = get_extractor(args.extractor)
    graph = build_graph(InMemorySaver(), extractor)
    cases = args.cases or sorted(p.name for p in CLAIMS.iterdir() if p.is_dir())

    results = []
    for cid in cases:
        r = run_case(graph, cid, extractor, args.scanned)
        results.append(r)
        marks = " ".join(f"{m}={'Y' if r['scores'][m] else 'n'}" for m in METRICS)
        print(f"{cid}  {'PASS' if r['all_correct'] else 'FAIL'}  {marks}  {r['seconds']:5.1f}s"
              + (f"  ERROR {r['error']}" if r["error"] else ""), flush=True)

    n = len(results)
    summary = {m: sum(r["scores"][m] for r in results) / n for m in METRICS}
    summary["all_correct"] = sum(r["all_correct"] for r in results) / n
    summary["avg_seconds"] = round(sum(r["seconds"] for r in results) / n, 1)
    model = getattr(extractor, "model", None)

    # A partial run must not overwrite the full 20-case results.
    name = args.extractor + ("_scanned" if args.scanned else "") + ("_subset" if args.cases else "")
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(
        {"extractor": args.extractor, "model": model, "n_cases": n, "summary": summary, "results": results},
        indent=2))
    table = "| Metric | Score |\n|---|---|\n" + "\n".join(
        f"| {k} | {v:.0%} |" if k != "avg_seconds" else f"| avg seconds / case | {v} |" for k, v in summary.items())
    (OUT / f"{name}.md").write_text(f"Extractor: {args.extractor} {model or ''} ({n} cases)\n\n{table}\n")
    print(f"\n{args.extractor} {model or ''} on {n} cases")
    print(table)


if __name__ == "__main__":
    main()
