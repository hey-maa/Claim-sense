"""Drive a sample claim through the agent from the terminal, with state in Neon.

Each command is a separate process. Resuming works only because the graph state
lives in Postgres: this is the multi-day pause/resume demo.

  uv run python scripts/run_case.py start  C20          # submit the initial documents
  uv run python scripts/run_case.py status C20
  uv run python scripts/run_case.py upload C20 id_proof # "days later": upload a missing doc
  uv run python scripts/run_case.py approve C20         # or: reject C20
  uv run python scripts/run_case.py reset C20           # delete the claim's state
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from claimsense import service
from claimsense.graph import build_graph

CLAIMS = Path(__file__).resolve().parents[1] / "data" / "claims"


def show(s: dict) -> None:
    print(f"\nclaim {s['claim_id']}: status = {s['status']}")
    print(f"documents on file: {', '.join(s['documents']) or '-'}")
    if s["unrecognised"]:
        print(f"unrecognised files: {', '.join(s['unrecognised'])}")
    if s["status"] == "awaiting_documents":
        print(f">> PAUSED, waiting for: {', '.join(s['missing_documents'])}")
        print("   (state saved in Postgres; you can close this terminal)")
    if s["report"]:
        print("\n" + s["report"])
    if s["status"] == "awaiting_review":
        print("\n>> PAUSED for human review: run `approve` or `reject`")
    if s["review"]:
        print(f"review: {json.dumps(s['review'])}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["start", "status", "upload", "approve", "reject", "reset"])
    p.add_argument("case")
    p.add_argument("docs", nargs="*", help="for upload: doc types from the case's late/ folder")
    p.add_argument("--extractor", choices=["rules", "llm"], default=None)
    args = p.parse_args()
    folder = CLAIMS / args.case

    with service.postgres_checkpointer() as cp:
        from claimsense.extractors import get_extractor

        graph = build_graph(cp, get_extractor(args.extractor))
        claim_id = args.case
        if args.command == "start":
            uploads = [service.upload_from_path(f) for f in sorted(folder.glob("*.pdf"))]
            print(f"submitting {len(uploads)} documents: {', '.join(f.stem for f in sorted(folder.glob('*.pdf')))}")
            show(service.start(graph, claim_id, uploads))
        elif args.command == "upload":
            names = args.docs or [f.stem for f in (folder / "late").glob("*.pdf")]
            uploads = [service.upload_from_path(folder / "late" / f"{n}.pdf") for n in names]
            print(f"uploading: {', '.join(names)}")
            show(service.add_documents(graph, claim_id, uploads))
        elif args.command in ("approve", "reject"):
            show(service.review(graph, claim_id, args.command))
        elif args.command == "status":
            show(service.status(graph, claim_id))
        elif args.command == "reset":
            service.delete(cp, claim_id)
            print(f"deleted state for {claim_id}")


if __name__ == "__main__":
    try:
        main()
    except service.ClaimError as e:
        raise SystemExit(f"error: {e}") from None
