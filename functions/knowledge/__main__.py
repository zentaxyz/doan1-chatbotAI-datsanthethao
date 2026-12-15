"""CLI entry point for ``python -m functions.knowledge``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from .config import KnowledgeError
from .utils import search_knowledge
from .vector import sync_knowledge

logger = logging.getLogger(__name__)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LlamaIndex RAG engine (ONNX E5 + bm25s + ONNX Jina Reranker)"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sync_p = sub.add_parser("sync", help="index new/changed files, remove deleted ones")
    sync_p.add_argument("--dir", default=None)
    sync_p.add_argument("--force", action="store_true")

    search_p = sub.add_parser("search", help="retrieve relevant chunks")
    search_p.add_argument("query")
    search_p.add_argument("-k", "--top-k", type=int, default=5)
    search_p.add_argument("--hybrid", action="store_true")
    search_p.add_argument(
        "--audience", choices=("chu_san", "khach_hang", "chung"), default=None
    )
    search_p.add_argument("--no-expand", action="store_true")
    search_p.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        if args.command == "sync":
            report = sync_knowledge(args.dir, force=args.force)
            print(report.summary())
            return 1 if report.failed else 0
        results = search_knowledge(
            args.query,
            args.top_k,
            audience=args.audience,
            hybrid=args.hybrid,
            expand=not args.no_expand,
            use_reranker=not args.no_rerank,
        )
        for i, r in enumerate(results, start=1):
            print(
                f"#{i} distance={r['distance']:.4f} score={r['score']:.4f} | "
                f"{r['source']} | page={r['page_label']} | {r['chunk_id']}"
            )
            print(f"   {r['content'][:300]}")
        return 0
    except KnowledgeError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(_main())
