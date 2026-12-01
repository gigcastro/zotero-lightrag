"""Split candidates.json into compact batches for the naming pass.

    python tools/graph-repair/prepare_naming.py --candidates candidates.json \\
        --out-dir naming/ --groups-per-batch 120 [--only "Theorem 2" ...] \\
        [--citations citation-overrides.json]

Each batch file holds, per node, the merged description and per paper group
the citation, the paper title, the edges (descriptions shortened) and the
passages where the label occurs. A namer reads one batch and writes the
matching plan fragment (see NAMING.md); merge_plans.py joins the fragments.

--citations maps a citation as found to the one to use, for papers whose
Zotero metadata is wrong, e.g. {"M. Dissanayaka P. Newman 2001": "Dissanayake et al. 2001"}.
Fixing the metadata in Zotero and re-running find_labels.py is the better fix.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_json, write_json  # noqa: E402

EDGE_TEXT = 240
DESCRIPTION_TEXT = 6000
SINGLE_EDGES, SINGLE_EDGE_TEXT = 12, 120


def title_of(file_path: str) -> str:
    title = file_path.split(" - ", 1)[-1]
    return title.rsplit(" (", 1)[0]


def compact(node: dict, overrides: dict[str, str]) -> dict:
    single = len(node["papers"]) == 1
    edge_limit, edge_text = (SINGLE_EDGES, SINGLE_EDGE_TEXT) if single else (None, EDGE_TEXT)
    return {
        "name": node["name"],
        "kind": node.get("kind", "label"),
        # One paper: the description is already that paper's and is kept unless
        # the namer writes a better one; only the name is required.
        "description_required": not single,
        "entity_type": node["entity_type"],
        "merged_description": node["description"][:DESCRIPTION_TEXT],
        "papers": [
            {
                "doc_id": g["doc_id"],
                "citation": overrides.get(g["citation"], g["citation"]),
                "paper_title": title_of(g["file_path"]),
                "evidence_chunks": len(g["source_ids"]),
                "edges": [
                    {"neighbor": e["neighbor"], "keywords": e["keywords"], "description": e["description"][:edge_text]}
                    for e in g["edges"][:edge_limit]
                ],
                "passages": [x["text"] for x in g["excerpts"]],
                **({"same_label_entities": g["same_label_entities"]} if g.get("same_label_entities") else {}),
                **({"cited_works": g["cited_works"]} if g.get("cited_works") else {}),
            }
            for g in node["papers"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--groups-per-batch", type=int, default=120)
    parser.add_argument("--max-kb", type=int, default=220, help="also cap each batch file at about this size")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--exclude-plan", type=Path, help="skip nodes this plan already decides")
    parser.add_argument("--citations", type=Path, help="JSON map of citation overrides")
    args = parser.parse_args()

    nodes = read_json(args.candidates)["nodes"]
    if args.only:
        wanted = set(args.only)
        nodes = [n for n in nodes if n["name"] in wanted]
    if args.exclude_plan:
        done = {n["name"] for n in read_json(args.exclude_plan)["nodes"]}
        nodes = [n for n in nodes if n["name"] not in done]
    overrides = read_json(args.citations) if args.citations else {}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    batches, current, size = [], [], 0
    # Biggest nodes first, so one node never straddles two batches and batches stay even.
    kb = 0.0
    for node in sorted(nodes, key=lambda n: -len(n["papers"])):
        item = compact(node, overrides)
        item_kb = len(json.dumps(item, ensure_ascii=False).encode()) / 1024
        if current and (size + len(node["papers"]) > args.groups_per_batch or kb + item_kb > args.max_kb):
            batches.append(current)
            current, size, kb = [], 0, 0.0
        current.append(item)
        size += len(node["papers"])
        kb += item_kb
    if current:
        batches.append(current)
    for i, batch in enumerate(batches, 1):
        write_json(args.out_dir / f"batch-{i:02d}.json", {"nodes": batch})
        groups = sum(len(n["papers"]) for n in batch)
        print(f"batch-{i:02d}.json: {len(batch)} nodes, {groups} paper groups", file=sys.stderr)


if __name__ == "__main__":
    main()
