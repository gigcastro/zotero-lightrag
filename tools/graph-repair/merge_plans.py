"""Join plan fragments from the naming pass into one plan and validate it.

    python tools/graph-repair/merge_plans.py --candidates candidates.json \\
        --out plan.json naming/plan-*.json

Validation is the same as apply_plan.py's: every paper group of a node
decided, new names unique and not bare labels, required fields present.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import label_parts, read_json, write_json  # noqa: E402
from plan_ops import PlanError, build_ops, summary  # noqa: E402


def merge_spelling_duplicates(plan: dict, candidates: dict) -> list[str]:
    """One paper's "Figure 5" and "Fig. 5" (or "Eq. (7)" and "Equation (7)") are
    the same object extracted under two spellings: keep the part with the most
    edges and merge the others into it. Edits the plan in place."""
    edges = {(n["name"], g["doc_id"]): len(g["edges"]) for n in candidates["nodes"] for g in n["papers"]}
    same: dict[tuple, list[tuple[str, dict]]] = defaultdict(list)
    for node in plan["nodes"]:
        parts = label_parts(node["name"])
        for d in node["papers"]:
            if parts and d["action"] == "keep":
                same[(d["doc_id"], *parts)].append((node["name"], d))
    notes = []
    for group in same.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda item: -edges.get((item[0], item[1]["doc_id"]), 0))
        target = group[0][1]["new_name"]
        for name, d in group[1:]:
            d["action"], d["merge_into"] = "merge_into", target
            notes.append(f"same paper, same label: '{name}' part '{d['new_name']}' merges into '{target}'")
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("fragments", nargs="+", type=Path)
    parser.add_argument("--keep-spelling-duplicates", action="store_true",
                        help="do not merge 'Figure 5' and 'Fig. 5' of the same paper")
    args = parser.parse_args()

    nodes, origin = [], {}
    for path in args.fragments:
        for node in read_json(path)["nodes"]:
            if node["name"] in origin:
                raise SystemExit(f"'{node['name']}' is in both {origin[node['name']]} and {path}")
            origin[node["name"]] = path
            nodes.append(node)
    plan = {"nodes": sorted(nodes, key=lambda n: n["name"])}
    candidates = read_json(args.candidates)
    if not args.keep_spelling_duplicates:
        for note in merge_spelling_duplicates(plan, candidates):
            print(note, file=sys.stderr)
    try:
        built = build_ops(plan, candidates)
    except PlanError as exc:
        raise SystemExit(f"plan error: {exc}")
    write_json(args.out, plan)
    actions: dict[str, int] = {}
    for node in nodes:
        for d in node["papers"]:
            actions[d["action"]] = actions.get(d["action"], 0) + 1
    print(f"{args.out}: {len(nodes)} nodes, decisions {actions}, operations {summary(built)}", file=sys.stderr)
    for w in built.warnings:
        print(f"warning: {w}", file=sys.stderr)


if __name__ == "__main__":
    main()
