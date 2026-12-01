"""List badly named entities with their evidence grouped by paper: the input
of the naming pass. Read-only. The kinds (common.classify):

- label: only an in-paper label, "Theorem 2", "Figure 5", "Figures 12–14" (merges papers);
- label-variant: a label plus more, without a citation, "Figure 3B", "Eqs. (17)–(18)",
  "Theorem 2 (Information Matrix Sparsity)" (the next paper with that label merges into it);
- citation-number: a cited work named by its bibliography number, "Reference [8]",
  "Paper [93]" (each paper numbers differently); the entry is read from the PDF;
- local-id: a paper's own identifier, "Model A", "Class 3", "Seq4", "Dataset 2"
  (the next paper with a Model A merges into it);
- generic: a generic reference to a part of a document or a section title,
  "Accompanying Table", "Figure Caption", "Ablation Study" (merges papers);
  listed when it spans --generic-min-papers papers;
- self-reference: how a paper names its own contribution or itself,
  "Proposed Method", "Proposed System", "Authors", "Present Survey" (merges papers).

    python tools/graph-repair/find_labels.py --home <instance> --out candidates.json

Talks to the instance's running LightRAG server through its HTTP API, reads
chunk text from the instance's kv_store_text_chunks.json (there is no chunk
endpoint) and cites papers from the current Zotero metadata.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bibliography import numbers_in, references  # noqa: E402
from common import (  # noqa: E402
    CITATION_NUMBER_RE,
    KINDS,
    citation_of_file,
    classify,
    label_parts,
    qualified_label,
    doc_of,
    excerpt,
    read_json,
    split_sep,
    write_json,
    zotero_citations,
    zotero_files,
    zotero_key,
)

MAX_EXCERPTS = 3


def fetch_node(http: httpx.Client, name: str) -> tuple[dict, list[dict]]:
    data = http.get("/graphs", params={"label": name, "max_depth": 1, "max_nodes": 5000}).raise_for_status().json()
    node = next((n for n in data["nodes"] if n["id"] == name), None)
    if node is None:
        raise LookupError(f"entity '{name}' not returned by /graphs")
    edges = [e for e in data["edges"] if name in (e["source"], e["target"])]
    return node["properties"], edges


def documents(http: httpx.Client) -> dict[str, str]:
    """doc id -> file path."""
    docs, page = {}, 1
    while True:
        body = {"page": page, "page_size": 200, "sort_field": "updated_at", "sort_direction": "desc"}
        data = http.post("/documents/paginated", json=body).raise_for_status().json()
        docs.update({d["id"]: d.get("file_path", "") for d in data["documents"]})
        if not data["pagination"].get("has_next"):
            return docs
        page += 1


def group_by_paper(name: str, props: dict, edges: list[dict], doc_files: dict[str, str], chunks: dict) -> list[dict]:
    """One group per document the node draws evidence from."""
    groups: dict[str, dict] = {}

    def group(doc: str) -> dict:
        if doc not in groups:
            groups[doc] = {"doc_id": doc, "file_path": doc_files.get(doc, ""), "source_ids": [], "edges": [], "excerpts": []}
        return groups[doc]

    for sid in split_sep(props.get("source_id")):
        if doc := doc_of(sid):
            group(doc)["source_ids"].append(sid)
    unassigned = []
    for edge in edges:
        p = edge["properties"]
        by_doc = collections.defaultdict(list)
        for sid in split_sep(p.get("source_id")):
            if doc := doc_of(sid):
                by_doc[doc].append(sid)
        neighbor = edge["target"] if edge["source"] == name else edge["source"]
        record = {
            "neighbor": neighbor,
            "keywords": p.get("keywords", ""),
            "description": p.get("description", ""),
            "weight": float(p.get("weight") or 1.0),
            "evidence_total": sum(len(v) for v in by_doc.values()),
        }
        if not by_doc:
            unassigned.append(record)
        for doc, sids in by_doc.items():
            group(doc)["edges"].append({**record, "source_ids": sids})
    # Edges without document evidence go with the paper holding most edges.
    if unassigned and groups:
        main = max(groups.values(), key=lambda g: len(g["edges"]))
        main["edges"] += [{**r, "source_ids": []} for r in unassigned]
    for g in groups.values():
        for sid in g["source_ids"]:
            text = (chunks.get(sid) or {}).get("content", "")
            if text and (passage := excerpt(text, name)):
                g["excerpts"].append({"chunk": sid, "text": passage})
            if len(g["excerpts"]) >= MAX_EXCERPTS:
                break
    return sorted(groups.values(), key=lambda g: -len(g["edges"]))


def same_label(name: str, citation: str, qualified: dict[tuple, list[str]]) -> list[str]:
    """Qualified entities of the same paper with the same label as a label-variant:
    "Theorem 2 (Information Matrix Sparsity)" -> "... (Frese 2005, Theorem 2)".
    Matched on the first author's name (its first six letters, so a misspelling
    in the Zotero metadata still matches)."""
    from common import LABEL_PREFIX_RE

    match = LABEL_PREFIX_RE.match(name)
    parts = label_parts(match["label"]) if match else None
    author = next((w for w in citation.replace(".", " ").split() if len(w) >= 3), "")[:6].lower()
    return [q for q in qualified.get(parts, []) if author and author in qualified_label(q)[0].lower()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", type=Path, required=True, help="zotrag instance directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="restrict to these entity names, whatever their kind")
    parser.add_argument("--kinds", default=",".join(KINDS), help=f"comma-separated, of {', '.join(KINDS)}")
    parser.add_argument("--generic-min-papers", type=int, default=1,
                        help="list a generic name only when it spans at least this many papers")
    args = parser.parse_args()
    kinds = set(args.kinds.split(","))
    if kinds - set(KINDS):
        sys.exit(f"--kinds: unknown {sorted(kinds - set(KINDS))}")

    from zotero_lightrag.config import Config

    cfg = Config.load(args.home)
    headers = {"X-API-Key": cfg.api_key} if cfg.api_key else {}
    http = httpx.Client(base_url=cfg.base_url, headers=headers, timeout=120)
    labels = http.get("/graph/label/list").raise_for_status().json()
    kind_of = {n: k for n in labels if (k := classify(n)) in kinds}
    names = sorted(kind_of)
    if args.only:
        missing = set(args.only) - set(labels)
        if missing:
            sys.exit(f"not in the graph: {sorted(missing)}")
        names = sorted(args.only)
    counts = {k: sum(1 for n in names if kind_of.get(n) == k) for k in KINDS}
    print(f"{len(labels)} entities; candidates by kind: {counts}", file=sys.stderr)
    # Qualified entities by label, to offer a label-variant its same-paper sibling.
    qualified: dict[tuple, list[str]] = {}
    for n in labels:
        if q := qualified_label(n):
            qualified.setdefault(label_parts(q[1]), []).append(n)

    doc_files = documents(http)
    chunks = read_json(Path(cfg.lightrag_env()["WORKING_DIR"]) / "kv_store_text_chunks.json")
    nodes = []
    for i, name in enumerate(names, 1):
        props, edges = fetch_node(http, name)
        nodes.append(
            {
                "name": name,
                "kind": kind_of.get(name) or classify(name) or "named",
                "entity_type": props.get("entity_type", ""),
                "description": props.get("description", ""),
                "degree": len(edges),
                "papers": group_by_paper(name, props, edges, doc_files, chunks),
            }
        )
        if i % 50 == 0:
            print(f"  {i}/{len(names)}", file=sys.stderr)

    generic_min = args.generic_min_papers
    nodes = [n for n in nodes if args.only or n["kind"] != "generic" or len(n["papers"]) >= generic_min]
    keys = {k for n in nodes for g in n["papers"] if (k := zotero_key(g["file_path"]))}
    citations = zotero_citations(cfg.zotero_dir, keys)
    files = zotero_files(cfg.zotero_dir, keys)
    metadata_issues = {}
    for n in nodes:
        for g in n["papers"]:
            key = zotero_key(g["file_path"])
            cite = citations.get(key) if key else None
            g["zotero_key"] = key
            g["citation"] = cite.text if cite and cite.text else citation_of_file(g["file_path"])
            g["warnings"] = list(cite.warnings) if cite else ["not found in Zotero; citation from the file name"]
            if g["warnings"]:
                metadata_issues[g["file_path"]] = g["warnings"]
            if n["kind"] == "label-variant":
                g["same_label_entities"] = same_label(n["name"], g["citation"], qualified)
            # "Reference [8]", "Theorem 2 Of Reference 41": the entry from this paper's bibliography.
            if CITATION_NUMBER_RE.search(n["name"]) and (nums := numbers_in(n["name"])):
                pdf = files.get(key) if key else None
                refs = references(str(pdf)) if pdf else {}
                g["cited_works"] = {num: refs.get(num, "(not found in the PDF's reference list)") for num in nums}

    write_json(
        args.out,
        {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "instance": str(cfg.home),
            "nodes": nodes,
            "metadata_issues": metadata_issues,
        },
    )
    multi = sum(1 for n in nodes if len(n["papers"]) > 1)
    print(
        f"wrote {args.out}: {len(nodes)} nodes ({multi} spanning several papers), "
        f"{sum(len(n['papers']) for n in nodes)} paper groups, {len(metadata_issues)} papers with metadata issues",
        file=sys.stderr,
    )
    for path, warnings in sorted(metadata_issues.items()):
        print(f"  metadata: {path[:90]}: {'; '.join(warnings)}", file=sys.stderr)


if __name__ == "__main__":
    main()
