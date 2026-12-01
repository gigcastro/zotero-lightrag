"""Queries that suffer from label-only entities, measured before and after a repair.

    python tools/graph-repair/noise_queries.py --home <instance> --out before.json
    python tools/graph-repair/noise_queries.py --compare before.json after.json

Each query goes to /query/data with its keywords given, so LightRAG makes no
LLM call; only the local embedding model and reranker run. Measured per query:

- off-topic chunks: chunks from papers other than the ones the question is about;
- off-topic evidence in entities and relations: the share of their source papers
  that are not the expected ones (a node merging two papers counts half);
- mixed entities: entities whose evidence spans an expected and an unexpected paper;
- label-only entities in the context.

And on the graph file, for cross-topic entity pairs: the shortest path, and
whether it runs through a label-only node.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import classify, is_label, read_json, split_sep, write_json  # noqa: E402

QUERIES = [
    {
        "id": "Q1",
        "question": "What do Lemmas 3-6 prove about the decay of landmark coupling in the SLAM information matrix?",
        "ll_keywords": ["Lemma 4", "Lemma 5", "landmark coupling", "exponential decay"],
        "hl_keywords": ["approximate sparsity", "SLAM information matrix"],
        "expected": ["Frese 2005"],
    },
    {
        "id": "Q2",
        "question": "Which degenerate motions make IMU intrinsics unobservable, according to the lemmas of Yang et al.?",
        "ll_keywords": ["Lemma 4", "degenerate motion", "IMU intrinsics"],
        "hl_keywords": ["observability", "self-calibration"],
        "expected": ["Yang et al. 2023"],
    },
    {
        "id": "Q3",
        "question": "What does Theorem 2 establish about the SLAM map covariance, and how does it differ from Frese's Theorem 2?",
        "ll_keywords": ["Theorem 2", "map covariance", "convergence"],
        "hl_keywords": ["SLAM convergence", "information matrix sparsity"],
        "expected": ["Frese 2005", "Dissanaya"],
    },
    {
        "id": "Q4",
        "question": "What worst-case accuracy does the optimal robust exact differentiator achieve?",
        "ll_keywords": ["Theorem 5.1", "robust exact differentiator", "worst-case accuracy"],
        "hl_keywords": ["sliding-mode differentiation"],
        "expected": ["Seeber and Haimovich 2022"],
    },
    {
        "id": "Q5",
        "question": "How does the equivariant filter define its error dynamics?",
        "ll_keywords": ["Lemma 5.2", "equivariant error", "linearisation"],
        "hl_keywords": ["equivariant filter"],
        "expected": ["van Goor and Mahony 2021"],
    },
    {
        "id": "Q6",
        "question": "Is there a connection between IVF embryo grading and ocean-wave radar measurement?",
        "ll_keywords": ["Figure 5", "Embryoscope", "ocean wave radar"],
        "hl_keywords": ["embryo grading", "ocean wave measurement"],
        "expected": [],  # no paper covers both: everything is cross-topic by design
        "paths": [["Embryoscope", "Ocean Wave"], ["Embryoscope", "K-Band Radar"]],
    },
    {
        "id": "Q7",
        "question": "How does MINS relate to a delayed marginalization fusion scheme, and how does it handle out-of-order measurements?",
        "ll_keywords": ["MINS", "out-of-order measurements", "delayed marginalization", "IMU pose interpolation"],
        "hl_keywords": ["multi-sensor fusion", "delayed measurements"],
        "expected": ["Lee et al. 2023"],
    },
    # Self-references: "Proposed Method" merged four papers' contributions.
    {
        "id": "Q8",
        "question": "What occupancy grid mapping method do Sodhi et al. propose, and how does its update cost scale with submaps?",
        "ll_keywords": ["Proposed Method", "occupancy grid mapping", "submaps", "update time"],
        "hl_keywords": ["online mapping", "loop closure"],
        "expected": ["Sodhi et al. 2019"],
        "paths": [["Ordinal Cross-Entropy Loss Function", "VOG Map"]],
    },
    {
        "id": "Q9",
        "question": "How does the proposed texture-based method segment the inner cell mass and trophectoderm of blastocysts?",
        "ll_keywords": ["Proposed Method", "trophectoderm segmentation", "inner cell mass", "texture"],
        "hl_keywords": ["blastocyst segmentation"],
        "expected": ["Saeedi et al. 2017"],
        "paths": [["Kalibr", "Inner Cell Mass"]],
    },
    {
        "id": "Q10",
        "question": "How does the proposed online self-calibration estimator compare with Kalibr?",
        "ll_keywords": ["Proposed Method", "Proposed System", "Kalibr", "calibration"],
        "hl_keywords": ["online self-calibration", "visual-inertial navigation"],
        "expected": ["Yang et al. 2023"],
        "paths": [["Ordinal Cross-Entropy Loss Function", "Kalibr"]],
    },
    # Citation numbers: "Reference [8]" is another work in each of four papers.
    {
        "id": "Q11",
        "question": "Which earlier works does the equivariant filter for visual-inertial odometry build on?",
        "ll_keywords": ["Reference [8]", "Equivariant Filter", "EqF", "prior work"],
        "hl_keywords": ["equivariant systems theory", "visual-inertial odometry"],
        "expected": ["van Goor and Mahony 2021"],
        "paths": [["Equivariant Output Approximation",
                   "Geometric Double Sum Bound For Separated Index Sets (Frese 2005, Lemma 6)"]],
    },
    # Paper-local identifiers: Yang et al.'s Seq1-Seq8 merged with WildUAV's.
    {
        "id": "Q12",
        "question": "On which sequences did Yang et al. evaluate online IMU intrinsic calibration, and with what errors?",
        "ll_keywords": ["Seq1", "Seq3", "Seq4", "IMU intrinsics", "calibration error"],
        "hl_keywords": ["online self-calibration", "visual-inertial navigation"],
        "expected": ["Yang et al. 2023"],
        "paths": [["Imu1 Through Imu5", "Sunny Synthetic Drone Dataset"]],
    },
    # Section titles: "Ablation Study" merged eight papers' ablations.
    {
        "id": "Q13",
        "question": "What did the ablation study of the synthetic drone segmentation dataset show?",
        "ll_keywords": ["Ablation Study", "synthetic drone dataset", "semantic segmentation"],
        "hl_keywords": ["ablation analysis", "aerial image segmentation"],
        "expected": ["Blaga and Nedevschi 2024"],
        "paths": [["Linear Projection T",
                   "Synthetic Forest Segmentation Under Sunny And Overcast Lighting (Blaga and Nedevschi 2024, Table IV)"],
                  ["Automated Algorithm", "Online Consistent Occupancy Grid Mapping With Submaps (Sodhi et al. 2019)"]],
    },
    # Paper-local identifiers: two papers' "Stage N" and "Class N".
    {
        "id": "Q14",
        "question": "How does EmbryosFormer classify embryo cell stages?",
        "ll_keywords": ["Stage 1", "Stage 2", "Class 4", "embryo cell stage"],
        "hl_keywords": ["embryo development stage classification"],
        "expected": ["Nguyen et al."],
        "paths": [["ESOD", "Grade 3 Blastocyst"]],
    },
]


def papers(file_path: str | None) -> list[str]:
    return split_sep(file_path)


def expected_share(file_paths: list[str], expected: list[str]) -> float | None:
    """Share of the papers that are NOT expected; None if there are none."""
    if not file_paths:
        return None
    off = sum(1 for f in file_paths if not any(e in f for e in expected))
    return off / len(file_paths)


def measure(response: dict, expected: list[str]) -> dict:
    data = response.get("data", response)
    chunks, entities, relations = data.get("chunks", []), data.get("entities", []), data.get("relationships", [])

    def off_rate(items):
        shares = [s for s in (expected_share(papers(i.get("file_path")), expected) for i in items) if s is not None]
        return round(sum(shares) / len(shares), 3) if shares else None

    chunk_papers = [c.get("file_path", "") for c in chunks]
    mixed = [
        e["entity_name"] for e in entities
        if 0 < (expected_share(papers(e.get("file_path")), expected) or 0) < 1
    ]
    return {
        "chunks": len(chunks),
        "off_topic_chunks": sum(1 for f in chunk_papers if not any(e in f for e in expected)),
        "entities": len(entities),
        "entity_off_topic_evidence": off_rate(entities),
        "relations": len(relations),
        "relation_off_topic_evidence": off_rate(relations),
        "mixed_entities": mixed,
        "label_entities": [e["entity_name"] for e in entities if classify(e["entity_name"])],
        "chunk_papers": sorted({f.split(" - ")[0] for f in chunk_papers}),
    }


def graph_paths(graphml: Path, pairs: list[list[str]]) -> list[dict]:
    import networkx as nx

    g = nx.read_graphml(graphml)
    out = []
    for a, b in pairs:
        if a not in g or b not in g:
            out.append({"pair": [a, b], "path": None, "note": "entity missing"})
            continue
        try:
            path = nx.shortest_path(g, a, b)
        except nx.NetworkXNoPath:
            out.append({"pair": [a, b], "path": None, "note": "no path"})
            continue
        hubs = [n for n in path[1:-1] if classify(n) or len({f.split(" - ")[0] for f in split_sep(g.nodes[n].get("file_path"))}) > 3]
        out.append({"pair": [a, b], "length": len(path) - 1, "path": path, "label_or_hub_nodes": hubs})
    return out


def run(home: Path, out: Path) -> None:
    from zotero_lightrag.config import Config

    cfg = Config.load(home)
    headers = {"X-API-Key": cfg.api_key} if cfg.api_key else {}
    http = httpx.Client(base_url=cfg.base_url, headers=headers, timeout=600)
    graphml = Path(cfg.lightrag_env()["WORKING_DIR"]) / "graph_chunk_entity_relation.graphml"
    results = []
    for q in QUERIES:
        body = {
            "query": q["question"], "mode": "mix",
            "ll_keywords": q["ll_keywords"], "hl_keywords": q["hl_keywords"],
            "include_references": True, "include_chunk_content": False,
        }
        response = http.post("/query/data", json=body).raise_for_status().json()
        result = {"id": q["id"], "question": q["question"], **measure(response, q["expected"])}
        if q.get("paths"):
            result["paths"] = graph_paths(graphml, q["paths"])
        results.append(result)
        print(f"{q['id']}: {result['off_topic_chunks']}/{result['chunks']} off-topic chunks, "
              f"entity off-topic evidence {result['entity_off_topic_evidence']}, "
              f"{len(result['mixed_entities'])} mixed, {len(result['label_entities'])} label-only", file=sys.stderr)
    write_json(out, {"instance": str(cfg.home), "results": results})


def compare(before: Path, after: Path) -> None:
    a = {r["id"]: r for r in read_json(before)["results"]}
    b = {r["id"]: r for r in read_json(after)["results"]}
    rows = [("query", "off-topic chunks", "entity off-topic evidence", "relation off-topic evidence", "mixed entities", "label-only entities")]
    for qid in a:
        x, y = a[qid], b.get(qid, {})
        rows.append((
            qid,
            f"{x['off_topic_chunks']}/{x['chunks']} -> {y.get('off_topic_chunks')}/{y.get('chunks')}",
            f"{x['entity_off_topic_evidence']} -> {y.get('entity_off_topic_evidence')}",
            f"{x['relation_off_topic_evidence']} -> {y.get('relation_off_topic_evidence')}",
            f"{len(x['mixed_entities'])} -> {len(y.get('mixed_entities', []))}",
            f"{len(x['label_entities'])} -> {len(y.get('label_entities', []))}",
        ))
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
    for qid in a:
        for p, q in zip(a[qid].get("paths", []), b.get(qid, {}).get("paths", [])):
            print(f"{qid} path {p['pair']}: {p.get('length')} via {p.get('label_or_hub_nodes')} -> "
                  f"{q.get('length')} via {q.get('label_or_hub_nodes')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.home and args.out:
        run(args.home, args.out)
    else:
        parser.error("--home and --out, or --compare BEFORE AFTER")


if __name__ == "__main__":
    main()
