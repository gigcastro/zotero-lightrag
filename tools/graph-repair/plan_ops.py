"""Turn a naming plan into the LightRAG graph-API calls that carry it out.

Pure functions, no LightRAG import: what apply_plan.py runs and what --dry-run
prints. Inputs:

candidates.json (find_labels.py): per label-only node, its evidence grouped by
paper: chunk ids, edges and the paper's citation.

plan.json (the naming pass): per node, one decision per paper group::

    {"nodes": [{"name": "Theorem 2", "papers": [
        {"doc_id": "doc-...", "action": "keep",
         "new_name": "Approximate Sparsity Of ... (Frese 2005, Theorem 2)",
         "entity_type": "concept", "description": "..."},
        {"doc_id": "doc-...", "action": "merge_into", "merge_into": "Existing Entity",
         "new_name": "...", "entity_type": "...", "description": "..."},
        {"doc_id": "doc-...", "action": "drop"}]}]}

How each node is carried out:

- one paper: ``keep`` renames it in place (/graph/entity/edit), which moves its
  edges, vectors and chunk tracking; ``merge_into`` rewrites its description,
  then merges it into the target (/graph/entities/merge); ``drop`` deletes it.
- several papers: one new entity per kept paper (/graph/entity/create) with
  that paper's chunks as evidence, each old edge re-created against the paper
  its evidence comes from (/graph/relation/create), then the old node is
  deleted with its edges (/graph/entity/delete). ``merge_into`` groups are
  created the same way and merged into their target at the end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from common import SEP, classify

ACTIONS = ("keep", "merge_into", "drop")


class PlanError(ValueError):
    pass


@dataclass
class Op:
    method: str
    path: str
    body: dict
    note: str = ""

    def to_dict(self) -> dict:
        return {"method": self.method, "path": self.path, "body": self.body, "note": self.note}


@dataclass
class Built:
    ops: list[Op] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    new_names: set[str] = field(default_factory=set)  # must not exist before the run
    old_names: set[str] = field(default_factory=set)  # must exist before the run
    merge_targets: set[str] = field(default_factory=set)  # existing entities, or names the plan creates
    merged_away: set[str] = field(default_factory=set)  # names that end up merged into a target


def _decisions(plan: dict, candidates: dict) -> dict[str, tuple[dict, dict[str, dict]]]:
    """name -> (candidate node, doc_id -> decision), validated."""
    by_name = {n["name"]: n for n in candidates["nodes"]}
    out, seen_new = {}, {}
    for entry in plan["nodes"]:
        name = entry["name"]
        node = by_name.get(name)
        if node is None:
            raise PlanError(f"'{name}' is not in the candidates file")
        if name in out:
            raise PlanError(f"'{name}' appears twice in the plan")
        groups = {g["doc_id"]: g for g in node["papers"]}
        decisions = {d["doc_id"]: d for d in entry["papers"]}
        if set(decisions) != set(groups):
            raise PlanError(
                f"'{name}': the plan must decide every paper group "
                f"(missing {sorted(set(groups) - set(decisions))}, unknown {sorted(set(decisions) - set(groups))})"
            )
        for doc, d in decisions.items():
            action = d.get("action")
            if action not in ACTIONS:
                raise PlanError(f"'{name}' / {doc}: action must be one of {ACTIONS}, got {action!r}")
            if action == "drop":
                continue
            new = (d.get("new_name") or "").strip()
            if not new or not (d.get("entity_type") or "").strip():
                raise PlanError(f"'{name}' / {doc}: new_name and entity_type are required")
            # A single-paper node's description is already about that paper: it may be kept.
            if len(groups) > 1 and not (d.get("description") or "").strip():
                raise PlanError(f"'{name}' / {doc}: a description is required for a part split from several papers")
            if bad := classify(new):
                raise PlanError(f"'{name}' / {doc}: new name '{new}' is still a bad name ({bad})")
            if action == "merge_into" and not (d.get("merge_into") or "").strip():
                raise PlanError(f"'{name}' / {doc}: merge_into needs a target entity name")
            if new in seen_new:
                raise PlanError(f"new name '{new}' used twice ('{seen_new[new]}' and '{name}')")
            seen_new[new] = name
        out[name] = (node, decisions)
    return out


def _updates(d: dict, **extra) -> dict:
    """Fields an /graph/entity/edit sets: the description only when the plan gives one."""
    updates = {**extra, "entity_type": d["entity_type"]}
    if (d.get("description") or "").strip():
        updates["description"] = d["description"]
    return updates


def _weight(edge: dict, sources: list[str]) -> float:
    """The edge's weight in proportion to the evidence this paper keeps; never
    below its number of sources (LightRAG's evidence floor)."""
    total, n = edge.get("evidence_total") or 0, len(sources)
    weight = float(edge.get("weight") or 1.0)
    if not n:
        return weight
    if total and n < total:
        weight = weight * n / total
    return round(max(weight, float(n)), 4)


def build_ops(plan: dict, candidates: dict) -> Built:
    decided = _decisions(plan, candidates)
    built = Built()
    single = {n: v for n, v in decided.items() if len(v[0]["papers"]) == 1}
    multi = {n: v for n, v in decided.items() if len(v[0]["papers"]) > 1}
    built.old_names = set(decided)

    def resolve(neighbor: str, doc: str) -> str | None:
        """The neighbor's name once the plan has run, for an edge from paper ``doc``."""
        if neighbor not in decided:
            return neighbor
        node, decisions = decided[neighbor]
        if len(node["papers"]) == 1:
            d = next(iter(decisions.values()))
            return {"keep": d.get("new_name"), "merge_into": neighbor, "drop": None}[d["action"]]
        d = decisions.get(doc)
        if d is None:
            built.warnings.append(f"edge to '{neighbor}' from {doc}: '{neighbor}' has no group for that paper; skipped")
            return None
        return None if d["action"] == "drop" else d["new_name"]

    # 1. Single-paper nodes: rename in place, or prepare their merge.
    for name, (node, decisions) in sorted(single.items()):
        d = next(iter(decisions.values()))
        if d["action"] == "keep":
            built.new_names.add(d["new_name"])
            built.ops.append(Op("POST", "/graph/entity/edit", {
                "entity_name": name,
                "updated_data": _updates(d, entity_name=d["new_name"]),
                "allow_rename": True, "allow_merge": False,
            }, f"rename '{name}'"))
        elif d["action"] == "merge_into":
            built.merge_targets.add(d["merge_into"])
            built.ops.append(Op("POST", "/graph/entity/edit", {
                "entity_name": name,
                "updated_data": _updates(d),
            }, f"describe '{name}' before merging it into '{d['merge_into']}'"))

    # 2. Several papers: one new entity per kept paper.
    for name, (node, decisions) in sorted(multi.items()):
        for g in node["papers"]:
            d = decisions[g["doc_id"]]
            if d["action"] == "drop":
                continue
            if d["action"] == "merge_into":
                built.merge_targets.add(d["merge_into"])
            built.new_names.add(d["new_name"])
            built.ops.append(Op("POST", "/graph/entity/create", {
                "entity_name": d["new_name"],
                "entity_data": {
                    "entity_type": d["entity_type"], "description": d["description"],
                    "source_id": SEP.join(g["source_ids"]), "file_path": g["file_path"],
                },
            }, f"split '{name}' -> {g['citation']}"))

    # 3. Their edges, each against the paper its evidence comes from.
    created: set[frozenset] = set()
    for name, (node, decisions) in sorted(multi.items()):
        for g in node["papers"]:
            d = decisions[g["doc_id"]]
            if d["action"] == "drop":
                continue
            for edge in g["edges"]:
                target = resolve(edge["neighbor"], g["doc_id"])
                if target is None or target == d["new_name"]:
                    continue
                pair = frozenset((d["new_name"], target))
                if pair in created:
                    continue
                created.add(pair)
                sources = edge["source_ids"]
                built.ops.append(Op("POST", "/graph/relation/create", {
                    "source_entity": d["new_name"], "target_entity": target,
                    "relation_data": {
                        "description": edge["description"] or f"{d['new_name']} relates to {target}.",
                        "keywords": edge["keywords"],
                        "source_id": SEP.join(sources),
                        "file_path": g["file_path"],
                        "weight": _weight(edge, sources),
                    },
                }, f"edge of '{name}' ({g['citation']})"))

    # 4. The old multi-paper nodes go, with their edges.
    for name in sorted(multi):
        built.ops.append(Op("DELETE", "/graph/entity/delete", {"entity_name": name}, f"remove merged '{name}'"))

    # 5. Merges into existing entities.
    for name, (node, decisions) in sorted(decided.items()):
        for g in node["papers"]:
            d = decisions[g["doc_id"]]
            if d["action"] != "merge_into":
                continue
            source = name if len(node["papers"]) == 1 else d["new_name"]
            built.ops.append(Op("POST", "/graph/entities/merge", {
                "entities_to_change": [source], "entity_to_change_into": d["merge_into"],
            }, f"merge '{source}' into '{d['merge_into']}'"))

    # 6. Dropped single-paper nodes.
    for name, (node, decisions) in sorted(single.items()):
        if next(iter(decisions.values()))["action"] == "drop":
            built.ops.append(Op("DELETE", "/graph/entity/delete", {"entity_name": name}, f"drop '{name}'"))

    # A merge target is either an existing entity or a name this plan creates
    # (merges run after every create). It must not be a part that is merged away.
    built.merged_away = {d["new_name"] for _, decisions in decided.values() for d in decisions.values()
                         if d["action"] == "merge_into"}
    loops = built.merge_targets & built.merged_away
    if loops:
        raise PlanError(f"merge targets that are themselves merged into something else: {sorted(loops)}")
    return built


def summary(built: Built) -> dict[str, int]:
    counts: dict[str, int] = {}
    for op in built.ops:
        key = f"{op.method} {op.path}"
        counts[key] = counts.get(key, 0) + 1
    return counts
