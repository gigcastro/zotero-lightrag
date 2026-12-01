import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import citation_from_creators, classify, excerpt, is_label, label_parts  # noqa: E402
from plan_ops import PlanError, build_ops, summary  # noqa: E402

FRESE = "doc-" + "a" * 32
YANG = "doc-" + "b" * 32


def test_label_names():
    for name in ["Theorem 2", "Lemma 5.4", "Eq. (7)", "Equation (23)", "Eq. 8", "Figure 5", "Fig. 3a",
                 "Table IV", "Table II", "Section III-B", "Figure S1", "Appendix B", "Algorithm 1", "Case 2", "Eqs. (3)", "Appendix A.1"]:
        assert is_label(name), name
    for name in ["EqVIO", "EQVIO", "Theorem Proving", "Table Mountain", "Example", "Figure Eight",
                 "Lemma 4 (Frese 2005)", "SLAM Information Matrix", "Section", "Stepper Motor 2",
                 "Approximate Sparsity Of Marginalized SLAM Information Matrix (Frese 2005, Theorem 2)",
                 "tb-e6098e318df1779ee275656dc9dda6f0-0003"]:
        assert not is_label(name), name
    assert label_parts("Figure 5") == ("fig", "5")
    assert label_parts("Equation (7)") == ("eq", "7")


def test_citation_rule_and_warnings():
    assert citation_from_creators(("Frese",), "2005").text == "Frese 2005"
    assert citation_from_creators(("Seeber", "Haimovich"), "2022").text == "Seeber and Haimovich 2022"
    assert citation_from_creators(("Yang", "Geneva", "Huang"), "2023").text == "Yang et al. 2023"
    assert not citation_from_creators(("Frese",), "2005").warnings
    odd = citation_from_creators(("M. Dissanayaka P. Newman",), "2001")
    assert odd.warnings and "several authors" in odd.warnings[0]
    assert "no year in Zotero" in citation_from_creators(("Sebastian", "A", "B"), "").warnings


def test_excerpt_finds_the_label():
    text = "intro " * 200 + "By Theorem 2 the off-diagonal blocks decay exponentially." + " tail" * 200
    passage = excerpt(text, "Theorem 2", width=40)
    assert "Theorem 2 the off-diagonal" in passage and passage.startswith("...")
    assert excerpt("see Fig. 5 for the map", "Figure 5")
    assert excerpt("nothing here", "Lemma 4") is None


def _edge(neighbor, sids, weight=2.0, total=None):
    return {"neighbor": neighbor, "keywords": "k", "description": f"about {neighbor}", "weight": weight,
            "evidence_total": total if total is not None else len(sids), "source_ids": sids}


def _candidates():
    f1, f2, y1 = f"{FRESE}-chunk-001", f"{FRESE}-chunk-002", f"{YANG}-chunk-007"
    return {"nodes": [
        {"name": "Lemma 4", "papers": [
            {"doc_id": FRESE, "file_path": "Frese 2005 - A proof (94NJQINI).pdf", "citation": "Frese 2005",
             "source_ids": [f1, f2],
             "edges": [_edge("Landmark", [f1]), _edge("Theorem 2", [f2]), _edge("Shared Concept", [f1], 4.0, 2)]},
            {"doc_id": YANG, "file_path": "Yang et al. 2023 - Online (DJKEY123).pdf", "citation": "Yang et al. 2023",
             "source_ids": [y1],
             "edges": [_edge("IMU Intrinsics", [y1]), _edge("Shared Concept", [y1], 4.0, 2)]},
        ]},
        {"name": "Theorem 2", "papers": [
            {"doc_id": FRESE, "file_path": "Frese 2005 - A proof (94NJQINI).pdf", "citation": "Frese 2005",
             "source_ids": [f2], "edges": [_edge("Lemma 4", [f2])]},
        ]},
        {"name": "Eq. (52)", "papers": [
            {"doc_id": YANG, "file_path": "Yang et al. 2023 - Online (DJKEY123).pdf", "citation": "Yang et al. 2023",
             "source_ids": [y1], "edges": [_edge("IMU Intrinsics", [y1])]},
        ]},
    ]}


def _keep(doc, name):
    return {"doc_id": doc, "action": "keep", "new_name": name, "entity_type": "concept", "description": f"{name}."}


def _plan():
    return {"nodes": [
        {"name": "Lemma 4", "papers": [_keep(FRESE, "Landmark Coupling Decay Bound (Frese 2005, Lemma 4)"),
                                       _keep(YANG, "IMU Intrinsics Degenerate Motion (Yang et al. 2023, Lemma 4)")]},
        {"name": "Theorem 2", "papers": [_keep(FRESE, "Approximate Sparsity (Frese 2005, Theorem 2)")]},
        {"name": "Eq. (52)", "papers": [{"doc_id": YANG, "action": "drop"}]},
    ]}


def test_plan_becomes_rename_split_relink_delete_in_order():
    built = build_ops(_plan(), _candidates())
    paths = [op.path for op in built.ops]
    # rename the single-paper node, create the split parts, relink, delete the merged node, drop.
    assert paths[0] == "/graph/entity/edit"
    assert paths.count("/graph/entity/create") == 2
    assert paths.index("/graph/entity/delete") > max(i for i, p in enumerate(paths) if p == "/graph/relation/create")
    deletes = [op.body["entity_name"] for op in built.ops if op.path == "/graph/entity/delete"]
    assert deletes == ["Lemma 4", "Eq. (52)"]
    relations = {(op.body["source_entity"], op.body["target_entity"]): op.body["relation_data"]
                 for op in built.ops if op.path == "/graph/relation/create"}
    frese, yang = "Landmark Coupling Decay Bound (Frese 2005, Lemma 4)", "IMU Intrinsics Degenerate Motion (Yang et al. 2023, Lemma 4)"
    # The edge to another planned node points at that node's new name.
    assert (frese, "Approximate Sparsity (Frese 2005, Theorem 2)") in relations
    assert (yang, "IMU Intrinsics") in relations and (frese, "Landmark") in relations
    # Evidence and weight follow the paper; the weight never drops below the evidence count.
    shared_f, shared_y = relations[(frese, "Shared Concept")], relations[(yang, "Shared Concept")]
    assert shared_f["source_id"] == f"{FRESE}-chunk-001" and shared_f["weight"] == 2.0
    assert shared_y["file_path"].startswith("Yang") and shared_y["weight"] == 2.0
    created = [op.body for op in built.ops if op.path == "/graph/entity/create"]
    assert created[0]["entity_data"]["source_id"] == f"{FRESE}-chunk-001<SEP>{FRESE}-chunk-002"
    assert built.old_names == {"Lemma 4", "Theorem 2", "Eq. (52)"}
    assert summary(built)["POST /graph/relation/create"] == len(relations)


def test_edges_to_dropped_parts_are_not_recreated_and_merges_come_last():
    plan = _plan()
    plan["nodes"][0]["papers"][1] = {**_keep(YANG, "Yang Lemma Four (Yang et al. 2023, Lemma 4)"),
                                     "action": "merge_into", "merge_into": "Degenerate Motion"}
    plan["nodes"][1]["papers"][0] = {"doc_id": FRESE, "action": "drop"}
    built = build_ops(plan, _candidates())
    targets = {op.body["target_entity"] for op in built.ops if op.path == "/graph/relation/create"}
    assert "Theorem 2" not in targets and not any("Theorem 2" in t for t in targets)
    merges = [op for op in built.ops if op.path == "/graph/entities/merge"]
    last_edge = max(i for i, op in enumerate(built.ops) if op.path == "/graph/relation/create")
    assert len(merges) == 1 and built.ops.index(merges[0]) > last_edge
    assert built.ops[-1].path == "/graph/entity/delete"  # drops come last
    assert merges[0].body == {"entities_to_change": ["Yang Lemma Four (Yang et al. 2023, Lemma 4)"],
                                  "entity_to_change_into": "Degenerate Motion"}
    assert built.merge_targets == {"Degenerate Motion"}


@pytest.mark.parametrize("change, message", [
    (lambda p: p["nodes"][0]["papers"].pop(), "every paper group"),
    (lambda p: p["nodes"][1]["papers"][0].update(new_name="Theorem 2b"), "bad name"),
    (lambda p: p["nodes"][1]["papers"][0].update(new_name=p["nodes"][0]["papers"][0]["new_name"]), "used twice"),
    (lambda p: p["nodes"][0]["papers"][0].update(description=""), "description is required"),
    (lambda p: p["nodes"].append({"name": "Lemma 99", "papers": []}), "not in the candidates"),
])
def test_bad_plans_are_refused(change, message):
    plan = _plan()
    change(plan)
    with pytest.raises(PlanError, match=message):
        build_ops(plan, _candidates())


def test_deferred_saves_record_storages_and_restore_lightrag():
    import lightrag.utils_graph as ug
    from apply_plan import DeferredSaves

    original = (ug._persist_graph_updates, ug._commit_graph_or_raise)
    graph, vdb = object(), object()
    with DeferredSaves() as saves:
        assert ug._persist_graph_updates is not original[0]
        asyncio.run(ug._persist_graph_updates(entities_vdb=vdb, chunk_entity_relation_graph=graph, context="x"))
        asyncio.run(ug._commit_graph_or_raise(graph, "y"))
        assert saves.storages == {"entities_vdb": vdb, "chunk_entity_relation_graph": graph}
        assert saves.calls == 2
        with pytest.raises(RuntimeError, match="two different"):
            asyncio.run(ug._commit_graph_or_raise(object(), "z"))
    assert (ug._persist_graph_updates, ug._commit_graph_or_raise) == original


def test_single_paper_rename_may_keep_its_description():
    plan = _plan()
    del plan["nodes"][1]["papers"][0]["description"]  # Theorem 2: one paper
    built = build_ops(plan, _candidates())
    edit = next(op for op in built.ops if op.path == "/graph/entity/edit")
    assert edit.body["updated_data"] == {"entity_name": "Approximate Sparsity (Frese 2005, Theorem 2)", "entity_type": "concept"}
    del plan["nodes"][0]["papers"][0]["description"]  # Lemma 4: split from two papers
    with pytest.raises(PlanError, match="description is required"):
        build_ops(plan, _candidates())


def test_bad_name_kinds():
    cases = {
        "label": ["Theorem 2", "Fig. 5", "Eq. (7)", "Table IV"],
        "label-variant": ["Figure 3B", "Fig. 3(a)", "Table 2 Parameters", "Theorem 2 (Information Matrix Sparsity)",
                          "Equations (5) And (6)", "Algorithm 1 (GPFOL)", "Table IV Results", "Section IV-B Experiments"],
        "generic": ["Accompanying Table", "Figure Caption", "Results Table", "Comparison Table", "Panel A", "Caption", "Table",
                    "Color Bar", "Colorbar", "Colour Bar", "Legend"],
        "self-reference": ["Proposed Method", "Proposed System", "Our Approach", "The Proposed Framework",
                           "Proposed Estimator", "This Paper", "Authors", "The Authors"],
        None: ["Z Axis", "X-Axis", "Bar Chart Data", "Proposed Method For Blastocyst Grading", "Author Identification", "New York", "Network Design",
               "Image Segmentation", "Graph SLAM", "Image Plane", "Table Mountain", "Figure Eight", "Step Response",
               "Case Study", "Example Images", "Section Context", "Problem Formulation", "Stepper Motor 2", "EqVIO",
               "Lemma 4 (Frese 2005)", "im-9835eb9c44f12ea2db7c12f064c0c6f0-0012",
               "Approximate Sparsity Of Marginalized SLAM Information Matrix (Frese 2005, Theorem 2)",
               "Lemma 4 Per-Term Landmark Coupling Bound (Frese 2005, Equation (23))",
               "WildUAV Per-Class Segmentation IoU Table (Blaga and Nedevschi 2024)"],
    }
    for kind, names in cases.items():
        for name in names:
            assert classify(name) == kind, (name, classify(name), kind)


def test_excerpt_for_variants_and_generic_names():
    text = "x " * 300 + "As shown in Fig. 3(a), the drift grows. The accompanying table lists errors." + " y" * 300
    assert "Fig. 3(a)" in excerpt(text, "Fig. 3(a)", width=20)
    assert "accompanying table" in excerpt(text, "Accompanying Table", width=20)


def test_new_names_of_any_bad_kind_are_refused():
    for bad in ("Figure 3B", "Results Table", "Theorem 2 (Main Result)"):
        plan = _plan()
        plan["nodes"][1]["papers"][0]["new_name"] = bad
        with pytest.raises(PlanError, match="bad name"):
            build_ops(plan, _candidates())


# Each repair kind -> a phrase of its prevention rule in the extraction profile.
PREVENTION = {
    "label": "Never name an entity only by an in-document label",
    "label-variant": "The same applies to panels and sub-figures",
    "citation-number": "Never name an entity by a citation number",
    "local-id": "Never name an entity by the paper's own identifier",
    "generic": "Never name an entity by a generic reference to a part of the document",
    "self-reference": "Never name an entity by how the paper refers to its own contribution",
}


def test_every_kind_has_a_prevention_rule():
    """A repair kind without a rule in zotero-papers.yml would come back with the next ingest."""
    import yaml
    from common import KINDS

    profile = Path(__file__).resolve().parents[3] / "src/zotero_lightrag/prompts/entity_type/zotero-papers.yml"
    guidance = yaml.safe_load(profile.read_text())["entity_types_guidance"]
    assert set(PREVENTION) == set(KINDS), "add the new kind's prevention rule to PREVENTION and the profile"
    for kind, phrase in PREVENTION.items():
        assert phrase in guidance, f"{kind}: no prevention rule in {profile.name}"
    assert "do not extract its layout as entities" in guidance


def test_local_ids_citation_numbers_and_section_titles():
    from common import classify

    for name in ["Model A", "Model1", "Class 3", "Stage 2", "Seq4", "Seq00", "Dataset 2", "Group II", "RQ1",
                 "Exp#1", "PartA", "Robot i", "Hypothesis (29)", "Class 3 Embryo Saliency Map",
                 "Dataset 1: Simulated Propeller", "Variant 2 No Initial Readvancing", "Variant D_S5",
                 "Variant D_{S_5}"]:
        assert classify(name) == "local-id", name
    for name in ["Reference [8]", "Paper [93]", "Method [16]", "Chen et al. [58]", "Reference 30",
                 "Reference [8, Lemma V.3]", "Marginalization Strategy of Reference [17]"]:
        assert classify(name) == "citation-number", name
    for name in ["Ablation Study", "Discussion", "Background", "Supplementary Material", "Simulation Results"]:
        assert classify(name) == "generic", name
    assert classify("Present Survey") == "self-reference"
    assert classify("Figures 11 and 12") == "label-variant" and classify("Tables 5–7") == "label"
    assert classify("Theorem 2 Of Reference 41") == "label-variant"
    # Real names, metrics, math and standard schemes stay.
    for name in ["mAP50", "Model Predictive Control", "Model Parameters", "Camera X-Axis Translation",
                 "Stage III-IV Endometriosis", "Part 107 Certified Remote Pilot", "Grade 3 Blastocyst",
                 "Gradient Mask [1, 0, -1]", "Eigenvalue Interval [1, 1+3/ω]", "Interval [0, 1]", "Sensors",
                 "Sensors 2023 Survey", "Regions Of Interest", "Ablation Study Of RT-DETR Encoder",
                 "ResNet-50 Day-5 Blastocyst Classifier (Loewke et al. 2022, Model A)",
                 "IMU Preintegration On Manifold (Forster et al. 2017)", "KITTI Odometry Sequence 00"]:
        assert classify(name) is None, name


def test_bibliography_entries_and_numbers():
    from bibliography import _parse, numbers_in

    ieee = "text [8] here\nR EFERENCES\n[1] F. Lu and E. Milios, Globally consistent range scan alignment, 1997.\n" \
           "[2] W. Press et al., Numerical Recipes,\n12. edition, 1992.\n[3] T. Bailey, SLAM part II, 2006.\n"
    refs = _parse(ieee)
    assert refs["1"].startswith("F. Lu and E. Milios") and "12. edition" in refs["2"] and refs["3"].startswith("T. Bailey")
    # MDPI in -layout mode: numbers and entries on the same line.
    mdpi = "References\n1.    Dhiman, N.K.; Deodhare, D. Where Am I? Sadhana 2015.\n2.    Saeedi, S.; Paull, L. Multiple Robot SLAM. 2011.\n"
    assert _parse(mdpi)["2"].startswith("Saeedi, S.")
    assert numbers_in("Reference [8, Lemma V.3]") == ["8"] and numbers_in("Theorem 2 Of Reference 41") == ["41"]
    assert numbers_in("Studies [3–5]") == ["3", "4", "5"] and numbers_in("Works [3], [7]") == ["3", "7"]


def test_excerpts_for_citation_numbers_and_local_ids():
    from common import excerpt

    text = "We compare with [8, 12] and Model A (ResNet-50). Results for Seq 4 follow."
    assert "[8, 12]" in excerpt(text, "Reference [8]", 10)
    assert "Model A" in excerpt(text, "Model A", 5)
    assert "Seq 4" in excerpt(text, "Seq4", 5)
    assert excerpt(text, "Reference [9]") is None
