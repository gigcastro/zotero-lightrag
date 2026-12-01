# Pending graph issues

What the three repair rounds of 2026-11-30 found but did not fix. Each item names the entities as they are in
the live graph after round 3. Check an item off by fixing it, or by deciding to leave it, and say which.

## State after round 3

- `find_labels.py` finds 0 entities of each of the six kinds (`label`, `label-variant`, `citation-number`,
  `local-id`, `generic`, `self-reference`).
- **Backups**, in `~/.local/share/zotero-lightrag-backups/`:

  | File | What it holds |
  |---|---|
  | `2026-11-30-pre-label-fix.tar.gz` | The graph as LightRAG built it. **Never delete.** |
  | `2026-11-30-round1-live-before-round2-swap.tar.gz` | The graph after round 1 |
  | `2026-11-30-round2-live-before-round3-swap.tar.gz` | The graph after round 2 |
  | `repair-plans/round{1,2,3}/` | Each round's plan, apply log and candidates. Round 3 also has its query measurements. |

  The two intermediate archives (≈950 MB each) can be deleted once the live graph is trusted.

## 1. One thing, several names: the deferred problem

These are entities of the same object that LightRAG did not merge because their names differ. No repair kind
covers them yet. Merging means `/graph/entities/merge` into the qualified or most-connected one. A detector
could look for an author surname plus year, or a shared acronym, within one paper's entities.

### Cited works: an old unqualified entity next to the qualified one from round 3

| Unqualified entities still in the graph | Qualified entity from round 3 |
|---|---|
| `Cadena et al. (2016)`, `Past, Present, and Future of SLAM` | `Past, Present And Future Of SLAM Survey (Cadena et al. 2016)` |
| `Benchmark Comparison Of Monocular VIO For Flying Robots`, `Delmerico And Scaramuzza Benchmark` | `Monocular VIO Benchmark Comparison For Flying Robots (Delmerico and Scaramuzza 2018)` |
| `Information Gain-Based Exploration Using Rao-Blackwellized Particle Filters`, `Stachniss et al. (2005)` | `… (Stachniss et al. 2005)` |
| `Lluvia et al.`, `Lluvia et al. Survey` | `Active Mapping And Robot Exploration Survey (Lluvia et al. 2021)` |
| `Santos Filho et al., 2012`, `Filho et al.` | `Semi-Automatic Grading Of Human Blastocyst Microscope Images (Santos Filho et al. 2012)` |
| `Dalal And Triggs Research` | `Finding People In Images And Videos HOG Thesis (Dalal 2006)` |
| `DSO`, `Direct Sparse Odometry` | each other, and the related `DSO Keyframe Marginalization Strategy (Engel et al. 2018)` |
| `Earlier EqF Work` | `Equivariant Filter For Visual Inertial Odometry (van Goor and Mahony 2021)` (see §3) |

Also unresolved:
- `Barrau And Bonnabel`, `B. Yamauchi` and `Suresh et al.` (type person) stand for works that now have
  qualified entities.
- **Same author and year, different works. Do not merge these:**
  - `Batinović et al. 2020` (Ahmed [98]) is not `Batinovic et al. 2021` (Placed [64]);
  - the cited `Qin et al. 2019` (Ahmed [93]) is not the existing `Qin et al. 2019` (VINS-Fusion);
  - the cited `Meng et al. 2017` (Ahmed [89]) is not the `Meng et al. 2017` entities from MINS.

### Inside one paper

- **Sodhi et al. 2019:** `Proposed Online Occupancy Map` (22 edges), `Proposed Online Occupancy Grid Map` and
  `Online Occupancy Mapping Method`. All three are `Online Consistent Occupancy Grid Mapping With Submaps (Sodhi
  et al. 2019)`.
- **32 names that start with "Proposed" or "Our":**
  - Most of them: `Proposed Online Calibration Method` (74 edges), `Proposed VIO`, `Proposed Robust Exact
    Differentiator`, `Proposed Optimal Robust Exact Differentiator`, `Proposed Sample-Based Robust Exact
    Differentiator`, `Proposed Differentiator`, …
  - Run-level and ambiguous ones: `Proposed Method Runs`, `Proposed System Runs`, `Proposed Method (imu6)`,
    `OUR`.

  None merges two papers today, but each one describes a paper's contribution under a second name. This is the
  same problem as the self-reference kind, without the generic noun. **Prevention** is partly in place: the
  self-reference rule says to attach every reference to the one named entity.
- **Image entities duplicating qualified panels:**
  - `Winter Thermal Image Grazing Deer` = `Winter Thermal Image Of Grazing Deer (Zhou, Figure 20(a))`;
  - `Inverse Depth SLAM Top-Down Map Frame 11` = `… (Civera et al. 2012, Fig. 10(a))`;
  - `Raw Infrared Thermal Deer Image` = `… (Zhou, Figure 17(a))`.
- **Sodhi et al. 2019:** `Simulated Underwater Pilings Environment` = `Simulated Underwater Pilings Mapping
  Dataset (Sodhi et al. 2019, Dataset 2)`.
- **Range entities overlap their single-item entities.**
  - Each kept on purpose, since its evidence differs:
    - `Figures 11 and 12` (Lee), `Figures 12–14` (Rančić), `Figures 17 and 18` (O'Callaghan), `Figures 23
      and 24`, `Figures 25, 26 And 27` (Yang);
    - Jadidi's Tables I and II and Zhu's Tables II and III;
    - Lee's `Eqs. (98)–(100)` and `Eqs. (98)–(99)`.
  - Gardner grades: Kragh's `Gardner Blastocyst Quality Grade A/B/C` and Chen's `Gardner Inner Cell
    Mass Grade A/B/C` are named separately, because Kragh uses one scale for both ICM and TE. They could be one
    entity per letter.

## 2. Names or descriptions that may be wrong

All need a check against the paper:
- **`Global Rigidity From 2-Hop Rigid Subframeworks (Presenza et al. 2021, Theorem 4.2)`:** the theorem covers
  subframeworks of any extent. "2-Hop" may be wrong. Suggested name: `Subframework-Based Infinitesimal Rigidity
  Condition (Presenza et al. 2021, Theorem 4.2)`.
- **`VI-Rig Planar Motion Calibration Divergence (Yang et al. 2023, Figure 23)`:** the caption text near it is
  about temporal calibration converging. Either the name or the description is wrong.
- **Civera et al. 2012, Eq. (11) and Eq. (12)** (from round 1): their descriptions may be swapped.
- **`Equation Contributing To New Log-Odds Value l_new (Sebastian et al., Eq. 7)`:** a vague round-1 name.
  Something like `Additive Log-Odds Occupancy Update Term (Sebastian et al., Eq. 7)`.
- **`Tiled UAV Image Dataset Configuration (Rančić et al. 2023, Case 1/2/3)`:** the three names differ only in
  the number. Name each by its content: positive-only, balanced, negative-heavy training set.
- **Thirumalaraju et al. 2021, Model2:** the text says Adam and Table 2 says SGD, so the name leaves the optimizer
  out.
- **Blaga and Nedevschi 2024, Seq1–Seq8:** the table gives pitch −60/−90°, the text 60/90°. The names use the
  text.
- **Nguyen et al. classes:** the class-to-cell-count mapping comes from a figure description that itself flags
  one stage label as probably wrong.

## 3. Library metadata

Fixing these in Zotero improves future citations. After a fix, re-run `find_labels.py`; entities already named
keep their old citation until renamed.

- **`M. Dissanayaka P. Newman 2001`:** the whole author list is in one creator field. Round 1 used the override
  `Dissanayake et al. 2001`.
- **No year:** Kumar et al. (WildlifeMapper), Nguyen et al. (EmbryosFormer), Sebastian et al. (multilayer map
  A-SLAM), Zhou (thermal deer thesis) and Zhou et al. (contour HOG). Their names read `(Nguyen et al., Stage 1)`.
- **Vallvé and Andrade-Cetto 2014 ("Dense entropy decrease") is stored several times.** LightRAG has one
  document per copy, so their entities are split. Round 3 merged the duplicates it touched. Remove the extra
  Zotero attachments, then delete the extra documents in LightRAG.
- **"van Goor and Mahony 2021" may be the wrong paper.** Its content (SE(3) extrinsics, "our previous work [12]")
  suggests the later EqVIO journal paper. That paper's citation of its own predecessor became `Equivariant Filter
  For Visual Inertial Odometry (van Goor and Mahony 2021)`, the same citation as the paper itself.
- **Blaga and Nedevschi 2024 sequences are named in three styles:**
  - Seq1–8: `Forest Inspection Sunny FOV 90 Sequence At … (Blaga and Nedevschi 2024, SeqN)`;
  - Seq9–22: `Forest Inspection Synthetic Sequence SeqN`;
  - Seq00–03: `WildUAV Mapping Sequence Seq00`.

  They could be made consistent.

## 4. Detection limits

These are not flagged by `common.classify()`. Decide whether each should become a kind; adding a kind means
adding its prevention rule (see README).

- **About 300 descriptive names with a label but no citation:** `Cost Function Eq. (21)`, `Error Model (Eq.
  103)`, `Derivation Eqs. (16)–(18)`, `Decision Rules (Eqs. 7 And 8)`, `Accuracy Definition (13)`.
  - **Risk of merging:** low. The descriptive part rarely collides across papers, and this is the format the
    extraction profile itself asks for.
  - **Weak ones:** those whose descriptive part is generic (`Derivation`, `General Minimisation`).
- **"Proposed …" with a specific noun:** see §1.
- **Plain-language series:** "the first model", "configuration two" are not caught. Only identifiers with a
  number or a letter are.

## 5. Operational

- **The prevention rules are untested on real extraction** (no API tokens). Before resuming ingestion of the
  329 pending papers:
  1. Ingest two papers into a throwaway instance (e.g. Frese 2005 and Yang et al. 2023).
  2. Run `find_labels.py` on it.
  3. Read a sample of the new names.
- **The guidance is sent uncached with every extraction call**, two calls per chunk with `MAX_GLEANING=1`, at 819
  words. Keep it short. Letting the model invent new types was left out: LightRAG's fixed system prompt
  says to use `Other` when no type fits, and `other` is only 0.5% of entities.
- **The LLM cache still holds the old extractions,** with the old names. The extraction profile changed the
  prompt, so new ingestion misses that cache.
  - **Rebuild risk:** a rebuild after a document is deleted (`operate.py:2224`) rebuilds entities from cached
    extraction results by name. A rebuild that touches a repaired paper could bring old names back.
  - **Check:** re-run `find_labels.py` after any document deletion.
- **About 103 edges keep a merged description:** edges whose evidence spans several papers keep the merged
  description on each per-paper copy (round 1).
- **Q13 still retrieves 4/10 chunks from other papers.** That comes from text similarity in retrieval, not from
  graph names: the reranker or chunk selection, not this tool.
- **Q6 paths run through broad hubs** (`Deer`, `Camera`, `Convolutional Neural Networks`). These are real shared
  concepts and need no repair.
