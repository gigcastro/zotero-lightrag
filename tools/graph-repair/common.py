"""Shared pieces of the graph-repair scripts: what counts as a label-only
entity name, how chunk ids map to documents, and how a paper is cited."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

# An entity named only by an in-paper label: "Theorem 2", "Eq. (7)", "Figure 5a",
# "Table IV", "Section III-B". Every paper reuses these labels, and LightRAG merges
# entities by name, so one node collects unrelated results from many papers.
# Roman numerals only in capitals and after a space or period, and a letter
# suffix only in lower case, so names like "EqVIO" or "Example ill" never match.
LABEL_KINDS = (
    "theorem", "lemma", "proposition", "corollary", "definition", "assumption", "remark",
    "equations", "equation", "eqs", "eq", "algorithm", "section", "figure", "fig", "table",
    "appendix", "claim", "property", "problem", "case", "step", "example", "condition",
    "constraint",
    # Plurals, for ranges: "Figures 11 and 12", "Tables 5–7", "Examples 2 Through 8".
    "figures", "figs", "tables", "examples", "lemmas", "theorems", "propositions", "corollaries",
    "definitions", "sections", "appendices", "algorithms", "steps", "cases",
)
PLURAL_KINDS = {"figures": "fig", "figs": "fig", "tables": "table", "examples": "example", "lemmas": "lemma",
                "theorems": "theorem", "propositions": "proposition", "corollaries": "corollary",
                "definitions": "definition", "sections": "section", "appendices": "appendix",
                "algorithms": "algorithm", "steps": "step", "cases": "case"}
LABEL_RE = re.compile(
    r"^(?P<kind>" + "|".join(LABEL_KINDS) + r")"
    r"(?:\.\s*|\s+|(?=[0-9(\[]))[(\[]?"
    r"(?P<num>(?:[0-9]+(?-i:[a-z])?|(?-i:[IVXLC]+)|(?-i:[A-Z][0-9]*))(?:[.\-–][0-9A-Za-z]+)*)[)\]]?$",
    re.IGNORECASE,
)

# Chunk ids: doc-<md5>-chunk-007, doc-<md5>-mm-drawing-009, doc-<md5>-mm-equation-018.
DOC_ID_RE = re.compile(r"doc-[0-9a-f]{32}")
SEP = "<SEP>"

# Zotero key at the end of a LightRAG file name: "... (94NJQINI).pdf".
ZOTERO_KEY_RE = re.compile(r"\(([A-Z0-9]{8})\)\.\w+$")


# The same label at the start of a longer name: "Figure 3B", "Fig. 3(a)",
# "Table 2 Parameters", "Theorem 2 (Information Matrix Sparsity)".
LABEL_PREFIX_RE = re.compile(
    r"^(?P<label>(?P<kind>" + "|".join(LABEL_KINDS) + r")"
    r"(?:\.\s*|\s+|(?=[0-9(\[]))[(\[]?"
    r"(?:[0-9]+|(?-i:[IVXLC]+)\b|(?-i:[A-Z][0-9]*)\b)(?:[.\-–][0-9]+)*[)\]]?)"
    r"(?P<rest>\S.*|\s+\S.*)$",
    re.IGNORECASE,
)
# A qualified name ends with "(<citation>, <label>)": the repair's own format.
QUALIFIER_RE = re.compile(r"\((?P<citation>[^()]+), (?P<label>[^,]+)\)$")
# Or carries a citation with a year somewhere: "Lemma 4 (Frese 2005)".
CITED_RE = re.compile(r"\([^()]*\b(?:1[89]|20)\d{2}\b[^()]*\)")

# A generic reference to a part of a document, which every paper has:
# "Accompanying Table", "Figure Caption", "Results Table", "Panel A", "Caption".
# Only these nouns and modifiers, so real concepts ("Image Segmentation",
# "Graph SLAM", "Image Plane") never match.
DOC_PARTS = ("table", "figure", "fig", "chart", "plot", "diagram", "panel", "caption", "illustration",
             "subfigure", "inset", "screenshot", "legend", r"colou?r ?bar")
# Not axes: "Z Axis" is a real concept in navigation papers.
PART_MODIFIERS = ("the", "this", "that", "accompanying", "corresponding", "associated", "following", "above",
                  "below", "preceding", "example", "sample", "summary", "comparison", "result", "results",
                  "main", "first", "second", "third", "left", "right", "top", "bottom", "supplementary",
                  "additional", "final", "original")
GENERIC_RE = re.compile(
    r"^(?:(?:" + "|".join(PART_MODIFIERS) + r")\s+)*"
    r"(?:(?:" + "|".join(DOC_PARTS) + r")\.?\s+)?"
    r"(?:" + "|".join(DOC_PARTS) + r")s?\.?"
    r"(?:\s+(?-i:[A-Z])|\s*\([a-z]\))?$",
    re.IGNORECASE,
)

# How a paper refers to its own contribution, or to itself: "Proposed Method",
# "Our Approach", "Proposed System", "This Paper", "Authors". Every paper has one.
SELF_REFERENCE_RE = re.compile(
    r"^(?:(?:the|this|our)\s+)?(?:proposed|presented|developed|introduced|novel|new|our|this)\s+"
    r"(?:method|approach|algorithm|system|framework|model|technique|scheme|pipeline|solution|architecture|"
    r"network|estimator|filter|controller|work|paper|study|design|survey|review)s?$"
    r"|^(?:this|our|the present|present|the)\s+(?:paper|work|study|article|research|survey|review)$"
    r"|^(?:the\s+)?authors?$",
    re.IGNORECASE,
)

# A paper's own identifier for one of its models, classes, datasets, setups...:
# "Model A", "Class 3", "Seq4", "Dataset 2", "Group II", "RQ1", "Exp#1",
# "Hypothesis (29)". Meaningless outside the paper, and the next paper with a
# Model A merges into it. The word must be cased as a word ("mAP50" is a metric).
LOCAL_ID_WORDS = (
    "experiment", "exp", "scenario", "setup", "configuration", "config", "trial", "test", "stage", "phase",
    "sequence", "seq", "run", "chapter", "part", "hypothesis", "model", "method", "approach", "group", "dataset",
    "class", "category", "variant", "site", "clinic", "centre", "center", "robot", "sensor", "camera",
    "simulation", "rq", "cohort", "subset", "fold", "session", "subject", "patient", "participant", "grade",
    "level", "map", "network", "scene", "scheme", "task", "route", "trajectory", "mission", "flight",
)
_LOCAL_ID = (
    r"(?:\s*#\s*|\s+|(?=\d)|(?-i:(?<=[a-z])(?=[A-Z]\b)))"  # "Exp#1", "Model A", "Model1", "PartA"
    r"(?P<id>\d+[a-z]?|\(\d+\)|(?-i:[A-Z]|[IVX]+)(?:_\{[A-Za-z0-9_]+\}|_[A-Za-z0-9]+)?(?![A-Za-z0-9])|(?-i:(?<=\s)[a-z])\b)"  # "Variant D_S5"
)
LOCAL_ID_RE = re.compile(r"^(?P<word>" + "|".join(LOCAL_ID_WORDS) + r")" + _LOCAL_ID + r"$", re.IGNORECASE)
# The same followed by more words: "Class 3 Embryo Saliency Map", "Dataset 1: Simulated
# Propeller". Only words that never start a standard name ("Stage III Endometriosis",
# "Part 107 Pilot", "Grade 3 Blastocyst" are real), and not an axis ("Camera X Translation").
LOCAL_ID_PREFIX_WORDS = (
    "experiment", "exp", "scenario", "setup", "configuration", "config", "test", "sequence", "seq", "model",
    "group", "dataset", "class", "category", "variant", "site", "clinic", "robot", "simulation", "rq", "fold",
    "network", "chapter",
)
LOCAL_ID_PREFIX_RE = re.compile(
    r"^(?P<word>" + "|".join(LOCAL_ID_PREFIX_WORDS) + r")" + _LOCAL_ID + r"(?::\s*|\s+)(?P<rest>\S.*)$",
    re.IGNORECASE,
)

# A citation number: "Reference [8]", "Paper [93]", "Method [16]", "Chen et al. [58]",
# "Reference 30", "[8, Lemma V.3]". Numbering differs in every paper. Not math:
# "[1, 0, -1]", "[0, 1]", "[1, 1+3/ω]".
CITATION_NUMBER_RE = re.compile(
    r"\[\s*[1-9]\d{0,2}(?:\s*[,–-]\s*[1-9]\d{0,2})*"
    r"(?:\s*,\s*(?:lemma|theorem|prop|proposition|corollary|def|definition|eqs?|sec|section|fig|ch|chapter|pp?)\b[^\]]*)?\]"
    r"|\b(?:refs?|references?)\.?\s*[1-9]\d{0,2}\b",
    re.IGNORECASE,
)

# A section title: "Ablation Study", "Discussion", "Background", "Supplementary
# Material". Every paper has one; a generic reference like DOC_PARTS.
SECTION_TITLE_RE = re.compile(
    r"^(?:the\s+)?(?:abstract|introduction|related work|background|preliminaries|methodology|methods|"
    r"materials and methods|experiments|experimental (?:results|setup|evaluation|validation)|"
    r"results(?: and discussion)?|evaluation|discussion|conclusions?|future work|limitations|"
    r"acknowledge?ments?|references|bibliography|appendix|appendices|"
    r"supplementary (?:materials?|information|data)|simulation results|performance evaluation|"
    r"ablation (?:study|studies|experiments?|analysis))$",
    re.IGNORECASE,
)

KINDS = ("label", "label-variant", "citation-number", "local-id", "generic", "self-reference")


def is_label(name: str) -> bool:
    return bool(LABEL_RE.match(name.strip()))


def qualified_label(name: str) -> tuple[str, str] | None:
    """(citation, label) of a name in the repair's format, else None."""
    match = QUALIFIER_RE.search(name.strip())
    if match and is_label(match["label"]):
        return match["citation"], match["label"]
    return None


def is_local_id(name: str) -> bool:
    match = LOCAL_ID_RE.match(name.strip()) or LOCAL_ID_PREFIX_RE.match(name.strip())
    if not match:
        return False
    word = match["word"]
    if not (word.islower() or word.isupper() or word[:1].isupper() and word[1:].islower()):
        return False  # "mAP50"
    return not (match.re is LOCAL_ID_PREFIX_RE and match["id"] in ("X", "Y", "Z"))


def classify(name: str) -> str | None:
    """Which kind of bad name this is, or None.

    - ``label``: only an in-paper label ("Theorem 2", "Figure 5"). Merges papers.
    - ``label-variant``: a label plus more, without a citation ("Figure 3B",
      "Theorem 2 (Information Matrix Sparsity)"). One paper today; the next paper
      with a Figure 3B merges into it.
    - ``citation-number``: names a cited work by its number in the paper's
      bibliography ("Reference [8]", "Paper [93]"). The number means another work in
      every paper.
    - ``local-id``: a paper's own identifier ("Model A", "Class 3", "Seq4",
      "Dataset 2: ..."). The next paper with a Model A merges into it.
    - ``generic``: a generic reference to a part of a document ("Accompanying
      Table", "Figure Caption") or a section title ("Ablation Study"). Merges papers.
    - ``self-reference``: how a paper names its own contribution or itself
      ("Proposed Method", "Proposed System", "This Paper", "Authors"). Merges papers.
    """
    name = name.strip()
    if name.startswith(("eq-", "im-", "tb-")):  # LightRAG's own per-document multimodal entities
        return None
    if is_label(name):
        return "label"
    if LABEL_PREFIX_RE.match(name):
        return None if (qualified_label(name) or CITED_RE.search(name)) else "label-variant"
    if CITATION_NUMBER_RE.search(name):
        return "citation-number"
    if is_local_id(name) and not CITED_RE.search(name):
        return "local-id"
    if GENERIC_RE.match(name) or SECTION_TITLE_RE.match(name):
        return "generic"
    if SELF_REFERENCE_RE.match(name):
        return "self-reference"
    return None


def label_parts(name: str) -> tuple[str, str] | None:
    """('fig', '5') for "Figure 5": the kind folded to a search prefix, and the number."""
    match = LABEL_RE.match(name.strip())
    if not match:
        return None
    kind = match["kind"].lower()
    kind = PLURAL_KINDS.get(kind, kind)
    for prefix in ("fig", "eq"):
        if kind.startswith(prefix):
            kind = prefix
    return kind, match["num"]


def split_sep(value: str | None) -> list[str]:
    return [part for part in (value or "").split(SEP) if part]


def doc_of(source_id: str) -> str | None:
    match = DOC_ID_RE.match(source_id)
    return match.group(0) if match else None


def zotero_key(file_path: str) -> str | None:
    match = ZOTERO_KEY_RE.search(file_path)
    return match.group(1) if match else None


def citation_of_file(file_path: str) -> str:
    """Fallback citation: the part of a zotrag file name before " - "."""
    return file_path.split(" - ", 1)[0].strip()


@dataclass(frozen=True)
class Citation:
    text: str  # "Frese 2005", "Seeber and Haimovich 2022", "Yang et al. 2023"
    warnings: tuple[str, ...] = ()


def citation_from_creators(creators: tuple[str, ...], year: str) -> Citation:
    """The rule zotrag uses for upload names (zotero.Attachment.citation), plus
    warnings for metadata that makes it wrong."""
    warnings = []
    if not creators:
        who = ""
        warnings.append("no authors in Zotero")
    elif len(creators) == 1:
        who = creators[0]
        # A whole author list typed into one creator: "M. Dissanayaka P. Newman".
        if len(creators[0].split()) > 2 or re.search(r"\b[A-Z]\.", creators[0]):
            warnings.append(f"single creator '{creators[0]}' looks like several authors in one field")
    elif len(creators) == 2:
        who = f"{creators[0]} and {creators[1]}"
    else:
        who = f"{creators[0]} et al."
    if not year:
        warnings.append("no year in Zotero")
    return Citation(" ".join(part for part in (who, year) if part), tuple(warnings))


def zotero_citations(zotero_dir: Path, keys: set[str]) -> dict[str, Citation]:
    """Citation per attachment key, from the current Zotero metadata."""
    from zotero_lightrag.zotero import ZoteroLibrary

    found: dict[str, Citation] = {}
    with ZoteroLibrary(zotero_dir) as library:
        for attachment in library.attachments(libraries=["*"], content_types=_all_types(library)):
            if attachment.key in keys:
                found[attachment.key] = citation_from_creators(attachment.creators, attachment.year)
    return found


def zotero_files(zotero_dir: Path, keys: set[str]) -> dict[str, Path]:
    """Local file per attachment key, for the ones Zotero can locate."""
    from zotero_lightrag.zotero import ZoteroLibrary

    with ZoteroLibrary(zotero_dir) as library:
        return {
            a.key: a.path
            for a in library.attachments(libraries=["*"], content_types=_all_types(library))
            if a.key in keys and a.exists
        }


def _all_types(library) -> list[str]:
    return [row[0] for row in library.db.execute("SELECT DISTINCT contentType FROM itemAttachments") if row[0]]


def excerpt(text: str, name: str, width: int = 500) -> str | None:
    """The passage of a chunk where the label (or, for other names, the name itself) occurs."""
    prefix = LABEL_PREFIX_RE.match(name.strip())
    parts = label_parts(name) or (label_parts(prefix["label"]) if prefix else None)
    local = LOCAL_ID_RE.match(name.strip()) or LOCAL_ID_PREFIX_RE.match(name.strip())
    if parts:
        kind, num = parts
        pattern = rf"\b{kind}\w*\.?\s*[(\[]?{re.escape(num)}\b"
    elif CITATION_NUMBER_RE.search(name):
        from bibliography import numbers_in

        nums = "|".join(numbers_in(name)) or "0"
        pattern = rf"\[(?:[^\]]*[,\s–-])?(?:{nums})(?:[,\s–-][^\]]*)?\]"
    elif local:
        ident = local["id"].strip("()")
        pattern = rf"\b{local['word']}\w*\.?\s*#?\s*\(?{re.escape(ident)}\b"
    else:
        pattern = r"\s+".join(re.escape(word) for word in name.split())
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None
    start, end = max(0, match.start() - width), min(len(text), match.end() + width)
    return ("..." if start else "") + text[start:end].strip() + ("..." if end < len(text) else "")


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
