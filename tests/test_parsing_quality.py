"""Does the `mineru-local` profile read equations and figures correctly?

One page with known content (fixtures/parsing_sample.tex) is parsed by
LightRAG's own MinerU parser under exactly the settings of the profile, and
the result is compared with what the page says. Needs the MinerU service
(scripts/setup-mineru.sh start); skipped when it is not running.

Measured 2026-11-27 with MinerU 3.4.5: LightRAG's default (hybrid) backend
scores 1.0 on every equation; the `pipeline` backend 0.76 and 0.93 on the last
two (bars read as tildes, a dropped arrow and vector component).
"""

import asyncio
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

import httpx
import pytest

from zotero_lightrag import config as cfgmod

SAMPLE = Path(__file__).parent / "fixtures" / "parsing_sample.pdf"
CAPTION = "Pose graph with four robot poses"

# The display equations of the page, in reading order. The third one is a
# five-line derivation: the kind a weak formula model garbles.
EQUATIONS = [
    r"\Delta\tilde{R}_{ij}(\hat{b}_i) = \prod_{k=i}^{j-1} Exp((\tilde{\omega}_k - (\bar{b}_i^g + \delta b_i^g))\Delta t)"
    r" \simeq \prod_{k=i}^{j-1} Exp((\tilde{\omega}_k - \bar{b}_i^g)\Delta t) Exp(-J_r^k \delta b_i^g \Delta t).",
    r"J_r^{-1}(\phi) = I + \frac{1}{2}\phi^{\wedge} + (\frac{1}{\|\phi\|^2}"
    r" - \frac{1+\cos(\|\phi\|)}{2\|\phi\|\sin(\|\phi\|)})(\phi^{\wedge})^2 .",
    r"r_{\Delta R_{ij}}(\delta b_i^g + \tilde{\delta} b_i^g)"
    r" = Log((\Delta\tilde{R}_{ij}(\bar{b}_i^g) Exp(\frac{\partial\Delta\bar{R}_{ij}}{\partial b^g}"
    r"(\delta b_i^g + \tilde{\delta} b_i^g)))^{\top} R_i^{\top} R_j)"
    r" \simeq Log((\Delta\tilde{R}_{ij}(\bar{b}_i^g) E Exp(J_r^b \frac{\partial\Delta\bar{R}_{ij}}{\partial b^g}"
    r"\tilde{\delta} b_i^g))^{\top} R_i^{\top} R_j)"
    r" = Log(Exp(-J_r^b \frac{\partial\Delta\bar{R}_{ij}}{\partial b^g}\tilde{\delta} b_i^g)"
    r"(\Delta\tilde{R}_{ij}(\bar{b}_i^g) E)^{\top} R_i^{\top} R_j)"
    r" = Log(Exp(-J_r^b \frac{\partial\Delta\bar{R}_{ij}}{\partial b^g}\tilde{\delta} b_i^g)"
    r" Exp(r_{\Delta R_{ij}}(\delta b_i^g)))",
    r"Exp: \mathbb{R}^6 \to SE(3); \tau = \begin{bmatrix}\rho\\ \theta\end{bmatrix} \mapsto T ="
    r" \begin{bmatrix} Exp(\theta) & V(\theta)\rho\\ 0 & 1\end{bmatrix}.",
]

# Layout and font commands say how a formula looks, not what it states.
_STYLE = re.compile(
    r"\\tag\s*\{[^}]*\}|\\(begin|end)\s*\{[a-z*]+\}(\s*\{[lrc\s]*\})?"
    r"|\\(mathbf|boldsymbol|pmb|bm|bf|mathrm|mathtt|mathsf|mathbb|mathit|operatorname|text|displaystyle"
    r"|left|right|bigl|bigr|Bigl|Bigr|big|Big|quad|qquad)(?![a-zA-Z])"
    r"|\\[,;:!~ ]|\\\\|[\s{}&~$\[\]]"
)


def meaning(latex: str) -> str:
    return _STYLE.sub("", latex.replace(r"\wide", "\\"))  # \widetilde is \tilde


def fidelity(expected: str, transcribed: str) -> float:
    """1.0 when the transcription states the same formula, lower with every wrong symbol."""
    return SequenceMatcher(None, meaning(expected), meaning(transcribed), autojunk=False).ratio()


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """The sample page as LightRAG receives it from MinerU: blocks of text, equations and drawings."""
    settings = cfgmod._parse_env(cfgmod.read_profile("parser", "mineru-local"))
    try:
        httpx.get(f"{settings['MINERU_LOCAL_ENDPOINT']}/health", timeout=5).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("MinerU service not running (scripts/setup-mineru.sh start)")
    from lightrag.parser.external.mineru.parser import MinerUParser

    raw_dir = tmp_path_factory.mktemp("mineru_raw")
    with pytest.MonkeyPatch.context() as env:
        for key in [k for k in os.environ if k.startswith("MINERU_")]:
            env.delenv(key)  # the profile alone decides, as in a generated .env
        for key, value in settings.items():
            env.setenv(key, value)
        asyncio.run(MinerUParser().download_into(raw_dir, SAMPLE, upload_name=SAMPLE.name))
    return MinerUParser().build_ir(raw_dir, SAMPLE.name)


def test_equations_are_transcribed_faithfully(page):
    transcribed = [equation.latex for block in page.blocks for equation in block.equations]
    assert len(transcribed) == len(EQUATIONS)
    scores = [round(fidelity(*pair), 2) for pair in zip(EQUATIONS, transcribed)]
    assert min(scores) >= 0.95, f"fidelity per equation: {scores}\n" + "\n".join(transcribed)


def test_figure_is_extracted_next_to_its_caption(page):
    figures = [(block, drawing) for block in page.blocks for drawing in block.drawings]
    assert len(figures) == 1
    block, drawing = figures[0]
    assert CAPTION in drawing.caption or CAPTION in block.content_template
    asset = next(asset for asset in page.assets if asset.ref == drawing.asset_ref)
    assert asset.source.stat().st_size > 0
