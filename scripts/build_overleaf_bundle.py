"""Build double-blind CHIL 2027 (PMLR) Overleaf submission bundle + anonymized code mirror."""

from __future__ import annotations

import os
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
ANON = ROOT / "anonymized_code"
ZIP_PATH = PAPER / "ICUPOLICYSHIFT_CHIL2027_PMLR_OVERLEAF.zip"

GENERIC_BANNED = ["/users/", "/home/", "orcid.org/"]


def check_text(text: str, label: str, extra_banned: list[str]) -> None:
    low = text.lower()
    for b in GENERIC_BANNED + extra_banned:
        if b and b in low:
            raise ValueError(f"Anonymization leak '{b}' detected in {label}")


def check_ascii(text: str, label: str) -> None:
    bad = [(i, ch) for i, ch in enumerate(text) if ord(ch) > 127]
    if bad:
        sample = bad[:5]
        raise ValueError(f"Non-ASCII char in {label}: {sample}")


def main() -> None:
    extra_env = os.environ.get("ANON_BLOCKLIST", "")
    extra_banned = [x.strip().lower() for x in extra_env.split(",") if x.strip()]

    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    tables_tex = (PAPER / "paper_tables.tex").read_text(encoding="utf-8")
    macros_tex = (PAPER / "macros_results.tex").read_text(encoding="utf-8")
    bib_txt = (PAPER / "references.bib").read_text(encoding="utf-8")

    for lbl, txt in [("main.tex", main_tex), ("paper_tables.tex", tables_tex), ("macros_results.tex", macros_tex), ("references.bib", bib_txt)]:
        check_text(txt, lbl, extra_banned)
        check_ascii(txt, lbl)

    cites = set()
    for m in re.findall(r"\\cite[pt]?\{([^}]+)\}", main_tex):
        for k in m.split(","):
            cites.add(k.strip())
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_txt))
    missing_cites = cites - bib_keys
    if missing_cites:
        raise ValueError(f"Missing BibTeX keys: {sorted(missing_cites)}")

    figs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", main_tex)
    for fg in figs:
        fp = PAPER / "figures" / fg
        if not fp.exists():
            raise FileNotFoundError(f"Missing figure file: {fp}")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["main.tex", "paper_tables.tex", "macros_results.tex", "references.bib"]:
            zf.write(PAPER / fn, arcname=fn)
        for fg in figs:
            zf.write(PAPER / "figures" / fg, arcname=f"figures/{fg}")

    # Build clean anonymized_code mirror (exclude raw PhysioNet files, .venv, __pycache__)
    if ANON.exists():
        shutil.rmtree(ANON)
    ANON.mkdir(parents=True, exist_ok=True)
    for sub in ["src", "scripts", "tests", "docs", "results"]:
        src = ROOT / sub
        if src.exists():
            shutil.copytree(src, ANON / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    for fn in ["README.md", "LICENSE", "pyproject.toml"]:
        if (ROOT / fn).exists():
            shutil.copy2(ROOT / fn, ANON / fn)

    body = main_tex.split("\\begin{abstract}")[1].split("\\bibliography")[0] if "\\begin{abstract}" in main_tex else main_tex
    words = len(re.findall(r"\b[A-Za-z]+\b", body))
    n_macros = len(re.findall(r"\\newcommand\{", macros_tex))
    print(f"PASS Overleaf bundle: {ZIP_PATH.name} ({ZIP_PATH.stat().st_size // 1024} KB)")
    print(f"  Citations={len(cites)} (all resolved in {len(bib_keys)} bib entries), Figures={len(figs)}, Macros={n_macros}, ~BodyWords={words}")


if __name__ == "__main__":
    main()
