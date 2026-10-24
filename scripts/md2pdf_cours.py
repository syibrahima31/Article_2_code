#!/usr/bin/env python3
"""Convertit les cours de présentation (Markdown) en PDF via XeLaTeX.

Pandoc n'est plus installé sur cette machine ; ce script couvre le sous-ensemble
de Markdown réellement utilisé dans `presentations/*/cours_*.md` : titres, listes,
tableaux, citations, code en ligne, maths `$...$` et `$$...$$`.

    python3 scripts/md2pdf_cours.py presentations/cari2026_paper1/cours_paper1_cari.md

Sans argument, traite les trois cours. Le PDF est écrit à côté du .md.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEXBIN = "/Library/TeX/texbin"

# Caractères Unicode que Latin Modern ne rend pas en mode texte.
UNICODE_MAP = {
    "\ufe0f": "",                      # sélecteur de variante (emoji)
    "«": r"\guillemotleft{}",
    "»": r"\guillemotright{}",
    "œ": r"\oe{}",
    "Œ": r"\OE{}",
    "’": "'",
    "—": r"\textemdash{}",
    "–": r"\textendash{}",
    "§": r"\S{}",
    "→": r"$\rightarrow$",
    "↔": r"$\leftrightarrow$",
    "↑": r"$\uparrow$",
    "↓": r"$\downarrow$",
    "±": r"$\pm$",
    "×": r"$\times$",
    "−": r"$-$",
    "≠": r"$\neq$",
    "≈": r"$\approx$",
    "≥": r"$\ge$",
    "≤": r"$\le$",
    "…": r"\ldots{}",
    "Δ": r"$\Delta$",
    "∎": r"$\blacksquare$",
    "°": r"\textdegree{}",
    "ᵉ": r"\textsuperscript{e}",
    "⁻": r"\textsuperscript{$-$}",
    "²": r"\textsuperscript{2}",
    "³": r"\textsuperscript{3}",
    "⁴": r"\textsuperscript{4}",
    "✓": r"\ding{51}",
    "✅": r"\ding{51}",
    "❌": r"\ding{55}",
    "⚠": r"\textbf{[\,!\,]}",
    "✍": r"\ding{46}",
    "⭐": r"\ding{72}",
}

# Équivalents dans un bloc de code (rendu en \texttt) : on reste en ASCII.
CODE_ASCII = {
    "\u2212": "-", "\u2248": "~", "\u2260": "!=", "\u2265": ">=", "\u2264": "<=",
    "\u00d7": "x", "\u00b1": "+/-", "\u2192": "->", "\u2194": "<->",
    "\u2191": "^", "\u2193": "v", "\u2026": "...", "\u2014": "-", "\u2013": "-",
    "\u00b7": ".", "\u0394": "Delta", "\u00ab": '"', "\u00bb": '"', "\u2019": "'",
}

# Équivalents à l'intérieur d'une formule (déjà en mode mathématique).
MATH_UNICODE = {
    "\u2212": "-", "\u2248": r"\approx ", "\u2260": r"\neq ", "\u2265": r"\ge ",
    "\u2264": r"\le ", "\u00d7": r"\times ", "\u00b1": r"\pm ",
    "\u2192": r"\rightarrow ", "\u2194": r"\leftrightarrow ",
    "\u0394": r"\Delta ", "\u00b7": r"\cdot ", "\u2026": r"\ldots ",
}

LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "^": r"\textasciicircum{}",
    "_": r"\_",
    "%": r"\%",
    "~": r"\textasciitilde{}",
}

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{pifont}
\usepackage{longtable}
\usepackage{array}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{fancyhdr}
\usepackage[hidelinks,bookmarks=true]{hyperref}

\definecolor{titlecol}{HTML}{1A3A5C}
\definecolor{rulecol}{HTML}{C8D4E0}

\usepackage{titlesec}
\titleformat{\section}{\Large\bfseries\color{titlecol}}{}{0pt}{}[{\color{rulecol}\titlerule[0.8pt]}]
\titleformat{\subsection}{\large\bfseries\color{titlecol}}{}{0pt}{}
\titleformat{\subsubsection}{\normalsize\bfseries}{}{0pt}{}
\titlespacing*{\section}{0pt}{16pt}{8pt}
\titlespacing*{\subsection}{0pt}{12pt}{5pt}
\titlespacing*{\subsubsection}{0pt}{9pt}{3pt}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{titlecol}\nouppercase{\leftmark}}
\fancyhead[R]{\small\thepage}
\renewcommand{\headrulewidth}{0.3pt}

\setlist[itemize]{leftmargin=1.3em,topsep=3pt,itemsep=1.5pt}
\setlist[enumerate]{leftmargin=1.6em,topsep=3pt,itemsep=1.5pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\renewcommand{\arraystretch}{1.25}
\sloppy
\emergencystretch=2em

\begin{document}
"""


def protect_segments(line: str) -> tuple[str, list[str]]:
    """Remplace les maths `$...$` et le code `` `...` `` par des jetons."""
    stash: list[str] = []

    def keep(m: re.Match) -> str:
        stash.append(m.group(0))
        return f"\x00{len(stash) - 1}\x00"

    line = re.sub(r"`[^`]*`", keep, line)
    line = re.sub(r"\$[^$]+\$", keep, line)
    return line, stash


def restore_segments(line: str, stash: list[str]) -> str:
    def put(m: re.Match) -> str:
        raw = stash[int(m.group(1))]
        if raw.startswith("`"):
            code = raw[1:-1]
            for ch, rep in CODE_ASCII.items():
                code = code.replace(ch, rep)
            for ch, rep in LATEX_SPECIAL.items():
                code = code.replace(ch, rep)
            return r"\texttt{" + code + "}"
        for ch, rep in MATH_UNICODE.items():  # maths : LaTeX, mais pas d'Unicode
            raw = raw.replace(ch, rep)
        return raw

    return re.sub(r"\x00(\d+)\x00", put, line)


def inline(text: str) -> str:
    """Convertit une portion de texte Markdown en LaTeX."""
    text, stash = protect_segments(text)

    for ch, rep in LATEX_SPECIAL.items():
        text = text.replace(ch, rep)
    for ch, rep in UNICODE_MAP.items():
        text = text.replace(ch, rep)

    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"\\emph{\1}", text)
    # liens [texte](cible) -> texte seul (les cibles sont des chemins locaux)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)

    return restore_segments(text, stash)


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def make_table(rows: list[list[str]]) -> str:
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]

    # largeurs proportionnelles au contenu le plus long de chaque colonne
    widths = []
    for c in range(ncol):
        longest = max(len(r[c]) for r in rows)
        widths.append(max(longest, 4))
    total = sum(widths)
    # 0.96\textwidth réparti, en bornant les colonnes étroites
    fracs = [max(0.06, 0.96 * w / total) for w in widths]
    scale = 0.96 / sum(fracs)
    fracs = [f * scale for f in fracs]

    spec = "".join(
        r">{\raggedright\arraybackslash}p{%.4f\textwidth}" % f for f in fracs
    )

    head, *body = rows
    out = [r"\begingroup\small", r"\begin{longtable}{" + spec + "}", r"\hline"]
    out.append(" & ".join(r"\textbf{%s}" % inline(c) for c in head) + r" \\")
    out.append(r"\hline")
    out.append(r"\endhead")
    for r in body:
        out.append(" & ".join(inline(c) for c in r) + r" \\")
    out.append(r"\hline")
    out.append(r"\end{longtable}\endgroup")
    return "\n".join(out)


def convert(md: str) -> str:
    lines = md.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    stack: list[tuple[str, int]] = []
    doc_title: str | None = None

    def close_list() -> None:
        while stack:
            out.append(r"\end{%s}" % stack.pop()[0])

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # --- maths display, éventuellement sur plusieurs lignes
        if stripped.startswith("$$"):
            close_list()
            buf = [stripped]
            while not (buf[-1].endswith("$$") and (len(buf) > 1 or len(stripped) > 2)):
                i += 1
                if i >= n:
                    break
                buf.append(lines[i].strip())
            body = " ".join(buf).strip()
            body = body[2:-2] if body.endswith("$$") else body[2:]
            out.append(r"\[" + body + r"\]")
            i += 1
            continue

        # --- ligne vide
        if not stripped:
            close_list()
            out.append("")
            i += 1
            continue

        # --- séparateur horizontal
        if re.fullmatch(r"-{3,}", stripped):
            close_list()
            out.append(r"\medskip")
            i += 1
            continue

        # --- titres
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            close_list()
            level, text = len(m.group(1)), m.group(2)
            if level == 1 and doc_title is None:
                doc_title = text
                i += 1
                continue
            cmd = {1: "section", 2: "subsection", 3: "subsubsection",
                   4: "paragraph"}[level]
            tex = inline(text)
            out.append("\\%s*{%s}" % (cmd, tex))
            if level <= 2:
                plain = re.sub(r"[\u26a0\u270d\u2b50\u274c\u2705\u2713\ufe0f]", "", text)
                out.append(r"\addcontentsline{toc}{%s}{%s}"
                           % ("section" if level == 1 else "subsection",
                              inline(plain)))
                out.append(r"\markboth{%s}{}" % inline(plain))
            i += 1
            continue

        # --- tableau
        if stripped.startswith("|"):
            close_list()
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                row = lines[i].strip()
                if not re.fullmatch(r"\|[\s:|-]+\|", row):
                    rows.append(split_row(row))
                i += 1
            if rows:
                out.append(make_table(rows))
            continue

        # --- citation
        if stripped.startswith(">"):
            close_list()
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(r"\begin{quote}\itshape " + inline(" ".join(buf)) +
                       r"\end{quote}")
            continue

        # --- listes (deux niveaux d'imbrication)
        mb = re.match(r"^[-*]\s+(.*)$", stripped)
        mo = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if mb or mo:
            indent = len(line) - len(line.lstrip(" "))
            # la profondeur se mesure par rapport au premier item de la liste
            # en cours : une liste qui reprend après une formule reste au niveau 1
            base = stack[0][1] if stack else indent
            depth = 1 if indent <= base else 2
            # ne jamais sauter un niveau : LaTeX refuse itemize dans itemize
            # sans \item intermédiaire
            depth = min(depth, len(stack) + 1)
            want = "itemize" if mb else "enumerate"
            while len(stack) > depth:
                out.append(r"\end{%s}" % stack.pop()[0])
            if len(stack) == depth and stack[-1][0] != want:
                out.append(r"\end{%s}" % stack.pop()[0])
            while len(stack) < depth:
                out.append(r"\begin{%s}" % want)
                stack.append((want, indent))
            body = mb.group(1) if mb else mo.group(2)
            # lignes de continuation : plus indentées, sans marqueur de liste
            j = i + 1
            while j < n and lines[j].strip() and not re.match(
                    r"^\s*([-*]|\d+\.)\s", lines[j]) and (
                    len(lines[j]) - len(lines[j].lstrip(" "))) > indent:
                body += " " + lines[j].strip()
                j += 1
            out.append(r"\item " + inline(body))
            i = j
            continue

        # --- paragraphe
        close_list()
        buf = [stripped]
        j = i + 1
        while j < n and lines[j].strip() and not re.match(
                r"^\s*(#{1,4}\s|[-*]\s|\d+\.\s|\||>|\$\$|-{3,}$)", lines[j]):
            buf.append(lines[j].strip())
            j += 1
        out.append(inline(" ".join(buf)))
        i = j

    title = inline(doc_title or "Cours")
    header = [
        PREAMBLE,
        r"\begin{center}",
        r"{\LARGE\bfseries\color{titlecol} " + title + r"}",
        r"\end{center}",
        r"\vspace{4pt}",
        r"{\color{rulecol}\hrule height 1pt}",
        r"\vspace{10pt}",
        r"\tableofcontents",
        r"\clearpage",
    ]
    return "\n".join(header + out) + "\n\\end{document}\n"


ALLOWED_NON_ASCII = set(
    "ēĒøØåÅàâäáãçéèêëíìîïñóòôöõúùûüýÿœæÀÂÄÁÃÇÉÈÊËÍÌÎÏÑÓÒÔÖÕÚÙÛÜÝŒÆ°"
)


def sanitize(tex: str) -> str:
    """Dernier filet : remplace tout symbole Unicode encore présent."""
    out = []
    for ch in tex:
        if ord(ch) < 128 or ch in ALLOWED_NON_ASCII:
            out.append(ch)
        elif ch in UNICODE_MAP:
            out.append(UNICODE_MAP[ch])
        elif ch in CODE_ASCII:
            out.append(CODE_ASCII[ch])
        else:
            out.append("?")
            print(f"  (caractère non géré ignoré : U+{ord(ch):04X})")
    return "".join(out)


def build(md_path: Path) -> Path:
    tex = sanitize(convert(md_path.read_text(encoding="utf-8")))
    pdf_out = md_path.with_suffix(".pdf")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        tex_file = tmpdir / "cours.tex"
        tex_file.write_text(tex, encoding="utf-8")
        env = {"PATH": f"{TEXBIN}:/usr/bin:/bin", "HOME": str(Path.home())}
        for _ in range(2):  # deux passes pour la table des matières
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                 "cours.tex"],
                cwd=tmpdir, env=env, capture_output=True, text=True,
                errors="replace")
        built = tmpdir / "cours.pdf"
        if not built.exists():
            log = (tmpdir / "cours.log")
            tail = log.read_text(errors="replace")[-3000:] if log.exists() \
                else proc.stdout[-3000:]
            raise SystemExit(f"échec pdfLaTeX pour {md_path.name}\n{tail}")
        shutil.copy(built, pdf_out)
    return pdf_out


def main() -> None:
    args = sys.argv[1:]
    if args:
        targets = [Path(a) for a in args]
    else:
        targets = sorted((REPO / "presentations").glob("*/cours_*.md"))
    for md in targets:
        pdf = build(md.resolve())
        size = pdf.stat().st_size / 1024
        try:
            name = pdf.relative_to(REPO)
        except ValueError:
            name = pdf
        print(f"{name}  ({size:.0f} Ko)")


if __name__ == "__main__":
    main()
