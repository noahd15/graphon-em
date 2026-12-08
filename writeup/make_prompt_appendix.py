"""Turns writeup/llm_prompts.md (the user turns of the graphon-em Claude Code sessions) into writeup/llm_prompts.tex, an
itemized list for the midway report's LLM-use appendix. Each prompt is kept verbatim up to CAP characters.
  python3 writeup/make_prompt_appendix.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAP = 700
UNI = {"’": "'", "“": "``", "”": "''", "–": "--", "—": "---", "×": r"$\times$", "→": r"$\to$", "−": "$-$",
       "≈": r"$\approx$", "≤": r"$\le$", "≥": r"$\ge$", "∞": r"$\infty$", "·": r"$\cdot$", "ᵢ": r"$_i$", "π": r"$\pi$",
       "⁻": r"$^-$", "²": r"$^2$", "¹": r"$^1$", "⁹": r"$^9$", "±": r"$\pm$", "Σ": r"$\Sigma$", "∫": r"$\int$",
       "∼": r"$\sim$", "ρ": r"$\rho$", "̂": ""}
SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "^": r"\^{}",
           "_": r"\_", "%": r"\%", "~": r"\~{}", "<": r"\textless{}", ">": r"\textgreater{}"}


def tex(s):
    out = []
    for c in s:
        out.append(SPECIAL.get(c) or UNI.get(c) or (c if ord(c) < 128 else "?"))
    return "".join(out)


text = (HERE / "llm_prompts.md").read_text()
items = re.findall(r"^## (.+?) UTC\n\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
lines = [r"\begin{enumerate}[leftmargin=1.6em,itemsep=1pt,label=\arabic*.]", r"\footnotesize"]
for when, body in items:
    body = "\n".join(l[2:] if l.startswith("> ") else l.lstrip(">") for l in body.strip().splitlines())
    body = re.sub(r"</?pasted_content[^>]*>", "", body)
    body = re.sub(r"\[\.\.\. truncated; (\d+) characters in full\]", "", body).strip()
    full = len(body)
    body = re.sub(r"\s+", " ", body)
    lines.append(r"\item \textit{" + tex(when) + "} " + tex(body[:CAP]) +
                 (r" \textit{[\ldots{} truncated; " + str(full) + " characters in full]}" if len(body) > CAP else ""))
lines.append(r"\end{enumerate}")
(HERE / "llm_prompts.tex").write_text("\n".join(lines) + "\n")
print(f"{len(items)} prompts -> {HERE / 'llm_prompts.tex'}")
