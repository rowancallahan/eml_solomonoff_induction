# Asserts: every idea block (**X#. ...) in ideas.md has >= 1 \cite whose key is in ideas.bib with a DOI or arXiv id and no UNVERIFIED note; every key resolves.
import re, pathlib
d = pathlib.Path(__file__).parent
bib = {m.group(1): e for e in re.split(r"\n(?=@)", (d / "ideas.bib").read_text()) if (m := re.match(r"@\w+\{([^,]+),", e))}
ok = {k for k, e in bib.items() if re.search(r"\b(doi|eprint)\s*=", e) and "UNVERIFIED" not in e}
keys = lambda t: {k.strip() for m in re.findall(r"\\cite\{([^}]+)\}", t) for k in m.split(",")}
for f in ("ideas.md", "related_work.md"): assert keys((d / f).read_text()) <= set(bib), (f, keys((d / f).read_text()) - set(bib))
body = (d / "ideas.md").read_text().split("## 9. Ranked shortlist")[0]
blocks = re.split(r"\n(?=\*\*[A-Z]\d+[a-z]?\. )", body)[1:]
ids = [re.match(r"\*\*([A-Z]\d+[a-z]?)\.", b).group(1) for b in blocks]
assert len(ids) == len(set(ids)) and len(ids) >= 40, ids
bad = []
for i, b in zip(ids, blocks):
    b = re.split(r"\n## |\n---", b)[0]; bad = bad + [i] * (not keys(b) & ok)
assert not bad, f"no verified citation: {bad}"
print(f"{len(ids)} ideas, each with >= 1 verified citation; {len(bib)} bib entries, {len(ok)} fully verified, {len(bib) - len(ok)} not counted (UNVERIFIED field, or no DOI and no arXiv id); all keys resolve")
