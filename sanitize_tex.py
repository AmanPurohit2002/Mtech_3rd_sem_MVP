import os

path = os.path.join("MTech_Project_Phase_3_Report_template (1)", "MTechProjectTemplate.tex")
with open(path, "r", encoding="utf-8") as f:
    tex = f.read()

# Replace unicode typography with standard LaTeX equivalents
replacements = {
    "\u20b9": "Rs.~",
    "\u2014": "---",
    "\u2013": "--",
    "\u2018": "`",
    "\u2019": "'",
    "\u201c": "``",
    "\u201d": "''",
    "\u00a0": " ", # non-breaking space
    "\u2026": r"\dots{}",
}

for k, v in replacements.items():
    tex = tex.replace(k, v)

with open(path, "w", encoding="utf-8") as f:
    f.write(tex)

non_ascii = [(i+1, ord(c), hex(ord(c))) for i, line in enumerate(tex.splitlines()) for c in line if ord(c) > 127]
print("Remaining non-ASCII chars in LaTeX file:", len(non_ascii))
if non_ascii:
    for item in non_ascii[:10]:
        print(f"Line {item[0]}: char {item[1]} ({item[2]})")
