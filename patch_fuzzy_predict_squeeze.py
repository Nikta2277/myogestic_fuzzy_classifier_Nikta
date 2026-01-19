from pathlib import Path
import re

p = Path(r"myogestic\models\definitions\fuzzy_base_models.py")
txt = p.read_text(encoding="utf-8")

# Insert x = np.squeeze(x) right after: x = np.asarray(input)
pattern = r"(x\s*=\s*np\.asarray\(input\)\s*\n)"
if not re.search(pattern, txt):
    raise SystemExit("Could not find 'x = np.asarray(input)' in fuzzy_base_models.py")

txt2 = re.sub(pattern, r"\1    x = np.squeeze(x)\n", txt, count=1)

p.write_text(txt2, encoding="utf-8")
print("Patched:", p)
