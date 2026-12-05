import re
import os

with open("presentation/slides.html", "r", encoding="utf-8") as f:
    html = f.read()

imgs = re.findall(r'src=["\']([^"\']+)["\']', html)
print("Found", len(imgs), "image src attributes in presentation/slides.html:")
for img in imgs:
    resolved_path = os.path.normpath(os.path.join("presentation", img))
    exists = os.path.exists(resolved_path)
    print(f"  src='{img}' -> Resolved: '{resolved_path}' | Exists: {exists}")
