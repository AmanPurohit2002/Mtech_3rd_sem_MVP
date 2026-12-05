import os
import glob
from PIL import Image

template_dir = "MTech_Project_Phase_3_Report_template (1)"
png_files = glob.glob(os.path.join(template_dir, "*.png"))

MAX_WIDTH = 1400

print(f"Optimizing {len(png_files)} images in {template_dir}...")

for f in png_files:
    if "Logo" in f:
        # Keep logo as is
        continue
    
    orig_size = os.path.getsize(f)
    img = Image.open(f)
    w, h = img.size
    
    # If image is RGBA and we want RGB
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
        
    if w > MAX_WIDTH:
        new_h = int(h * (MAX_WIDTH / w))
        img = img.resize((MAX_WIDTH, new_h), Image.Resampling.LANCZOS)
    
    # Save optimized PNG
    img.save(f, "PNG", optimize=True)
    new_size = os.path.getsize(f)
    print(f"Optimized {os.path.basename(f)}: ({w}x{h} -> {img.size[0]}x{img.size[1]}) | {orig_size/1024:.1f}KB -> {new_size/1024:.1f}KB ({100*(orig_size-new_size)/orig_size:.1f}% reduction)")

print("All images successfully optimized!")
