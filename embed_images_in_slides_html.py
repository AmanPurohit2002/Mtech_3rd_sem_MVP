import os
import re
import base64

html_path = os.path.join("presentation", "slides.html")
with open(html_path, "r", encoding="utf-8") as f:
    html = f.read()

# Find all img tags with src="../figures/..." or src="figures/..."
def replace_with_base64(match):
    src = match.group(1)
    # resolve path
    filename = os.path.basename(src)
    fig_path = os.path.join("figures", filename)
    if not os.path.exists(fig_path):
        fig_path = os.path.join("MTech_Project_Phase_3_Report_template (1)", filename)
    
    if os.path.exists(fig_path):
        with open(fig_path, "rb") as img_file:
            b64_data = base64.b64encode(img_file.read()).decode("utf-8")
            mime_type = "image/png"
            return f'src="data:{mime_type};base64,{b64_data}"'
    else:
        print(f"Warning: could not find {fig_path}")
        return match.group(0)

# Replace all src="../figures/..." or src="figures/..."
new_html = re.sub(r'src=["\'](?:\.\./figures/|figures/)?([^"\']+\.png)["\']', replace_with_base64, html)

with open(html_path, "w", encoding="utf-8") as f:
    f.write(new_html)

print("Successfully converted all images in presentation/slides.html to embedded Base64 data URIs!")
