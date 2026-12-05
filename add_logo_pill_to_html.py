import base64
import os

logo_path = os.path.join("figures", "iiIT-Dharwad-Logo-horizontal-500x154[1].png")
with open(logo_path, "rb") as f:
    b64_logo = base64.b64encode(f.read()).decode("utf-8")

html_path = os.path.join("presentation", "slides.html")
with open(html_path, "r", encoding="utf-8") as f:
    html = f.read()

logo_html = f'<div class="logo-pill"><img src="data:image/png;base64,{b64_logo}" alt="IIIT Dharwad Logo"></div>'

if '<div class="logo-pill">' not in html:
    html = html.replace('<!-- SLIDE 1: Title -->\n    <div class="slide active">\n        <div style="margin-bottom: 20px;">', f'<!-- SLIDE 1: Title -->\n    <div class="slide active">\n        {logo_html}\n        <div style="margin-bottom: 10px;">')

with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)

print("Added high-contrast logo pill to Slide 1 of presentation/slides.html successfully!")
