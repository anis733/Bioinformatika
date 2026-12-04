"""
05_generate_docx.py
Mengonversi laporan riset LAPORAN_RISET_AMES_MUTAGENICITY.md menjadi dokumen Word (.docx)
yang rapi beserta tabel dan seluruh gambar visualisasi yang tersemat.
"""

import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

with open("LAPORAN_RISET_AMES_MUTAGENICITY.md", "r", encoding="utf-8") as f:
    lines = f.readlines()

doc = Document()

# Pengaturan font dasar
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.line_spacing = 1.15


def add_formatted_runs(p, text):
    """Menambahkan teks dengan dukungan **bold** dan *italic* serta `code` sederhana."""
    tokens = re.split(r"(\*\*.*?\*\*|\*.*?\*|`.*?`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = p.add_run(tok[2:-2])
            run.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            run = p.add_run(tok[1:-1])
            run.italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = p.add_run(tok[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(10)
        else:
            # Bersihkan markdown link [text](url) menjadi text
            clean = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", tok)
            p.add_run(clean)


i = 0
while i < len(lines):
    line = lines[i].rstrip("\n")
    stripped = line.strip()

    if not stripped or stripped == "---":
        i += 1
        continue

    # Gambar Markdown: ![caption](path)
    img_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
    if img_match:
        caption, img_path = img_match.group(1), img_match.group(2)
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(img_path, width=Inches(6.2))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap = p_cap.add_run(f"Gambar: {caption}")
        r_cap.italic = True
        r_cap.font.size = Pt(9.5)
        r_cap.font.color.rgb = RGBColor(80, 80, 80)
        i += 1
        continue

    # Tabel Markdown
    if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
        table_lines = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            table_lines.append(lines[i].strip())
            i += 1
        # Parse header & rows (skip separator row index 1)
        headers = [c.strip() for c in table_lines[0].strip("|").split("|")]
        rows = []
        for tl in table_lines[2:]:
            rows.append([c.strip() for c in tl.strip("|").split("|")])

        table = doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(headers):
            cell = table.rows[0].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(h)
            r.bold = True
            r.font.size = Pt(9.5)
        for r_idx, row_vals in enumerate(rows):
            for c_idx, val in enumerate(row_vals):
                cell = table.rows[r_idx + 1].cells[c_idx]
                cell.text = ""
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(2)
                add_formatted_runs(p, val)
                for run in p.runs:
                    run.font.size = Pt(9)
        doc.add_paragraph()
        continue

    # Heading
    if stripped.startswith("# "):
        p = doc.add_heading(stripped[2:], level=0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif stripped.startswith("## "):
        doc.add_heading(stripped[3:], level=1)
    elif stripped.startswith("### "):
        doc.add_heading(stripped[4:], level=2)
    elif stripped.startswith("> "):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.4)
        add_formatted_runs(p, stripped[2:])
    elif re.match(r"^\d+\.\s+", stripped):
        p = doc.add_paragraph(style="List Number")
        add_formatted_runs(p, re.sub(r"^\d+\.\s+", "", stripped))
    elif stripped.startswith("- "):
        p = doc.add_paragraph(style="List Bullet")
        add_formatted_runs(p, stripped[2:])
    else:
        p = doc.add_paragraph()
        add_formatted_runs(p, stripped)

    i += 1

doc.save("LAPORAN_RISET_AMES_MUTAGENICITY.docx")
print("Dokumen Word berhasil dibuat: LAPORAN_RISET_AMES_MUTAGENICITY.docx")
