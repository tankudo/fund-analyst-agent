from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from fund_agent.pipeline import build_chunks, load_documents


def make_pdf(path, pages):
    c = canvas.Canvas(str(path), pagesize=A4)
    for lines in pages:
        y = 800
        for line in lines:
            c.drawString(50, y, line)
            y -= 16
        c.showPage()
    c.save()


def test_pipeline_reads_pdfs_and_builds_both_strategies(spark, tmp_path):
    make_pdf(tmp_path / "fund_a.pdf", [
        ["Objectives and investment policy", "The fund tracks the MSCI World Index."],
        ["Charges", "Ongoing charges 0.20%."],
    ])
    make_pdf(tmp_path / "fund_b.pdf", [["Charges", "Ongoing charges 0.07%."]])
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "fund_a (1).pdf").write_bytes((tmp_path / "fund_a.pdf").read_bytes())   # same file downloaded twice

    rows = build_chunks(load_documents(spark, str(tmp_path))).collect()

    assert {r.doc_id for r in rows} == {"fund_a.pdf", "fund_b.pdf"}       # broken skipped, duplicate dropped
    assert {r.strategy for r in rows} == {"fixed", "section"}
    sections_a = [r.section for r in rows if r.doc_id == "fund_a.pdf" and r.strategy == "section"]
    assert sections_a == ["Objectives and investment policy", "Charges"]   # heading on page 2 found
    charges_a = next(r for r in rows if r.doc_id == "fund_a.pdf" and r.section == "Charges")
    assert "0.20%" in charges_a.text and charges_a.chunk_id == "fund_a.pdf::section::1"
