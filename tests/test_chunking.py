import pytest

from fund_agent.chunking import clean_text, fixed_chunks, is_heading, section_chunks

DOC = """Key Investor Information
Objectives and investment policy
The fund aims to track the MSCI World Index. It invests in shares of large and mid-size companies.
Risk and reward profile
The fund is in category 6 because of the high volatility of equity markets.
Charges
Ongoing charges 0.20%. Entry charge none."""


def test_clean_text_joins_hyphenated_words():
    assert clean_text("invest-\nment  policy") == "investment policy"


@pytest.mark.parametrize("line,expected", [
    ("Charges", True), ("RISK AND REWARD PROFILE", True), ("Past performance", True),
    ("The fund is in category 6 because of volatility.", False), ("", False),
    ("Ongoing charges 0.20%.", False),
    # found on real iShares factsheets
    ("KEY FACTS", True), ("KEY RISKS", True), ("GLOSSARY", True), ("SECTOR BREAKDOWN (%)", True),
    ("CUMULATIVE & ANNUALISED PERFORMANCE", True),
    ("performance calculation. Source: Blackrock", False),
    ("PAST PERFORMANCE DOES NOT GUARANTEE THE FUTURE ONES", False),
    ("GBP USD EUR", False), ("SWDA", False), ("CSPEH", False), ("RIC SWDA.L IWDA.L IWDA.AS", False),
])
def test_is_heading(line, expected):
    assert is_heading(line) is expected


def test_fixed_chunks_overlap_and_coverage():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = fixed_chunks(text, size=200, overlap=40)
    assert [c.n_words for c in chunks] == [200, 200, 180]
    assert chunks[1].text.split()[0] == "w160"          # starts 40 words before the end of chunk 1
    assert chunks[-1].text.split()[-1] == "w499"        # nothing lost at the end


def test_fixed_chunks_rejects_bad_overlap():
    with pytest.raises(ValueError):
        fixed_chunks("a b c", size=10, overlap=10)


def test_section_chunks_keep_heading_with_numbers():
    chunks = section_chunks(DOC)
    charges = [c for c in chunks if c.section == "Charges"]
    assert len(charges) == 1
    assert charges[0].text.startswith("Charges:") and "0.20%" in charges[0].text
    assert [c.section for c in chunks][1:] == ["Objectives and investment policy", "Risk and reward profile", "Charges"]


def test_long_section_is_split_but_keeps_heading():
    long_doc = "Portfolio\n" + " ".join(f"w{i}" for i in range(700))
    chunks = section_chunks(long_doc, max_words=300, overlap=40)
    assert len(chunks) == 3 and all(c.text.startswith("Portfolio:") for c in chunks)
