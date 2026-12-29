"""Ponkudam text importer for RMK AI.
Extracts 4th–9th prize four-digit ending numbers into RMK AI CSV columns.
"""
import re
import pandas as pd

COLUMNS = ["draw_date", "lottery_name", "draw_number", "prize_tier", "number"]

LOTTERY_RE = re.compile(
    r"^\s*\*?\s*([A-Za-z][A-Za-z -]*?)\s*\(\s*([A-Z]{1,5}-\d+)\s*\)\s*Result",
    re.I | re.M,
)
DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
PRIZE_RE = re.compile(
    r"\*?\s*(4\s*th|5\s*th|6\s*th|7\s*th|8\s*th|9\s*th)\s*Prize\s*:?\s*"
    r".*?Amount:\s*₹?\s*([\d,]+)\s*/-",
    re.I | re.S,
)

def parse_ponkudam_text(raw_text: str) -> pd.DataFrame:
    """Parse one Ponkudam shared-text result into normalized RMK AI rows."""
    text = (raw_text or "").replace("\r", "\n")
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"[\u00a0\t]+", " ", text)

    lottery_match = LOTTERY_RE.search(text)
    date_match = DATE_RE.search(text)
    if not lottery_match:
        raise ValueError("Lottery header கிடைக்கவில்லை. உதா: Sthree Sakthi (SS-552) Result")
    if not date_match:
        raise ValueError("Draw date கிடைக்கவில்லை. உதா: 29/12/2026")

    lottery_name = re.sub(r"\s+", " ", lottery_match.group(1)).strip().title()
    draw_number = lottery_match.group(2).upper()
    dd, mm, yyyy = date_match.groups()
    draw_date = f"{int(yyyy):04d}-{int(mm):02d}-{int(dd):02d}"

    # Find each 4th–9th prize section, stopping at the next prize heading.
    headings = list(re.finditer(
        r"\*?\s*([4-9])\s*(?:st|nd|rd|th)\s*Prize\s*:?",
        text, flags=re.I
    ))
    rows = []
    amounts = {}
    for i, heading in enumerate(headings):
        tier_num = int(heading.group(1))
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        section = text[heading.end():end]
        amount_match = re.search(r"Amount:\s*₹?\s*([\d,]+)\s*/-", section, re.I)
        if not amount_match:
            continue
        amount = int(amount_match.group(1).replace(",", ""))
        amounts[tier_num] = amount

        # Remove the amount before scanning so its digits cannot be mistaken for prizes.
        section = re.sub(r"Amount:\s*₹?\s*[\d,]+\s*/-", " ", section, flags=re.I)
        numbers = re.findall(r"(?<!\d)\d{4}(?!\d)", section)
        for number in numbers:
            rows.append({
                "draw_date": draw_date,
                "lottery_name": lottery_name,
                "draw_number": draw_number,
                "prize_tier": f"{tier_num}th Prize (₹{amount:,})",
                "number": number,
            })

    if not rows:
        raise ValueError("4th–9th prize பகுதியில் 4 இலக்க எண்கள் கிடைக்கவில்லை.")
    result = pd.DataFrame(rows, columns=COLUMNS)
    result = result.drop_duplicates(subset=COLUMNS).reset_index(drop=True)
    return result


def merge_ponkudam_text(existing: pd.DataFrame, raw_text: str):
    """Return (merged_dataframe, imported_rows, duplicate_rows)."""
    incoming = parse_ponkudam_text(raw_text)
    for col in COLUMNS:
        if col not in existing.columns:
            existing[col] = ""
    combined = pd.concat([existing[COLUMNS], incoming], ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates(subset=COLUMNS).reset_index(drop=True)
    added = len(combined) - len(existing[COLUMNS].drop_duplicates(subset=COLUMNS))
    duplicates = len(incoming) - added
    return combined, added, duplicates
