"""Fetch Kerala State Lotteries results from the official LOTIS public results page.

Only 4-digit ending numbers (4th prize and below) are added to the RMK dataset.
Every fetched draw is deduplicated by lottery + draw number + prize tier + number.
"""
from __future__ import annotations
import re
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

OFFICIAL_RESULTS_URL = "https://www.lotteryagent.kerala.gov.in/result/public/"
HEADERS = {"User-Agent": "RMK-AI-Research/1.0 (public result archiver)"}
COLS = ["draw_date", "lottery_name", "draw_number", "prize_tier", "number"]


def get_text_and_links(session: requests.Session):
    response = session.get(OFFICIAL_RESULTS_URL, headers=HEADERS, timeout=40)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "html.parser")
    found = []
    for row in soup.select("tr"):
        text = " ".join(row.stripped_strings)
        if not text:
            continue
        m = re.search(r"(?P<name>.+?)\s*\((?P<draw>[A-Z]{1,3}-\d+)\)", text, re.I)
        d = re.search(r"(?P<date>\d{2}-\d{2}-\d{4})", text)
        if not (m and d):
            continue
        a = row.find("a", href=True)
        href = urljoin(OFFICIAL_RESULTS_URL, a["href"]) if a else ""
        onclick = " ".join(x.get("onclick", "") for x in row.find_all(attrs={"onclick": True}))
        if not href:
            serial = re.search(r"drawserial\s*=\s*['\"]?(\d+)", onclick, re.I)
            if serial:
                href = "https://portal.keralalotteries.in/viewlotisresult.php?drawserial=" + serial.group(1)
        found.append({"lottery_name": clean_lottery(m.group("name")),
                      "draw_number": m.group("draw").upper(),
                      "draw_date": m.group("date"), "url": href})
    return found


def clean_lottery(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip(" -")
    aliases = {
        "STHREE-SAKTHI": "Sthree Sakthi", "BHAGYATHARA": "Bhagyathara",
        "SAMRUDHI": "Samrudhi", "KARUNYA": "Karunya",
        "SUVARNA KERALAM": "Suvarna Kerala", "KARUNYA PLUS": "Karunya Plus",
        "DHANALEKSHMI": "Dhanalekshmi"
    }
    key = name.upper()
    for k, v in aliases.items():
        if k in key:
            return v
    return name.title()


def fetch_result_text(session: requests.Session, url: str) -> str:
    if not url:
        return ""
    r = session.get(url, headers=HEADERS, timeout=40)
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "").lower()
    if "pdf" in ctype or r.content[:4] == b"%PDF":
        reader = PdfReader(BytesIO(r.content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    soup = BeautifulSoup(r.content, "html.parser")
    return soup.get_text("\n", strip=True)


def extract_four_digit_prizes(text: str):
    """Extract only 4th prize and lower-tier four-digit ending numbers."""
    rows = []
    current_tier = None
    allowed = False
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        tier_match = re.search(r"\b(4th|5th|6th|7th|8th|9th|10th)\s*Prize\b", line, re.I)
        if tier_match:
            current_tier = tier_match.group(1).lower().capitalize() + " Prize"
            allowed = True
        if re.search(r"FOR THE TICKETS ENDING|ENDING WITH THE FOLLOWING", line, re.I):
            allowed = True
        if re.search(r"1st\s*Prize|2nd\s*Prize|3rd\s*Prize|Consolation", line, re.I) and not tier_match:
            # Do not collect six-digit top-prize numbers before the ending-number table.
            if not re.search(r"4th|5th|6th|7th|8th|9th|10th", line, re.I):
                continue
        if allowed and current_tier:
            for number in re.findall(r"(?<!\d)\d{4}(?!\d)", line):
                rows.append((current_tier, number))
    # A fallback for HTML tables where each prize and its number cells are in one row.
    if not rows:
        for line in text.splitlines():
            m = re.search(r"\b(4th|5th|6th|7th|8th|9th|10th)\s*Prize\b", line, re.I)
            if m:
                tier = m.group(1).capitalize() + " Prize"
                for number in re.findall(r"(?<!\d)\d{4}(?!\d)", line):
                    rows.append((tier, number))
    return list(dict.fromkeys(rows))


def update_dataset(csv_path: Path, max_draws: int = 100) -> tuple[int, int, list[str]]:
    if csv_path.exists():
        old = pd.read_csv(csv_path, dtype=str, encoding="utf-8-sig")
    else:
        old = pd.DataFrame(columns=COLS)
    for c in COLS:
        if c not in old.columns:
            old[c] = ""
    old = old[COLS].fillna("")
    session = requests.Session()
    draws = get_text_and_links(session)[:max_draws]
    additions = []
    errors = []
    for draw in draws:
        try:
            result_text = fetch_result_text(session, draw["url"])
            if not result_text:
                errors.append(f"{draw['draw_number']}: official result link not detected")
                continue
            prizes = extract_four_digit_prizes(result_text)
            if not prizes:
                errors.append(f"{draw['draw_number']}: no four-digit prize table parsed; skipped")
                continue
            for tier, number in prizes:
                additions.append({"draw_date": draw["draw_date"],
                                  "lottery_name": draw["lottery_name"],
                                  "draw_number": draw["draw_number"],
                                  "prize_tier": tier, "number": number})
        except Exception as exc:
            errors.append(f"{draw['draw_number']}: {type(exc).__name__}: {exc}")
    new = pd.DataFrame(additions, columns=COLS)
    combined = pd.concat([old, new], ignore_index=True)
    combined["number"] = combined["number"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4)
    before = len(old)
    combined = combined.drop_duplicates(subset=COLS).sort_values(
        ["draw_date", "lottery_name", "draw_number", "prize_tier", "number"]
    ).reset_index(drop=True)
    combined.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return len(combined) - before, len(draws), errors


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rmk_ai_data_template.csv")
    added, checked, errors = update_dataset(path)
    print(f"Official draws checked: {checked}; new rows added: {added}")
    for error in errors:
        print("WARNING:", error)
