"""Reliable Kerala LOTIS public-results importer for RMK AI.

Source: https://www.lotteryagent.kerala.gov.in/result/public/
Imports four-digit ending numbers from 4th prize and lower tiers only.
It deliberately fails loudly when the official page cannot be parsed.
"""
from __future__ import annotations

import re
import sys
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin, urlparse, parse_qs

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

OFFICIAL_RESULTS_URL = "https://www.lotteryagent.kerala.gov.in/result/public/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; RMK-AI-Research/2.0; public-results-importer)",
    "Accept": "text/html,application/xhtml+xml,application/pdf,*/*",
}
COLS = ["draw_date", "lottery_name", "draw_number", "prize_tier", "number"]
DRAW_RE = re.compile(r"\(([A-Z]{1,3}-\d+)\)", re.I)
DATE_RE = re.compile(r"\b(\d{2}-\d{2}-\d{4})\b")
TIER_RE = re.compile(r"\b(4th|5th|6th|7th|8th|9th|10th)\s*Prize\b", re.I)
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def clean_lottery(raw: str) -> str:
    value = re.sub(r"\s+", " ", raw).strip(" -")
    aliases = {
        "STHREE-SAKTHI": "Sthree Sakthi", "BHAGYATHARA": "Bhagyathara",
        "SAMRUDHI": "Samrudhi", "KARUNYA PLUS": "Karunya Plus",
        "KARUNYA": "Karunya", "SUVARNA KERALAM": "Suvarna Kerala",
        "DHANALEKSHMI": "Dhanalekshmi",
    }
    upper = value.upper()
    for key, name in aliases.items():
        if key in upper:
            return name
    return value.title()


def _candidate_url(node, page_url: str) -> str:
    """Resolve normal hrefs and common JavaScript/data-link patterns."""
    attrs = []
    for element in [node, *node.find_all(True)]:
        for key in ("href", "onclick", "data-href", "data-url", "data-pdf", "value"):
            val = element.get(key)
            if val:
                attrs.append(str(val))
    for raw in attrs:
        # Direct result/PDF URLs are preferred over placeholder/javascript hrefs.
        match = re.search(r"(?:https?://[^\s'\"<>]+|(?:\.\.?/)?[^\s'\"<>]*(?:/results/|viewlotisresult\.php|\.pdf)[^\s'\"<>]*)", raw, re.I)
        if match:
            candidate = match.group(0).rstrip(");,\"]}")
            if candidate.lower().startswith("javascript:"):
                continue
            return urljoin(page_url, candidate)
        serial = re.search(r"(?:drawserial|serial|draw_id|result_id)\s*[:=(]\s*['\"]?(\d+)", raw, re.I)
        if serial:
            return "https://portal.keralalotteries.in/viewlotisresult.php?drawserial=" + serial.group(1)
        uuid = UUID_RE.search(raw)
        if uuid:
            return urljoin(page_url, "/results/" + uuid.group(0))
    return ""


def get_draws(session: requests.Session, max_draws: int = 100) -> list[dict]:
    """
    Read draw rows from the official Kerala LOTIS public results page.
    Extract lottery name, draw number, date and result download URL.
    """
    response = session.get(
        OFFICIAL_RESULTS_URL,
        headers=HEADERS,
        timeout=(15, 45)
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.content, "html.parser")
    draws = []
    seen = set()

    for row in soup.select("table tr"):
        cells = row.find_all(["td", "th"], recursive=False)

        if len(cells) < 3:
            continue

        row_text = " ".join(
            cell.get_text(" ", strip=True) for cell in cells
        )

        # Find draw number, for example SS-552 or BT-86
        draw_match = re.search(
            r"\b([A-Z]{1,3}-\d{1,4})\b",
            row_text,
            re.I
        )

        # Find date in DD-MM-YYYY format
        date_match = re.search(
            r"\b(\d{2}-\d{2}-\d{4})\b",
            row_text
        )

        if not draw_match or not date_match:
            continue

        draw_number = draw_match.group(1).upper()
        draw_date = date_match.group(1)

        # Lottery name is the text before the date
        date_position = row_text.find(draw_date)
        lottery_part = row_text[:date_position].strip()

        lottery_part = re.sub(
            r"^\d+\s*",
            "",
            lottery_part
        )

        lottery_name = clean_lottery(lottery_part)

        # Find official result/PDF link
        url = _candidate_url(row, response.url)

        if not url:
            for element in row.find_all(True):
                url = _candidate_url(element, response.url)
                if url:
                    break

        if not url:
            continue

        key = (lottery_name, draw_number, draw_date)

        if key in seen:
            continue

        seen.add(key)

        draws.append({
            "lottery_name": lottery_name,
            "draw_number": draw_number,
            "draw_date": draw_date,
            "url": url
        })

        if len(draws) >= max_draws:
            break

    if not draws:
        sample = " | ".join(
            " ".join(row.stripped_strings)
            for row in soup.select("table tr")[:5]
        )

        raise RuntimeError(
            "LOTIS draw rows or result links could not be detected. "
            f"Sample rows: {sample[:700]}"
        )

    return draws

def fetch_result_text(session: requests.Session, url: str) -> str:
    if not url:
        raise ValueError("Result download link was not found in the official draw row")
    response = session.get(url, headers=HEADERS, timeout=(15, 60))
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").lower()
    if "pdf" in content_type or response.content[:4] == b"%PDF":
        reader = PdfReader(BytesIO(response.content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    soup = BeautifulSoup(response.content, "html.parser")
    return soup.get_text("\n", strip=True)


def extract_four_digit_prizes(text: str) -> list[tuple[str, str]]:
    """Extract 4th–10th prize ending numbers, preserving leading zeroes."""
    found: list[tuple[str, str]] = []
    current_tier: str | None = None
    in_ending_table = False

    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        tier_match = TIER_RE.search(line)
        if tier_match:
            current_tier = tier_match.group(1).lower().capitalize() + " Prize"
            in_ending_table = True
        if re.search(r"FOR THE TICKETS ENDING|ENDING WITH THE FOLLOWING|WINNING NUMBERS \(ENDING", line, re.I):
            in_ending_table = True
        if re.search(r"\b(1st|2nd|3rd)\s*Prize\b|Consolation", line, re.I) and not tier_match:
            # Never treat six-digit top-prize / consolation ticket numbers as ending numbers.
            in_ending_table = False
            continue
        if in_ending_table and current_tier:
            for number in re.findall(r"(?<!\d)\d{4}(?!\d)", line):
                found.append((current_tier, number))

    # HTML tables sometimes put the tier label and all cells in one row.
    if not found:
        soup = BeautifulSoup(text, "html.parser")
        for row in soup.select("tr"):
            cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
            joined = " ".join(cells)
            match = TIER_RE.search(joined)
            if match:
                tier = match.group(1).capitalize() + " Prize"
                for cell in cells:
                    found.extend((tier, n) for n in re.findall(r"(?<!\d)\d{4}(?!\d)", cell))
    return list(dict.fromkeys(found))


def update_dataset(csv_path: Path, max_draws: int = 100) -> tuple[int, int, int, list[str]]:
    if csv_path.exists():
        old = pd.read_csv(csv_path, dtype=str, encoding="utf-8-sig").fillna("")
    else:
        old = pd.DataFrame(columns=COLS)
    for column in COLS:
        if column not in old.columns:
            old[column] = ""
    old = old[COLS].copy()
    old["number"] = old["number"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4)

    session = requests.Session()
    draws = get_draws(session, max_draws=max_draws)
    additions: list[dict] = []
    errors: list[str] = []
    parsed_draws = 0

    for index, draw in enumerate(draws, start=1):
        try:
            if not draw["url"]:
                raise ValueError("download link/onclick could not be resolved")
            result_text = fetch_result_text(session, draw["url"])
            prizes = extract_four_digit_prizes(result_text)
            if not prizes:
                raise ValueError("result opened, but 4th–10th prize ending-number table was not parsed")
            parsed_draws += 1
            for tier, number in prizes:
                additions.append({
                    "draw_date": draw["draw_date"],
                    "lottery_name": draw["lottery_name"],
                    "draw_number": draw["draw_number"],
                    "prize_tier": tier,
                    "number": number,
                })
            print(f"OK {index}/{len(draws)}: {draw['lottery_name']} {draw['draw_number']} — {len(prizes)} numbers")
        except Exception as exc:
            message = f"{draw['lottery_name']} {draw['draw_number']}: {type(exc).__name__}: {exc}"
            errors.append(message)
            print("WARNING:", message)
        time.sleep(0.25)  # Be polite to the government public portal.

    if parsed_draws == 0:
        raise RuntimeError(
            f"No result documents could be parsed (draw rows detected: {len(draws)}). "
            "CSV was left unchanged. See WARNING lines above."
        )

    new = pd.DataFrame(additions, columns=COLS)
    combined = pd.concat([old, new], ignore_index=True)
    combined["number"] = combined["number"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4)
    combined = combined.drop_duplicates(subset=COLS).sort_values(
        ["draw_date", "lottery_name", "draw_number", "prize_tier", "number"],
        kind="stable",
    ).reset_index(drop=True)
    added = len(combined) - len(old.drop_duplicates(subset=COLS))

    # Atomic replacement protects the last good database if writing is interrupted.
    temp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    combined.to_csv(temp_path, index=False, encoding="utf-8-sig")
    temp_path.replace(csv_path)
    return added, len(draws), parsed_draws, errors


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rmk_ai_data_template.csv")
    added, checked, parsed, errors = update_dataset(target)
    print(f"SUMMARY: official draw rows detected={checked}; result documents parsed={parsed}; new unique rows added={added}; warnings={len(errors)}")
    if errors:
        print("Some draws could not be imported; successful draws were retained. Review warnings above.")
        
