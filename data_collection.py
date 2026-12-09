"""
data_collection.py
==================
Downloads NGX company documents for the NGX Annual Report Analyst (RAG) project
and saves them to Google Drive, one folder per ticker:

    Stocks Financial Reports/
    ├── _logs/                          run logs + overall summary
    ├── ZENITHBANK/
    │   ├── profile.json                company profile (raw data from NGX)
    │   ├── profile.txt                 the same profile, human/RAG-readable
    │   ├── financial_statements/       audited + quarterly statements (PDF)
    │   │   └── metadata.csv            one row per document
    │   ├── corporate_disclosures/      board/AGM notices, corporate actions, ...
    │   │   └── metadata.csv
    │   └── director_dealings/          insider share dealings
    │       └── metadata.csv
    └── GTCO/ ...

Data source: the same public JSON feeds that power each company's profile page on
ngxgroup.com (e.g. https://ngxgroup.com/exchange/data/company-profile/?symbol=ZENITHBANK).
These feeds are not an official, documented API, so the script is deliberately polite:

  * slow, randomised delays between every request and longer pauses between tickers
  * automatic retries with exponential back-off, honouring "Retry-After" on HTTP 429
  * a circuit breaker that stops the whole run if the server keeps refusing us
  * checks robots.txt before fetching
  * downloads only from NGX's own document library host (doclib.ngxgroup.com)
  * resumable: files already on Drive are never downloaded twice
  * an honest User-Agent that says who you are (set CONTACT_EMAIL below)

HOW TO RUN LOCALLY (Windows, Google Drive for desktop)
-----------------------------------------------------
Files are saved to LOCAL_DRIVE_ROOT (G:\\My Drive\\Stocks Financial Reports) and
Google Drive for desktop syncs them to the cloud.
1. Install the dependency:   pip install requests
2. Try it small first:       python data_collection.py --tickers ZENITHBANK --dry-run
3. Then:                     python data_collection.py --tickers ZENITHBANK GTCO DANGCEM
   or everything:            python data_collection.py
4. If it stops, just run it again - it resumes where it stopped.

HOW TO RUN IN GOOGLE COLAB
--------------------------
1. Upload this file to Colab (or put it in Drive and `%cd` to its folder).
2. In a cell:   !pip -q install requests pandas
3. In a cell:   from data_collection import main
                main()                                   # all tickers, all document types
   or try it small first:
                main(tickers=["ZENITHBANK"], dry_run=True)   # list what would be downloaded
                main(tickers=["ZENITHBANK", "GTCO", "DANGCEM"])
4. If Colab disconnects, just run main() again - it resumes where it stopped.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
from urllib import robotparser

import requests
from requests.utils import requote_uri

# =============================================================================
# CONFIGURATION - edit these
# =============================================================================

TICKERS = [
    "ACADEMY", "AFRIPRUD", "AIICO", "BERGER", "BETAGLAS", "BUACEMENT", "CADBURY", "CAP",
    "CHAMS", "CORNERST", "CUSTODIAN", "CUTIX", "DAARCOMM", "DANGCEM", "DANGSUGAR", "ELLAHLAKES",
    "ETERNA", "FCMB", "FIDELITYBK", "FIDSON", "FTNCOCOA", "GUINNESS", "IKEJAHOTEL", "INTBREW",
    "JAIZBANK", "JBERGER", "JOHNHOLT", "LASACO", "LEARNAFRCA", "LIVESTOCK", "MAYBAKER", "MBENEFIT",
    "MCNICHOLS", "MEYER", "NAHCO", "NASCON", "NB", "NCR", "NEIMETH", "NESTLE",
    "NNFM", "NPFMCRFBK", "OANDO", "OKOMUOIL", "PRESTIGE", "PZ", "REDSTAREX", "ROYALEX",
    "RTBRISCOE", "SOVRENINS", "STANBIC", "SUNUASSUR", "TRANSCOHOT", "TRANSEXPR", "UACN", "UCAP",
    "UNILEVER", "UNIONDICON", "UPDCREIT", "VERITASKAP", "VITAFOAM", "WAPIC", "WEMABANK", "ZENITHBANK",
]

# Your Drive folder "Stocks Financial Reports"
# (https://drive.google.com/drive/folders/17W2wjUhBz3yDQfrQDgUL6NiRKfzDzedH).
# Running locally (Google Drive for desktop mounted as G:) it is:
LOCAL_DRIVE_ROOT = r"G:\My Drive\Stocks Financial Reports"
# Running in Colab it is:
COLAB_DRIVE_ROOT = "/content/drive/MyDrive/Stocks Financial Reports"
DRIVE_FOLDER_ID = "17W2wjUhBz3yDQfrQDgUL6NiRKfzDzedH"   # Colab only: finds the folder if it is moved

START_YEAR = 2017            # ignore anything that predates 2017

# Put your real e-mail here: it lets NGX contact you instead of blocking you.
CONTACT_EMAIL = "udeaniizu04@gmail.com"

# --- politeness / safety settings -------------------------------------------
DELAY_BETWEEN_REQUESTS = (2.5, 5.0)   # seconds, random in this range, before every request
DELAY_BETWEEN_TICKERS = (15.0, 30.0)  # seconds, random, after finishing a ticker
LONG_BREAK_EVERY_N_FILES = 50         # after this many downloads...
LONG_BREAK_SECONDS = (60.0, 120.0)    # ...take a longer break
MAX_RETRIES = 4                       # per request
BACKOFF_BASE_SECONDS = 10             # retry waits: 10s, 20s, 40s, 80s (+ jitter)
MAX_CONSECUTIVE_FAILURES = 8          # circuit breaker: stop the run after this many in a row
REQUEST_TIMEOUT = (15, 120)           # (connect, read) seconds
MAX_FILE_MB = 150                     # skip anything bigger than this

ALLOWED_DOC_HOSTS = {"doclib.ngxgroup.com"}
FEED_BASE = "https://ngxgroup.com/wp-json/ngx-data-widgets/v1/company/"

# document type -> (feed endpoint, sub-folder name)
DOC_TYPES = {
    "financial_statements": ("financial-statements", "financial_statements"),
    "corporate_disclosures": ("disclosures", "corporate_disclosures"),
    "director_dealings": ("director-dealings", "director_dealings"),
}
# The disclosures and director-dealings feeds return at most this many (most recent) items.
FEED_CAP = 100

# =============================================================================
# Helpers
# =============================================================================

log = logging.getLogger("ngx_collector")


class CircuitBreakerOpen(RuntimeError):
    """Raised when the server keeps failing/refusing - we stop instead of hammering it."""


@dataclass
class DocRecord:
    ticker: str
    doc_type: str
    item_id: str
    title: str
    url: str
    submission_type: str
    modified: str          # date NGX lists for the document (ISO format)
    year: Optional[int]    # reporting year (financial statements) or year of filing
    period: str            # FY / Q1-Q4 / H1 / OTHER (financial statements only)
    filename: str
    status: str = "pending"  # downloaded / exists / skipped / failed / dry_run
    note: str = ""


def in_colab() -> bool:
    return "google.colab" in sys.modules


def resolve_drive_root() -> Path:
    """Return the 'Stocks Financial Reports' folder path (mounting Drive first in Colab)."""
    if not in_colab():
        # Running locally: write straight into the Google Drive for desktop folder.
        root = Path(LOCAL_DRIVE_ROOT)
        if root.is_dir():
            return root
        # Don't silently fall back to a local folder - files would never reach Drive.
        raise FileNotFoundError(
            f"Could not find '{LOCAL_DRIVE_ROOT}'. Make sure Google Drive for desktop is "
            "running and signed in (drive letter G:), or update LOCAL_DRIVE_ROOT.")

    from google.colab import drive  # type: ignore
    if not os.path.isdir("/content/drive/MyDrive"):
        drive.mount("/content/drive")

    root = Path(COLAB_DRIVE_ROOT)
    if root.is_dir():
        return root

    # Folder not at the expected path (renamed or moved)? Look it up by its Drive ID.
    # Colab's Drive mount exposes each item's ID as the extended attribute 'user.drive.id'.
    mydrive = Path("/content/drive/MyDrive")
    if mydrive.is_dir() and hasattr(os, "getxattr"):
        for dirpath, dirnames, _ in os.walk(mydrive):
            if dirpath.count(os.sep) - str(mydrive).count(os.sep) >= 3:
                dirnames[:] = []          # don't search deeper than 3 levels
                continue
            try:
                if os.getxattr(dirpath, "user.drive.id").decode() == DRIVE_FOLDER_ID:
                    return Path(dirpath)
            except OSError:
                pass

    raise FileNotFoundError(
        f"Could not find the Drive folder. Check that '{COLAB_DRIVE_ROOT}' exists, "
        "or add a shortcut to it in My Drive.")


def setup_logging(root: Path) -> Path:
    log_dir = root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log_file


def slugify(text: str, max_len: int = 90) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return text[:max_len].rstrip("_") or "document"


def item_id_of(item: dict) -> str:
    m = re.search(r"Items\((\d+)\)", (item.get("__metadata") or {}).get("id", ""))
    return m.group(1) if m else "x"


MONTHS = "JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER|JAN|FEB|MAR|APR|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC"


def parse_period_and_year(title: str, url: str, modified: str) -> tuple[str, Optional[int]]:
    """Work out the reporting period (FY/Q1..Q4/H1) and reporting year of a financial statement.

    NGX titles look like:
      'ZENITH BANK PLC- QUARTER 3 - FINANCIAL STATEMENT FOR 2026'
      'ZENITH BANK PLC - AUDITED FINANCIAL STATEMENTS FOR THE YEAR ENDED 31 DECEMBER 2025'
      'ZENITH BANK PLC- AUDITED FINANCIAL STATEMENT FOR 2023'
    and full-year statements are sometimes filed as 'QUARTER 5'.
    """
    t = f"{title} {url}".upper().replace("%20", " ")

    audited = re.search(r"(?<!UN)AUDITED", t) is not None          # 'UNAUDITED' is not audited
    q = re.search(r"QUARTER[\s_\-]*([1-5])", t) or re.search(r"\bQ([1-4])\b", t)
    period_end = re.search(r"PERIOD\s+ENDED\s+\d{1,2}(?:ST|ND|RD|TH)?\s+(" + MONTHS + r")", t)
    month_to_period = {"MAR": "Q1", "JUN": "Q2", "SEP": "Q3", "DEC": "FY"}

    if q and q.group(1) == "5":
        period = "FY"                       # NGX files full-year statements as 'QUARTER 5'
    elif q:
        period = f"Q{q.group(1)}"
    elif audited or "FULL YEAR" in t or "YEAR ENDED" in t:
        period = "FY"
    elif period_end:
        period = month_to_period.get(period_end.group(1)[:3], "OTHER")
    elif "HALF YEAR" in t or "SIX MONTHS" in t:
        period = "H1"
    else:
        period = "OTHER"

    year = None
    patterns = [
        r"(?:YEAR|PERIOD)\s+ENDED\s+\d{1,2}(?:ST|ND|RD|TH)?\s+(?:" + MONTHS + r")\s*,?\s*(20\d{2})",
        r"STATEMENTS?\s+FOR\s+(?:THE\s+)?(?:YEAR\s+)?(20\d{2})",
        r"FOR\s+(20\d{2})",
    ]
    for p in patterns:
        m = re.search(p, title.upper())
        if m:
            year = int(m.group(1))
            break
    if year is None:
        m = re.search(r"FOR_(20\d{2})", url.upper())
        if m:
            year = int(m.group(1))
    if year is None and modified[:4].isdigit():
        year = int(modified[:4])
        # a full-year statement filed early in a year usually reports the previous year
        if period == "FY" and modified[5:7] in {"01", "02", "03", "04", "05", "06"}:
            year -= 1
    return period, year


def file_extension(url: str) -> str:
    ext = os.path.splitext(urlparse(url).path)[1].lower()
    return ext if ext in {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".zip", ".jpg", ".png"} else ".pdf"


# =============================================================================
# The polite HTTP client
# =============================================================================

class PoliteClient:
    def __init__(self, contact_email: str):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": f"NGX-RAG-research/1.0 (personal academic project; contact: {contact_email})",
            "Accept": "application/json, application/pdf;q=0.9, */*;q=0.5",
        })
        self.consecutive_failures = 0
        self.downloads_since_break = 0
        self._robots: dict[str, robotparser.RobotFileParser] = {}

    # -- robots.txt ---------------------------------------------------------
    def allowed_by_robots(self, url: str) -> bool:
        host = urlparse(url).netloc
        if host not in self._robots:
            rp = robotparser.RobotFileParser()
            try:
                r = self.session.get(f"https://{host}/robots.txt", timeout=REQUEST_TIMEOUT)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])               # robots.txt unreachable -> no rules known
            self._robots[host] = rp
        return self._robots[host].can_fetch(self.session.headers["User-Agent"], url)

    # -- pacing ---------------------------------------------------------------
    @staticmethod
    def pause(rng: tuple[float, float]):
        time.sleep(random.uniform(*rng))

    def maybe_long_break(self):
        if self.downloads_since_break >= LONG_BREAK_EVERY_N_FILES:
            secs = random.uniform(*LONG_BREAK_SECONDS)
            log.info(f"  ...taking a {secs:.0f}s break to stay polite")
            time.sleep(secs)
            self.downloads_since_break = 0

    # -- core request with retries + circuit breaker ----------------------------
    def get(self, url: str, stream: bool = False) -> Optional[requests.Response]:
        if not self.allowed_by_robots(url):
            log.warning(f"  robots.txt disallows {url} - skipping")
            return None
        for attempt in range(1, MAX_RETRIES + 1):
            self.pause(DELAY_BETWEEN_REQUESTS)
            try:
                r = self.session.get(requote_uri(url), timeout=REQUEST_TIMEOUT, stream=stream)
            except requests.RequestException as e:
                wait = BACKOFF_BASE_SECONDS * 2 ** (attempt - 1) + random.uniform(0, 5)
                log.warning(f"  network error ({e.__class__.__name__}), retry {attempt}/{MAX_RETRIES} in {wait:.0f}s")
                time.sleep(wait)
                continue

            if r.status_code == 200:
                self.consecutive_failures = 0
                return r
            if r.status_code == 404:
                self.consecutive_failures = 0      # a missing file is not the server refusing us
                return r
            if r.status_code in (403, 429) or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After", "")
                wait = (int(retry_after) if retry_after.isdigit()
                        else BACKOFF_BASE_SECONDS * 2 ** (attempt - 1)) + random.uniform(0, 5)
                log.warning(f"  HTTP {r.status_code} - retry {attempt}/{MAX_RETRIES} in {wait:.0f}s")
                r.close()
                time.sleep(wait)
                continue
            log.warning(f"  HTTP {r.status_code} for {url}")
            return r

        self.consecutive_failures += 1
        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            raise CircuitBreakerOpen(
                f"{self.consecutive_failures} requests in a row failed. Stopping so we don't "
                "overload or get blocked by NGX. Wait a few hours, then run again - it will resume.")
        return None

    def get_json(self, url: str):
        r = self.get(url)
        if r is None or r.status_code != 200:
            return None
        # The feed sometimes pads its JSON with whitespace or NUL bytes - strip before parsing.
        text = r.text.strip().strip("\x00").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            log.warning(f"  response was not valid JSON: {url}")
            return None


# =============================================================================
# Collection logic
# =============================================================================

def feed_url(endpoint: str, ticker: str) -> str:
    return f"{FEED_BASE}{endpoint}?isin=&symbol={ticker}&directory=companydirectory&family=company"


def save_profile(client: PoliteClient, ticker: str, folder: Path, dry_run: bool) -> bool:
    profile = client.get_json(feed_url("profile", ticker))
    if not profile or not isinstance(profile, dict) or not profile.get("CompanyName"):
        log.warning(f"  no profile found for {ticker} - is the ticker spelled as on NGX?")
        return False
    if dry_run:
        log.info(f"  [dry run] would save profile for {profile.get('CompanyName')}")
        return True
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "profile.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"{k}: {v}" for k, v in profile.items() if v not in (None, "")]
    (folder / "profile.txt").write_text(
        f"NGX company profile for {ticker} (retrieved {datetime.now():%Y-%m-%d})\n\n" + "\n".join(lines),
        encoding="utf-8")
    log.info(f"  profile saved: {profile.get('CompanyName')}")
    return True


def build_records(ticker: str, doc_type: str, items: list) -> list[DocRecord]:
    records, seen_urls = [], set()
    for it in items:
        link = it.get("URL") or {}
        url, title = (link.get("Url") or "").strip(), (link.get("Description") or "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        modified = it.get("Modified") or ""
        iid = item_id_of(it)
        if doc_type == "financial_statements":
            period, year = parse_period_and_year(title, url, modified)
            fname = f"{year or 'unknown'}_{period}_{slugify(title, 70)}_{iid}{file_extension(url)}"
        else:
            period = ""
            year = int(modified[:4]) if modified[:4].isdigit() else None
            fname = f"{modified[:10] or 'undated'}_{slugify(title, 70)}_{iid}{file_extension(url)}"
        records.append(DocRecord(ticker, doc_type, iid, title, url,
                                 it.get("Type_of_Submission", ""), modified, year, period, fname))
    return records


def download(client: PoliteClient, rec: DocRecord, folder: Path) -> None:
    host = urlparse(rec.url).netloc.lower()
    if host not in ALLOWED_DOC_HOSTS:
        rec.status, rec.note = "skipped", f"host {host} not allowed"
        return
    dest = folder / rec.filename
    if dest.exists() and dest.stat().st_size > 0:
        rec.status = "exists"
        return

    client.maybe_long_break()
    r = client.get(rec.url, stream=True)
    if r is None:
        rec.status, rec.note = "failed", "no response after retries"
        return
    if r.status_code != 200:
        rec.status, rec.note = "failed", f"HTTP {r.status_code}"
        r.close()
        return

    size = int(r.headers.get("Content-Length") or 0)
    if size and size > MAX_FILE_MB * 1e6:
        rec.status, rec.note = "skipped", f"too large ({size/1e6:.0f} MB)"
        r.close()
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    written, first = 0, b""
    try:
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                if not first:
                    first = chunk[:5]
                written += len(chunk)
                if written > MAX_FILE_MB * 1e6:
                    raise ValueError("file exceeded size limit while downloading")
                f.write(chunk)
    except Exception as e:                      # noqa: BLE001 - log and move on
        tmp.unlink(missing_ok=True)
        rec.status, rec.note = "failed", str(e)[:120]
        return
    finally:
        r.close()

    if dest.suffix == ".pdf" and not first.startswith(b"%PDF"):
        tmp.unlink(missing_ok=True)
        rec.status, rec.note = "failed", "not a real PDF (probably an error page)"
        return
    tmp.replace(dest)
    client.downloads_since_break += 1
    rec.status, rec.note = "downloaded", f"{written/1e6:.1f} MB"


def write_metadata(folder: Path, records: list[DocRecord]) -> None:
    """Merge this run's records into the folder's metadata.csv (keyed by URL)."""
    path = folder / "metadata.csv"
    rows = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[row["url"]] = row
    for rec in records:
        old = rows.get(rec.url, {})
        row = {k: ("" if v is None else str(v)) for k, v in asdict(rec).items()}
        if old.get("status") == "downloaded" and rec.status == "exists":
            row["status"], row["note"] = "downloaded", old.get("note", "")
        rows[rec.url] = row
    fields = list(asdict(records[0]).keys()) if records else []
    if not fields:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in sorted(rows.values(), key=lambda r: r.get("modified", ""), reverse=True):
            w.writerow(row)


def collect_ticker(client: PoliteClient, ticker: str, root: Path, doc_types: list[str],
                   start_year: int, dry_run: bool) -> dict:
    log.info(f"=== {ticker} ===")
    tdir = root / ticker
    stats = {"ticker": ticker, "profile": False}

    stats["profile"] = save_profile(client, ticker, tdir, dry_run)
    if not stats["profile"]:
        return stats

    for dt in doc_types:
        endpoint, sub = DOC_TYPES[dt]
        items = client.get_json(feed_url(endpoint, ticker))
        if not isinstance(items, list):
            log.warning(f"  {dt}: could not read the list")
            stats[dt] = "list_failed"
            continue
        if dt != "financial_statements" and len(items) >= FEED_CAP:
            log.info(f"  {dt}: NGX returned its maximum of {FEED_CAP} items - "
                     "the oldest filings may not be included")

        records = [r for r in build_records(ticker, dt, items)
                   if r.year is not None and r.year >= start_year]
        log.info(f"  {dt}: {len(items)} listed, {len(records)} from {start_year} onwards")

        folder = tdir / sub
        if dry_run:
            for rec in records[:5]:
                log.info(f"    [dry run] {rec.filename}")
            if len(records) > 5:
                log.info(f"    [dry run] ... and {len(records) - 5} more")
            for rec in records:
                rec.status = "dry_run"
        else:
            folder.mkdir(parents=True, exist_ok=True)
            for i, rec in enumerate(records, 1):
                download(client, rec, folder)
                if rec.status in ("downloaded", "failed", "skipped"):
                    log.info(f"    [{i}/{len(records)}] {rec.status:<10} {rec.filename} {rec.note}")
            write_metadata(folder, records)

        counts = {}
        for rec in records:
            counts[rec.status] = counts.get(rec.status, 0) + 1
        stats[dt] = counts
    return stats


def main(tickers: Optional[list[str]] = None,
         doc_types: Optional[list[str]] = None,
         start_year: int = START_YEAR,
         dry_run: bool = False) -> list[dict]:
    """Run the collector.

    tickers    - list of NGX symbols (default: TICKERS)
    doc_types  - any of 'financial_statements', 'corporate_disclosures', 'director_dealings'
    start_year - skip documents before this year (default 2017)
    dry_run    - True = only list what would be downloaded, save nothing
    """
    tickers = [t.strip().upper() for t in (tickers or TICKERS)]
    doc_types = doc_types or list(DOC_TYPES)
    unknown = set(doc_types) - set(DOC_TYPES)
    if unknown:
        raise ValueError(f"Unknown doc_types: {unknown}. Choose from {list(DOC_TYPES)}")
    if CONTACT_EMAIL == "your_email@example.com":
        print("Tip: set CONTACT_EMAIL at the top of data_collection.py to your real e-mail.")

    root = resolve_drive_root()
    log_file = setup_logging(root)
    log.info(f"Saving to: {root}")
    log.info(f"{len(tickers)} tickers | types: {', '.join(doc_types)} | from {start_year}"
             f"{' | DRY RUN' if dry_run else ''}")

    client = PoliteClient(CONTACT_EMAIL)
    summary = []
    try:
        for n, ticker in enumerate(tickers, 1):
            log.info(f"[{n}/{len(tickers)}]")
            summary.append(collect_ticker(client, ticker, root, doc_types, start_year, dry_run))
            if n < len(tickers):
                client.pause(DELAY_BETWEEN_TICKERS)
    except CircuitBreakerOpen as e:
        log.error(str(e))
    except KeyboardInterrupt:
        log.warning("Stopped by you. Run main() again to resume.")
    finally:
        if summary and not dry_run:
            sfile = root / "_logs" / "summary_latest.json"
            sfile.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        missing = [s["ticker"] for s in summary if not s.get("profile")]
        log.info("Done." + (f" Tickers with no NGX profile: {', '.join(missing)}" if missing else ""))
        log.info(f"Log file: {log_file}")
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Download NGX company documents to Google Drive.")
    p.add_argument("--tickers", nargs="*", help="NGX symbols (default: the full list in the file)")
    p.add_argument("--types", nargs="*", choices=list(DOC_TYPES), help="document types to fetch")
    p.add_argument("--start-year", type=int, default=START_YEAR)
    p.add_argument("--dry-run", action="store_true", help="list documents without downloading")
    args, _ = p.parse_known_args()   # parse_known_args ignores Colab's own '-f' argument
    main(args.tickers, args.types, args.start_year, args.dry_run)
