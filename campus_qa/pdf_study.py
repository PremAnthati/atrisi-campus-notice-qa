"""Ingest a bounded manifest of public academic PDFs and keep full text in the local cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import hashlib
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urljoin, urlsplit

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "pdf_manifest.json"
SOURCE = "https://www.du.ac.in/index.php?page=notifications"
ALLOWED_HOSTS = {"www.du.ac.in", "academics.iitd.ac.in"}
MAX_BYTES = 12 * 1024 * 1024
MAX_PAGES = 20
PAGE_WORDS = 180
PAGE_OVERLAP = 30
MIN_TEXT_CHARS = 50


class PDFLinks(HTMLParser):
    def __init__(self, base: str):
        super().__init__()
        self.base = base
        self.links = {}
        self.url = None
        self.title = []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href")
        if tag == "a" and href:
            url = urljoin(self.base, href)
            if approved_pdf(url):
                parsed = urlsplit(url)
                self.url = parsed._replace(path=quote(unquote(parsed.path), safe="/")).geturl()
                self.title = []

    def handle_data(self, text):
        if self.url:
            self.title.append(text)

    def handle_endtag(self, tag):
        if tag == "a" and self.url:
            title = " ".join(" ".join(self.title).split())
            if len(title) < 8 or title.casefold() in {"view file", "click here", "download"}:
                title = unquote(Path(urlsplit(self.url).path).stem).replace("_", " ")
            self.links.setdefault(self.url, title)
            self.url = None


def approved_pdf(url: str) -> bool:
    parsed = urlsplit(url)
    return (
        parsed.scheme == "https" and parsed.netloc in ALLOWED_HOSTS
        and parsed.path.startswith(("/uploads/", "/du/uploads/", "/wp-content/uploads/"))
        and parsed.path.lower().endswith(".pdf") and not parsed.query and not parsed.fragment
    )


def document_id(url: str) -> str:
    return "D" + hashlib.sha256(url.encode()).hexdigest()[:10]


def discover(source: str, html: str) -> list[dict]:
    parser = PDFLinks(source)
    parser.feed(html)
    return [{"id": document_id(url), "title": title, "url": url, "archive": source} for url, title in parser.links.items()]


def download(url: str) -> bytes:
    if not approved_pdf(url):
        raise ValueError("Unapproved PDF URL.")
    result = subprocess.run(
        ["curl", "--proto", "=https", "--fail", "--silent", "--show-error", "--max-time", "20",
         "--max-filesize", str(MAX_BYTES), "--user-agent", "Atrisi Research Demo", "--", url],
        capture_output=True, check=True, timeout=24,
    )
    data = result.stdout
    if len(data) > MAX_BYTES or not data.startswith(b"%PDF-"):
        raise ValueError("Invalid or oversized PDF.")
    return data


def dates(text: str) -> set[str]:
    found = set()
    for day, month, year in re.findall(r"\b(\d{1,2})[./-](\d{1,2})[./-]((?:19|20)\d{2})\b", text):
        try:
            found.add(date(int(year), int(month), int(day)).isoformat())
        except ValueError:
            pass
    pattern = r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?[, ]+((?:19|20)\d{2})\b"
    for day, month, year in re.findall(pattern, text, re.I):
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                found.add(datetime.strptime(f"{day} {month} {year}", fmt).date().isoformat())
                break
            except ValueError:
                pass
    return found


def ocr_page(page, helper: Path | None) -> str:
    if helper:
        with TemporaryDirectory() as temp:
            image = Path(temp) / "page.png"
            page.get_pixmap(dpi=170).save(image)
            result = subprocess.run([str(helper), str(image)], capture_output=True, text=True, check=True, timeout=30)
        return result.stdout
    return page.get_text(textpage=page.get_textpage_ocr(dpi=170, full=True), sort=True)


def page_chunks(text: str):
    words = text.split()
    for start in range(0, len(words), PAGE_WORDS - PAGE_OVERLAP):
        yield " ".join(words[start:start + PAGE_WORDS])
        if start + PAGE_WORDS >= len(words):
            break


def table_rows(page) -> list[str]:
    rows = []
    for table in page.find_tables().tables:
        matrix = table.extract()
        if len(matrix) < 2:
            continue
        headers = [" ".join((cell or "").split()) for cell in matrix[0]]
        for row in matrix[1:]:
            paired = [
                f"{name}: {' '.join(cell.split())}" if name else " ".join(cell.split())
                for name, cell in zip(headers, row, strict=True) if cell and cell.strip()
            ]
            if len(paired) > 1:
                rows.append(" | ".join(paired))
    return rows


def ingest(record: dict, cache: Path, helper: Path | None, *, improved: bool = True):
    import pymupdf

    id_, url = record["id"], record["url"]
    if not approved_pdf(url) or id_ != document_id(url):
        raise ValueError(f"Invalid manifest record {id_}.")
    pdf_path = cache / f"{id_}.pdf"
    with pdf_path.open("rb") as f:
        content = f.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES or not content.startswith(b"%PDF-"):
        raise ValueError(f"Invalid cached PDF {id_}.")
    metrics = {
        "id": id_, "sha256": hashlib.sha256(content).hexdigest(), "pages_processed": 0,
        "sparse_pages": 0, "ocr_recovered": 0, "ocr_errors": 0, "table_pages": 0,
        "table_rows": 0, "date_pages": 0, "chunks": 0,
    }
    chunks = []
    with pymupdf.open(stream=BytesIO(content), filetype="pdf") as pdf:
        metrics["document_pages"] = len(pdf)
        for number in range(min(len(pdf), MAX_PAGES)):
            page = pdf[number]
            metrics["pages_processed"] += 1
            text = page.get_text(sort=improved)
            if len(text.strip()) < MIN_TEXT_CHARS:
                metrics["sparse_pages"] += 1
                if improved:
                    try:
                        recovered = ocr_page(page, helper)
                        if len(recovered.strip()) > len(text.strip()):
                            text = recovered
                        metrics["ocr_recovered"] += len(recovered.strip()) >= MIN_TEXT_CHARS
                    except (RuntimeError, subprocess.SubprocessError, ValueError, OSError):
                        metrics["ocr_errors"] += 1
            try:
                rows = table_rows(page) if improved else []
            except (ValueError, TypeError, RuntimeError, IndexError):
                rows = []
            metrics["table_pages"] += bool(rows)
            metrics["table_rows"] += len(rows)
            metrics["date_pages"] += bool(dates(text))
            spans = [*page_chunks(text), *rows] if improved else ([" ".join(text.split())] if text.strip() else [])
            for part, span in enumerate(spans, 1):
                chunk_id = f"{id_}:p{number + 1}:{part}"
                chunks.append({
                    "id": chunk_id, "document": id_, "page": number + 1, "title": record["title"],
                    "url": f"{url}#page={number + 1}", "text": span,
                    "index_dates": sorted(dates(span)) if improved else [],
                })
    metrics["chunks"] = len(chunks)
    return metrics, chunks


def rank_pages(chunks: list[dict], queries: list[dict]) -> list[dict]:
    def tokens(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.casefold())

    table = [tokens(f"{chunk['title']} {chunk['text']} {' '.join(chunk['index_dates'])}") for chunk in chunks]
    index = BM25Okapi(table)
    output = []
    for query in queries:
        scores = index.get_scores(tokens(query["question"]))
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda row: (-row[1], row[0]["id"]))
        pages = list(dict.fromkeys((chunk["document"], chunk["page"]) for chunk, score in ranked if score > 0))
        gold = {tuple(page) for page in query["gold_pages"]}
        output.append({
            **query, "top_3_pages": pages[:3], "recall_at_3": len(set(pages[:3]) & gold) / len(gold),
            "reciprocal_rank": next((1 / i for i, page in enumerate(pages[:12], 1) if page in gold), 0),
        })
    return output


def run_study(records: list[dict], cache: Path, fetch: bool, helper: Path | None, queries: list[dict]) -> dict:
    if any(not approved_pdf(record["url"]) or record["id"] != document_id(record["url"]) for record in records):
        raise ValueError("The manifest contains an unapproved PDF or an invalid document ID.")
    cache.mkdir(parents=True, exist_ok=True)
    pdf_dir = cache / "pdfs"
    pdf_dir.mkdir(exist_ok=True)

    def stage(record):
        try:
            before, plain = ingest(record, pdf_dir, helper, improved=False)
            after, chunks = ingest(record, pdf_dir, helper)
            return before, after, plain, chunks, None
        except (OSError, ValueError, RuntimeError) as error:
            return None, None, [], [], {"id": record["id"], "error": type(error).__name__}

    # PyMuPDF's table extraction uses module-level state. Keep PDF parsing sequential.
    if fetch:
        def get(record):
            dest = pdf_dir / f"{record['id']}.pdf"
            try:
                if not dest.is_file():
                    data = download(record["url"])
                    with TemporaryDirectory(dir=pdf_dir) as staging:
                        temporary = Path(staging) / dest.name
                        temporary.write_bytes(data)
                        temporary.replace(dest)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(get, records))

    results = list(map(stage, records))
    before = [item[0] for item in results if not item[4]]
    after = [item[1] for item in results if not item[4]]
    plain = [chunk for item in results for chunk in item[2]]
    chunks = [chunk for item in results for chunk in item[3]]
    (cache / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False) + "\n", encoding="utf-8")
    totals = ("pages_processed", "sparse_pages", "ocr_recovered", "ocr_errors", "table_pages", "table_rows", "date_pages", "chunks")
    return {
        "manifest_documents": len(records), "indexed_documents": len({chunk["document"] for chunk in chunks}),
        "processing_failures": [item[4] for item in results if item[4]],
        "before": {key: sum(item[key] for item in before) for key in totals},
        "after": {key: sum(item[key] for item in after) for key in totals},
        "documents": after,
        "page_retrieval": {"baseline": rank_pages(plain, queries), "improved": rank_pages(chunks, queries)} if queries else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "pdf-study.json")
    parser.add_argument("--cache", type=Path, default=ROOT / ".checks" / "public-pdfs")
    parser.add_argument("--ocr-helper", type=Path, help="Optional compiled Vision helper on macOS")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not 50 <= len(rows) <= 150 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected 50 to 150 distinct public PDF records.")
    queries_path = MANIFEST.with_name("pdf_queries.json")
    queries = json.loads(queries_path.read_text(encoding="utf-8")) if queries_path.is_file() else []
    result = run_study(rows, args.cache, args.download, args.ocr_helper, queries)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "documents"}, indent=2))


if __name__ == "__main__":
    main()
