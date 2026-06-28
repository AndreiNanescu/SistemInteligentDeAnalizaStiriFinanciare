"""One-time script: re-scrape articles and index full cleaned text.

Reads URLs from the frozen corpus snapshot, re-scrapes each article, applies
_clean_text() only (no summarisation), and indexes the result into a separate
ChromaDB collection so the eval harness can compare it against the summary index.

Usage
-----
Phase 1 — scrape only articles referenced in the gold evaluation set:
    python -m backend.eval.build_fulltext_collection --mode subset

Phase 2 — scrape all 421 articles from the corpus snapshot:
    python -m backend.eval.build_fulltext_collection --mode full

The script is resumable: if it is interrupted it reads the existing manifest on
the next run and skips articles already marked "ok".
"""

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from backend.data.chroma.chroma_client import ChromaClient  # noqa: E402
from backend.data.gatherers.scraper.stealth_scraper import ArticleScraper  # noqa: E402
from backend.data.gatherers.scraper.summarizer import ArticleSummarizer  # noqa: E402
from backend.utils import Article, Entity, NewsDocument, logger  # noqa: E402

_EVAL_DIR = Path(__file__).resolve().parent
DATASETS_DIR = _EVAL_DIR / "datasets"

DEFAULT_GOLD = DATASETS_DIR / "retrieval_gold.json"
DEFAULT_SNAPSHOT_DB = DATASETS_DIR / "corpus_snapshot" / "market_news.db"
DEFAULT_COLLECTION = "embeddings_fulltext"
DEFAULT_MANIFEST = DATASETS_DIR / "build_manifest.json"

# Discard scraped text shorter than this after cleaning — likely a scrape failure.
_MIN_CLEANED_LEN = 200
# Flush manifest to disk after every N articles processed.
_FLUSH_EVERY = 10


# ---------------------------------------------------------------------------
# Snapshot helpers
# ---------------------------------------------------------------------------


def _load_snapshot(db_path: Path) -> list[dict]:
    """Read every article row from the frozen snapshot SQLite."""
    conn = sqlite3.connect(str(db_path))
    cursor = conn.execute(
        "SELECT uuid, title, keywords, url, published_at, fetched_on, entities_json "
        "FROM articles"
    )
    rows = []
    for r in cursor.fetchall():
        rows.append(
            {
                "uuid": r[0],
                "title": r[1],
                "keywords": r[2],
                "url": r[3],
                "published_at": r[4],
                "fetched_on": r[5],
                "entities": json.loads(r[6] or "[]"),
            }
        )
    conn.close()
    return rows


def _gold_target_uuids(gold_path: Path) -> set[str]:
    """Collect every UUID from _pool and relevant dicts across all gold queries."""
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    uuids: set[str] = set()
    for item in gold:
        for entry in item.get("_pool", []):
            uuids.add(entry["id"])
        uuids.update(item.get("relevant", {}).keys())
    return uuids


# ---------------------------------------------------------------------------
# Document construction
# ---------------------------------------------------------------------------


def _to_article(row: dict, description: str) -> Article:
    entities = [
        Entity(
            symbol=e.get("symbol", ""),
            name=e.get("name", ""),
            sentiment=e.get("sentiment", ""),
            industry=e.get("industry"),
        )
        for e in row["entities"]
    ]
    return Article(
        uuid=row["uuid"],
        title=row["title"],
        description=description,
        keywords=row.get("keywords", ""),
        url=row["url"],
        published_at=row["published_at"],
        fetched_on=row["fetched_on"],
        entities=entities,
    )


def _build_fulltext_content(title: str, cleaned_text: str) -> str:
    """Content string for the fulltext collection.

    Omits the 'Keywords present' line intentionally — keywords were derived from
    the original summarisation pipeline and would be a confound here. The indexed
    unit is Title + full cleaned article body.
    """
    return f"Title: {title}\nDescription: {cleaned_text}"


# ---------------------------------------------------------------------------
# Scraping
# ---------------------------------------------------------------------------


def _scrape_raw(scraper: ArticleScraper, url: str) -> str | None:
    """Try requests/newspaper3k first; fall back to stealth scrape.

    Returns raw (uncleaned) article text, or None if both paths fail.
    """
    try:
        np_article = scraper._download_article(url)
        if np_article and (np_article.text or "").strip():
            return np_article.text.strip()
    except Exception as exc:
        logger.debug(f"_download_article failed for {url}: {exc}")

    try:
        raw = scraper._stealth_scrape(url)
        if raw and raw.strip():
            return raw.strip()
    except Exception as exc:
        logger.debug(f"_stealth_scrape failed for {url}: {exc}")

    return None


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------


def _write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def _flush_if_due(path: Path, manifest: dict, processed: int) -> None:
    if processed % _FLUSH_EVERY == 0:
        _write_manifest(path, manifest)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build embeddings_fulltext ChromaDB collection from re-scraped article text."
    )
    parser.add_argument(
        "--mode",
        choices=["subset", "full"],
        default="subset",
        help="subset: only gold-pool articles; full: all 421 snapshot articles.",
    )
    parser.add_argument("--gold", default=str(DEFAULT_GOLD), help="Path to retrieval_gold.json.")
    parser.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT_DB), help="Path to corpus_snapshot/market_news.db.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Target ChromaDB collection name.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to write/read build_manifest.json.")
    args = parser.parse_args()

    gold_path = Path(args.gold)
    snapshot_path = Path(args.snapshot)
    manifest_path = Path(args.manifest)

    # --- Resume support: load existing manifest ---
    manifest: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior_ok = sum(1 for info in manifest.get("articles", {}).values() if info["status"] == "ok")
        print(f"Resuming: manifest has {len(manifest.get('articles', {}))} entries ({prior_ok} ok).")

    already_done: set[str] = {
        uid for uid, info in manifest.get("articles", {}).items() if info["status"] == "ok"
    }

    # --- Load snapshot ---
    if not snapshot_path.exists():
        print(f"Snapshot DB not found: {snapshot_path}")
        sys.exit(1)
    all_rows = _load_snapshot(snapshot_path)
    by_uuid = {r["uuid"]: r for r in all_rows}
    print(f"Snapshot: {len(by_uuid)} articles.")

    # --- Determine target UUIDs ---
    if args.mode == "subset":
        if not gold_path.exists():
            print(f"Gold file not found: {gold_path}")
            sys.exit(1)
        target_uuids = _gold_target_uuids(gold_path)
        # Restrict to UUIDs that actually exist in the snapshot
        target_uuids &= set(by_uuid.keys())
        print(f"Subset mode: {len(target_uuids)} UUIDs from gold pool/relevant sets (all in snapshot).")
    else:
        target_uuids = set(by_uuid.keys())
        print(f"Full mode: {len(target_uuids)} articles.")

    remaining = [uid for uid in sorted(target_uuids) if uid not in already_done]
    print(f"{len(already_done)} already indexed; {len(remaining)} to process.")

    if not remaining:
        print("Nothing to do. Collection is up to date.")
        return

    # --- Connect to fulltext collection ---
    client = ChromaClient(db_name=args.collection)
    print(f"Opened ChromaDB collection '{args.collection}'.")

    # --- Initialise manifest ---
    if "articles" not in manifest:
        manifest["articles"] = {}
    manifest["collection"] = args.collection
    manifest["mode"] = args.mode
    manifest["built_on"] = datetime.utcnow().isoformat() + "Z"
    results = manifest["articles"]

    succeeded = 0
    processed = 0

    with ArticleScraper() as scraper:
        for i, uuid in enumerate(remaining, 1):
            row = by_uuid[uuid]
            url = row["url"]
            print(f"[{i:3d}/{len(remaining)}] {uuid[:8]}  {url[:72]}", end=" ... ", flush=True)

            # Already in ChromaDB (handles crash between .add() and manifest write)
            try:
                existing = client.get(ids=[uuid])
                if existing.get("ids"):
                    results[uuid] = {"status": "ok", "url": url, "resumed": True}
                    print("already in collection (skip)")
                    processed += 1
                    succeeded += 1
                    _flush_if_due(manifest_path, manifest, processed)
                    continue
            except Exception:
                pass

            # Scrape
            raw = _scrape_raw(scraper, url)
            if not raw:
                results[uuid] = {"status": "failed", "url": url, "reason": "no_raw_text"}
                print("FAILED (no raw text)")
                processed += 1
                _flush_if_due(manifest_path, manifest, processed)
                continue

            # Clean
            cleaned = ArticleSummarizer._clean_text(raw)
            if len(cleaned) < _MIN_CLEANED_LEN:
                results[uuid] = {"status": "failed", "url": url, "reason": "too_short", "len": len(cleaned)}
                print(f"FAILED (cleaned len={len(cleaned)})")
                processed += 1
                _flush_if_due(manifest_path, manifest, processed)
                continue

            # Build document and index
            content = _build_fulltext_content(row["title"], cleaned)
            article = _to_article(row, description=cleaned)
            metadata = NewsDocument._build_metadata(article)

            try:
                client.add(documents=[content], metadatas=[metadata], ids=[uuid])
                results[uuid] = {"status": "ok", "url": url, "text_len": len(cleaned)}
                print(f"ok (cleaned len={len(cleaned)})")
                succeeded += 1
            except Exception as exc:
                results[uuid] = {"status": "failed", "url": url, "reason": f"chroma: {exc}"}
                print(f"FAILED (chroma: {exc})")

            processed += 1
            _flush_if_due(manifest_path, manifest, processed)

    total_ok = len(already_done) + succeeded
    manifest["total_attempted"] = len(target_uuids)
    manifest["total_succeeded"] = total_ok
    _write_manifest(manifest_path, manifest)

    print(f"\nDone. Newly indexed: {succeeded}/{len(remaining)}. Total ok: {total_ok}/{len(target_uuids)}.")
    failed = [uid for uid, info in results.items() if uid in target_uuids and info["status"] != "ok"]
    if failed:
        print(f"Failed UUIDs ({len(failed)}): see {manifest_path} for details.")
    print(f"Manifest written to {manifest_path}")
    print(f"\nNext step:  python -m backend.eval.run_retrieval --fulltext --manifest {manifest_path}")


if __name__ == "__main__":
    main()
