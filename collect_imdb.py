#!/usr/bin/env python3
"""
collect_imdb.py - Sumber kedua: dataset resmi IMDb (non-komersial), film 2019-2026.

Proyek: "Klasifikasi Potensi Keberhasilan Komersial Film Rilisan 2020-2025 ..."

Mengapa 2019-2026 padahal proyek 2020-2025: tahun rilis di IMDb (startYear) kadang berbeda
satu tahun dari primary_release_date TMDB (premier festival, rilis akhir tahun). Penyempitan
ke 2020-2025 dilakukan nanti di tahap wrangling, setelah kedua sumber digabung.

Alur:
  1. Unduh title.basics.tsv.gz dan title.ratings.tsv.gz dari datasets.imdbws.com
     (dilewati jika berkas sudah ada; --refresh untuk unduh ulang). Setiap unduhan diverifikasi
     (ukuran + integritas gzip) sebelum dipakai, sehingga unduhan terpotong tidak pernah lolos.
  2. Saring: titleType == movie, isAdult == 0 (selaras include_adult=false di TMDB),
     startYear dalam rentang. Gabungkan rating (left join: film tanpa rating tetap ada).
  3. Jika data TMDB (tmdb_movies.jsonl) ada di folder yang sama, hitung berapa persen film TMDB
     yang imdb_id-nya ditemukan di hasil ini -> imdb_join_report.json.

Keluaran (folder --out-dir, default data/raw):
  imdb/title.basics.tsv.gz, imdb/title.ratings.tsv.gz   berkas asli
  imdb_movies_<dari>_<sampai>.csv                       hasil saringan (nilai '\\N' -> kosong)
  imdb_manifest.json                                    sumber, waktu, ukuran, sha256, jumlah baris
  imdb_join_report.json                                 (bila data TMDB tersedia)

Pemakaian (PowerShell):
  pip install requests pandas
  python collect_imdb.py
  python collect_imdb.py --basics C:\\path\\title.basics.tsv.gz --ratings C:\\path\\title.ratings.tsv.gz

Catatan untuk laporan:
  * Lisensi: dataset ini untuk penggunaan pribadi/non-komersial; cantumkan sumbernya
    (IMDb, https://developer.imdb.com/non-commercial-datasets/).
  * averageRating dan numVotes adalah SNAPSHOT saat diunduh (tercatat di manifest), bukan saat
    rilis -- keterbatasan yang sama dengan popularity TMDB.
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://datasets.imdbws.com/"
FILES = {"basics": "title.basics.tsv.gz", "ratings": "title.ratings.tsv.gz"}
BASICS_COLS = ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult",
               "startYear", "endYear", "runtimeMinutes", "genres"]
RATINGS_COLS = ["tconst", "averageRating", "numVotes"]
CHUNK = 500_000


class SchemaError(RuntimeError):
    """Format berkas IMDb tidak sesuai dugaan (kolom hilang)."""


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------- Unduhan -----------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_gzip(path):
    """Baca seluruh isi gzip: unduhan terpotong/rusak akan melempar error di sini."""
    if path.stat().st_size == 0:
        raise OSError("berkas kosong")
    with gzip.open(path, "rb") as f:
        while f.read(1 << 22):
            pass


def download(url, dest, retries=3):
    """Unduh ke .part, verifikasi, lalu ganti nama; dest tidak pernah berisi berkas setengah jadi."""
    part = dest.with_name(dest.name + ".part")
    last = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=60,
                              headers={"Accept-Encoding": "identity"}) as r:
                r.raise_for_status()
                expected, written = r.headers.get("Content-Length"), 0
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        written += len(chunk)
            if expected and written != int(expected):
                raise OSError(f"ukuran tidak cocok: {written} dari {expected} byte")
            verify_gzip(part)
            part.replace(dest)
            return
        except (requests.RequestException, OSError, EOFError, zlib.error) as e:
            last = e
            print(f"  percobaan {attempt}/{retries} gagal: {e!r}", file=sys.stderr)
            time.sleep(min(2 ** attempt, 20))
    part.unlink(missing_ok=True)
    raise RuntimeError(f"Gagal mengunduh {url}: {last!r}")


# ------------------------------- Pemrosesan --------------------------------
def read_tsv_chunks(path, expected_cols):
    # QUOTE_NONE penting: judul IMDb memuat tanda kutip tanpa escape.
    # na_values=['\N'] + keep_default_na=False: hanya '\N' yang dianggap kosong
    # (judul seperti "NA" atau "null" tidak ikut terhapus).
    reader = pd.read_csv(path, sep="\t", dtype=str, na_values=["\\N"], keep_default_na=False,
                         quoting=csv.QUOTE_NONE, encoding="utf-8", chunksize=CHUNK)
    first = True
    for chunk in reader:
        if first:
            missing = [c for c in expected_cols if c not in chunk.columns]
            if missing:
                raise SchemaError(f"{Path(path).name}: kolom hilang {missing}; "
                                  f"kolom yang ada: {list(chunk.columns)}. "
                                  f"Format dataset IMDb mungkin berubah.")
            first = False
        yield chunk


def filter_basics(path, y0, y1):
    parts, scanned = [], 0
    for ch in read_tsv_chunks(path, BASICS_COLS):
        scanned += len(ch)
        year = pd.to_numeric(ch["startYear"], errors="coerce")
        keep = (ch["titleType"] == "movie") & (ch["isAdult"] == "0") & year.between(y0, y1)
        parts.append(ch.loc[keep, BASICS_COLS])
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=BASICS_COLS)
    return df, scanned


def filter_ratings(path, tconsts):
    parts = [ch.loc[ch["tconst"].isin(tconsts), RATINGS_COLS]
             for ch in read_tsv_chunks(path, RATINGS_COLS)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RATINGS_COLS)


def check_join(tmdb_jsonl, tconsts):
    """Seberapa banyak film TMDB yang imdb_id-nya ada di hasil IMDb?"""
    total = with_id = matched = 0
    unmatched = []
    with open(tmdb_jsonl, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            total += 1
            imdb_id = rec.get("imdb_id")
            if not imdb_id:
                continue
            with_id += 1
            if imdb_id in tconsts:
                matched += 1
            elif len(unmatched) < 10:
                unmatched.append({"imdb_id": imdb_id, "title": rec.get("title"),
                                  "release_date": rec.get("release_date")})
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    return {"tmdb_films": total, "with_imdb_id": with_id, "matched": matched,
            "pct_matched_of_with_id": pct(matched, with_id),
            "pct_matched_of_all": pct(matched, total), "unmatched_sample": unmatched}


# ----------------------------------- Main ----------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Unduh & saring dataset resmi IMDb (film).")
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--year-from", type=int, default=2019)
    ap.add_argument("--year-to", type=int, default=2026)
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--basics", help="pakai berkas title.basics.tsv.gz lokal (lewati unduhan)")
    ap.add_argument("--ratings", help="pakai berkas title.ratings.tsv.gz lokal (lewati unduhan)")
    ap.add_argument("--refresh", action="store_true", help="unduh ulang walau berkas sudah ada")
    args = ap.parse_args(argv)
    if bool(args.basics) != bool(args.ratings):
        ap.error("--basics dan --ratings harus diberikan bersamaan")
    if args.year_from > args.year_to:
        ap.error("--year-from tidak boleh lebih besar dari --year-to")

    out = Path(args.out_dir)
    raw = out / "imdb"
    raw.mkdir(parents=True, exist_ok=True)

    sources = {}
    if args.basics:
        paths = {"basics": Path(args.basics), "ratings": Path(args.ratings)}
        for k, p in paths.items():
            if not p.exists():
                sys.exit(f"Berkas tidak ditemukan: {p}")
            sources[k] = {"source": "lokal", "fetched_at": now_iso()}
    else:
        paths = {k: raw / name for k, name in FILES.items()}
        for k, name in FILES.items():
            url = args.base_url.rstrip("/") + "/" + name
            if paths[k].exists() and not args.refresh:
                print(f"{name}: sudah ada, dilewati (pakai --refresh untuk unduh ulang)")
                fetched = datetime.fromtimestamp(paths[k].stat().st_mtime, timezone.utc)
                sources[k] = {"source": url, "fetched_at": fetched.isoformat(timespec="seconds")}
            else:
                print(f"{name}: mengunduh dari {url} ...")
                download(url, paths[k])
                sources[k] = {"source": url, "fetched_at": now_iso()}

    print("Menyaring title.basics ...")
    basics, scanned = filter_basics(paths["basics"], args.year_from, args.year_to)
    if not basics["tconst"].is_unique:
        print("PERINGATAN: ada tconst ganda di basics; duplikat dibuang.", file=sys.stderr)
        basics = basics.drop_duplicates("tconst")
    print("Menyaring title.ratings ...")
    ratings = filter_ratings(paths["ratings"], set(basics["tconst"]))
    ratings = ratings.drop_duplicates("tconst")
    movies = (basics.merge(ratings, on="tconst", how="left")
                    .sort_values(["startYear", "tconst"], ignore_index=True))

    csv_path = out / f"imdb_movies_{args.year_from}_{args.year_to}.csv"
    movies.to_csv(csv_path, index=False, encoding="utf-8")

    manifest = {
        "created_at": now_iso(),
        "filters": {"titleType": "movie", "isAdult": "0",
                    "startYear": [args.year_from, args.year_to]},
        "basics_rows_scanned": scanned,
        "rows_output": len(movies),
        "rows_with_rating": int(movies["averageRating"].notna().sum()),
        "files": {k: {**sources[k], "path": str(paths[k]),
                      "bytes": paths[k].stat().st_size, "sha256": sha256(paths[k])}
                  for k in paths},
        "output_csv": str(csv_path),
    }
    (out / "imdb_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nSelesai: {len(movies):,} film ({manifest['rows_with_rating']:,} punya rating) "
          f"dari {scanned:,} baris basics -> {csv_path}")
    print("Film per startYear:", movies["startYear"].value_counts().sort_index().to_dict())

    tmdb = out / "tmdb_movies.jsonl"
    if tmdb.exists():
        rep = check_join(tmdb, set(movies["tconst"]))
        (out / "imdb_join_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nCek penggabungan dengan TMDB: {rep['matched']:,} dari {rep['with_imdb_id']:,} "
              f"film ber-imdb_id ditemukan di IMDb ({rep['pct_matched_of_with_id']}%); "
              f"{rep['tmdb_films']:,} film TMDB total.")
    else:
        print("\n(Data TMDB belum ada di folder ini; cek penggabungan dilewati.)")
    print("Sumber: IMDb (https://developer.imdb.com/non-commercial-datasets/), "
          "penggunaan non-komersial -- cantumkan di laporan.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
