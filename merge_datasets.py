#!/usr/bin/env python3
"""
merge_datasets.py - Gabungkan data TMDB (jsonl) dan IMDb (csv) menjadi satu tabel film.

Proyek: "Klasifikasi Potensi Keberhasilan Komersial Film Rilisan 2020-2025 ..."

Prinsip keamanan:
  * Data mentah (data/raw) hanya DIBACA, tidak pernah ditulis/diubah. Hasil ke folder lain.
  * Tidak ada nilai yang diubah atau dibuang diam-diam: baris bermasalah diberi penanda dan
    dicatat di film_merge_issues.csv, bukan dihapus.
  * Berhenti (tanpa menulis apa pun) jika data TMDB belum lengkap (jendela gagal, id gagal,
    cek urutan revenue gagal) -- kecuali --allow-incomplete.
  * Hash SHA-256 input dihitung sebelum dan sesudah proses; jika berubah di tengah jalan
    (mis. collect_tmdb.py masih berjalan), hasil TIDAK ditulis.
  * Hasil ditulis ke berkas sementara lalu diganti-nama (atomik), dibaca ulang untuk
    verifikasi, dan tidak menimpa berkas lama kecuali --overwrite.

Kunci penggabungan: TMDB imdb_id  <->  IMDb tconst  (left join dari TMDB, relasi banyak-ke-satu).
TMDB menjadi sisi kiri karena sampel proyek ditentukan TMDB (film ber-revenue > 0).

Keluaran (folder --out-dir, default data/processed):
  film_merged.csv           tabel gabungan
  film_merge_report.json    statistik, hash, hasil pengecekan
  film_merge_issues.csv     baris yang perlu dicek manual

Pemakaian (PowerShell, dari folder yang berisi data\\):
  pip install pandas
  python merge_datasets.py --dry-run     # uji coba: tidak menulis apa pun
  python merge_datasets.py               # jalankan sungguhan
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

EXPECTED_WINDOWS = 72  # 6 tahun x 12 bulan, sama dengan collect_tmdb.py
IMDB_RENAME = {"tconst": "imdb_id", "primaryTitle": "imdb_title", "startYear": "imdb_start_year",
               "runtimeMinutes": "imdb_runtime", "genres": "imdb_genres",
               "averageRating": "imdb_rating", "numVotes": "imdb_votes"}
ISSUE_COLS = ["issue", "tmdb_id", "imdb_id", "title", "release_date", "imdb_title", "imdb_start_year"]
FINAL_COLS = ["tmdb_id", "imdb_id", "title", "original_title", "original_language", "release_date",
              "release_year", "status", "budget", "budget_known", "revenue", "tmdb_runtime",
              "popularity", "tmdb_vote_average", "tmdb_vote_count", "tmdb_genres",
              "production_countries", "imdb_matched", "imdb_title", "imdb_start_year",
              "imdb_runtime", "imdb_genres", "imdb_rating", "imdb_votes", "year_gap",
              "suspicious_year_gap", "collected_at"]


class MergeError(RuntimeError):
    """Masalah yang membuat penggabungan harus dihentikan."""


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm_key(s):
    """Rapikan kunci join: spasi dibuang, huruf kecil, string kosong -> NA."""
    s = s.astype("string").str.strip().str.lower()
    return s.where(s.fillna("") != "")


def read_json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------- Pra-pemeriksaan ----------------------------
def preflight(raw, imdb_csv):
    """Kembalikan (issues, warnings). issues = alasan berhenti; warnings = catatan saja."""
    issues, warnings = [], []
    prog = raw / "tmdb_progress.json"
    if not prog.exists():
        issues.append("tmdb_progress.json tidak ada: kelengkapan pengumpulan TMDB tidak bisa diverifikasi.")
    else:
        d = read_json_file(prog)
        done = len(set(d.get("done_windows", [])))
        if done != EXPECTED_WINDOWS:
            issues.append(f"Jendela bulan selesai {done}/{EXPECTED_WINDOWS}: jalankan ulang collect_tmdb.py.")
        if d.get("failed_windows"):
            issues.append(f"Ada jendela gagal: {sorted(d['failed_windows'])}.")
        if d.get("failed_ids"):
            issues.append(f"Ada {len(d['failed_ids'])} id film yang gagal diambil.")
        viol = sum(s.get("order_violations", 0) for s in d.get("stats", {}).values())
        if viol:
            warnings.append(f"{viol} film ber-revenue muncul setelah film revenue 0 (sebagian film "
                            f"mungkin terlewat; lihat catatan di collect_tmdb.py).")
    chk = raw / "tmdb_check_report.json"
    if not chk.exists():
        warnings.append("tmdb_check_report.json tidak ada.")
    elif not read_json_file(chk).get("passed"):
        issues.append("tmdb_check_report.json: cek urutan revenue.desc GAGAL.")
    if not (raw / "imdb_manifest.json").exists():
        warnings.append("imdb_manifest.json tidak ada: jumlah baris IMDb tidak bisa dicocokkan.")
    return issues, warnings


# --------------------------------- Pemuatan ---------------------------------
def load_tmdb(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                bad += 1
                continue
            meta = rec.get("_meta") or {}
            rows.append({
                "tmdb_id": rec.get("id"), "imdb_id": rec.get("imdb_id"),
                "title": rec.get("title"), "original_title": rec.get("original_title"),
                "original_language": rec.get("original_language"),
                "release_date": rec.get("release_date"), "status": rec.get("status"),
                "budget": rec.get("budget"), "revenue": rec.get("revenue"),
                "tmdb_runtime": rec.get("runtime"), "popularity": rec.get("popularity"),
                "tmdb_vote_average": rec.get("vote_average"), "tmdb_vote_count": rec.get("vote_count"),
                "tmdb_genres": "|".join(g["name"] for g in rec.get("genres") or [] if g.get("name")) or None,
                "production_countries": "|".join(
                    c["iso_3166_1"] for c in rec.get("production_countries") or []
                    if c.get("iso_3166_1")) or None,
                "collected_at": meta.get("collected_at"),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        raise MergeError("tmdb_movies.jsonl tidak berisi satu pun baris yang valid.")
    df["tmdb_id"] = pd.to_numeric(df["tmdb_id"], errors="coerce").astype("Int64")
    for c in ["budget", "revenue", "popularity", "tmdb_vote_average"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["tmdb_runtime", "tmdb_vote_count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["imdb_id"] = norm_key(df["imdb_id"])
    return df, bad


def load_imdb(path):
    # keep_default_na=False: judul seperti "NA"/"null" tidak ikut dianggap kosong.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")
    missing = [c for c in IMDB_RENAME if c not in df.columns]
    if missing:
        raise MergeError(f"{path.name}: kolom hilang {missing}; kolom yang ada: {list(df.columns)}")
    df = df[list(IMDB_RENAME)].rename(columns=IMDB_RENAME)
    df["imdb_id"] = norm_key(df["imdb_id"])
    for c in ["imdb_start_year", "imdb_runtime", "imdb_votes"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["imdb_rating"] = pd.to_numeric(df["imdb_rating"], errors="coerce")
    n_dup = int(df["imdb_id"].dropna().duplicated().sum())
    if n_dup:
        print(f"PERINGATAN: {n_dup} tconst ganda di IMDb; duplikat dibuang.", file=sys.stderr)
        df = df.drop_duplicates("imdb_id")
    return df, n_dup


# --------------------------------- Penggabungan -----------------------------
def merge(tmdb, imdb, y0, y1):
    steps = {"tmdb_rows_read": len(tmdb), "imdb_rows": len(imdb)}

    dup = tmdb.duplicated("tmdb_id", keep="first") | tmdb["tmdb_id"].isna()
    steps["tmdb_duplicate_or_null_id_removed"] = int(dup.sum())
    tmdb = tmdb[~dup].copy()

    tmdb["release_year"] = pd.to_datetime(tmdb["release_date"], errors="coerce").dt.year.astype("Int64")
    keep = tmdb["release_year"].between(y0, y1).fillna(False)
    steps["tmdb_outside_range_or_bad_date_removed"] = int((~keep).sum())
    tmdb = tmdb[keep].copy()
    steps["tmdb_rows_after_cleaning"] = len(tmdb)
    if tmdb.empty:
        raise MergeError("Tidak ada film TMDB tersisa setelah penyaringan tahun.")

    m = tmdb.merge(imdb, on="imdb_id", how="left", validate="m:1", indicator=True)
    if len(m) != len(tmdb):
        raise MergeError(f"Jumlah baris berubah setelah join: {len(tmdb)} -> {len(m)}.")
    m["imdb_matched"] = m["_merge"] == "both"
    m = m.drop(columns="_merge")
    m["budget_known"] = m["budget"].fillna(0) > 0
    m["year_gap"] = m["release_year"] - m["imdb_start_year"]
    m["suspicious_year_gap"] = (m["year_gap"].abs() > 1).fillna(False).astype(bool)
    return m[FINAL_COLS].sort_values(["release_date", "tmdb_id"], ignore_index=True), steps


def build_issues(m):
    has_id = m["imdb_id"].notna()
    checks = {
        "no_imdb_id": ~has_id,
        "imdb_id_not_found_in_imdb": has_id & ~m["imdb_matched"],
        "year_gap_over_1": m["imdb_matched"] & m["suspicious_year_gap"],
        "duplicate_imdb_id_in_tmdb": has_id & m["imdb_id"].duplicated(keep=False),
        "revenue_not_positive": m["revenue"].fillna(0) <= 0,
    }
    parts = [m.loc[mask, ISSUE_COLS[1:]].assign(issue=name)[ISSUE_COLS]
             for name, mask in checks.items() if mask.any()]
    issues = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ISSUE_COLS)
    return issues, {k: int(v.sum()) for k, v in checks.items()}


# -------------------------------- Penulisan ---------------------------------
def write_atomic_csv(df, path):
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def verify_readback(path, df):
    back = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(back) != len(df) or list(back.columns) != list(df.columns):
        raise MergeError(f"Verifikasi baca-ulang gagal untuk {path.name}: baris/kolom tidak sama.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Gabungkan data TMDB dan IMDb dengan aman.")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--imdb-csv", help="default: <raw-dir>/imdb_movies_2019_2026.csv")
    ap.add_argument("--year-from", type=int, default=2020)
    ap.add_argument("--year-to", type=int, default=2025)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="lanjut walau pra-pemeriksaan menemukan data TMDB tidak lengkap")
    ap.add_argument("--overwrite", action="store_true", help="boleh menimpa hasil sebelumnya")
    ap.add_argument("--dry-run", action="store_true", help="jalankan semua cek, tulis NOL berkas")
    args = ap.parse_args(argv)

    raw, out = Path(args.raw_dir), Path(args.out_dir)
    imdb_csv = Path(args.imdb_csv) if args.imdb_csv else raw / "imdb_movies_2019_2026.csv"
    tmdb_jsonl = raw / "tmdb_movies.jsonl"
    out_csv, out_report, out_issues = (out / "film_merged.csv", out / "film_merge_report.json",
                                       out / "film_merge_issues.csv")

    if raw.resolve() == out.resolve():
        sys.exit("--out-dir tidak boleh sama dengan --raw-dir: data mentah harus tetap utuh.")
    for p in (tmdb_jsonl, imdb_csv):
        if not p.exists() or p.stat().st_size == 0:
            sys.exit(f"Berkas wajib tidak ada atau kosong: {p}")
    if out_csv.exists() and not (args.overwrite or args.dry_run):
        sys.exit(f"{out_csv} sudah ada. Pindahkan/ganti nama, atau pakai --overwrite.")

    # 1) Pra-pemeriksaan
    issues_pre, warnings = preflight(raw, imdb_csv)
    for w in warnings:
        print(f"PERINGATAN: {w}", file=sys.stderr)
    if issues_pre:
        for i in issues_pre:
            print(f"MASALAH: {i}", file=sys.stderr)
        if not args.allow_incomplete:
            sys.exit("DIBATALKAN: perbaiki masalah di atas dulu (--allow-incomplete tidak disarankan).")
        print("Lanjut karena --allow-incomplete. Catat ini di laporan!", file=sys.stderr)

    # 2) Hash input sebelum membaca
    h_before = {"tmdb": sha256(tmdb_jsonl), "imdb": sha256(imdb_csv)}

    # 3) Muat, cocokkan dengan manifest, gabungkan
    tmdb, bad_lines = load_tmdb(tmdb_jsonl)
    imdb, imdb_dups = load_imdb(imdb_csv)
    manifest_path = raw / "imdb_manifest.json"
    imdb_manifest = read_json_file(manifest_path) if manifest_path.exists() else {}
    if imdb_manifest and imdb_manifest.get("rows_output") not in (None, len(imdb) + imdb_dups):
        raise MergeError(f"Baris IMDb ({len(imdb) + imdb_dups}) tidak sama dengan imdb_manifest.json "
                         f"({imdb_manifest['rows_output']}): berkas CSV berubah/terpotong?")
    merged, steps = merge(tmdb, imdb, args.year_from, args.year_to)
    steps["tmdb_bad_json_lines"] = bad_lines
    issues, issue_counts = build_issues(merged)

    # 4) Input harus tidak berubah selama proses
    h_after = {"tmdb": sha256(tmdb_jsonl), "imdb": sha256(imdb_csv)}
    if h_before != h_after:
        raise MergeError("Berkas input berubah saat diproses (collect_*.py masih jalan?). "
                         "Tidak ada hasil yang ditulis; jalankan ulang setelah pengumpulan selesai.")

    with_id = int(merged["imdb_id"].notna().sum())
    matched = int(merged["imdb_matched"].sum())
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    result = {"rows": len(merged), "with_imdb_id": with_id, "matched": matched,
              "pct_matched_of_with_id": pct(matched, with_id),
              "pct_matched_of_all": pct(matched, len(merged)),
              "budget_known": int(merged["budget_known"].sum()),
              "pct_budget_known": pct(int(merged["budget_known"].sum()), len(merged)),
              "issue_counts": issue_counts}
    report = {
        "created_at": now_iso(), "dry_run": args.dry_run,
        "year_range": [args.year_from, args.year_to],
        "inputs": {
            "tmdb": {"path": str(tmdb_jsonl), "bytes": tmdb_jsonl.stat().st_size, "sha256": h_after["tmdb"],
                     "collected_at_min": merged["collected_at"].min(),
                     "collected_at_max": merged["collected_at"].max()},
            "imdb": {"path": str(imdb_csv), "bytes": imdb_csv.stat().st_size, "sha256": h_after["imdb"],
                     "snapshot_fetched_at": {k: v.get("fetched_at")
                                             for k, v in imdb_manifest.get("files", {}).items()}}},
        "preflight": {"issues": issues_pre, "warnings": warnings,
                      "allow_incomplete": args.allow_incomplete},
        "steps": steps, "result": result,
        "null_counts": {k: int(v) for k, v in merged.isna().sum().items()},
    }

    print(f"\nTMDB dibaca {steps['tmdb_rows_read']:,} -> setelah dibersihkan "
          f"{steps['tmdb_rows_after_cleaning']:,} | IMDb {steps['imdb_rows']:,}")
    print(f"Cocok dengan IMDb: {matched:,} dari {with_id:,} film ber-imdb_id ({result['pct_matched_of_with_id']}%) "
          f"| dari seluruh film: {result['pct_matched_of_all']}%")
    print(f"Anggaran terisi (>0): {result['budget_known']:,} ({result['pct_budget_known']}%)")
    print("Masalah per jenis:", issue_counts)

    if args.dry_run:
        print("\nDRY RUN selesai: tidak ada berkas yang ditulis.")
        return 0

    # 5) Tulis (atomik) lalu verifikasi
    out.mkdir(parents=True, exist_ok=True)
    write_atomic_csv(merged, out_csv)
    verify_readback(out_csv, merged)
    write_atomic_csv(issues, out_issues)
    report["outputs"] = {"merged_csv": str(out_csv), "bytes": out_csv.stat().st_size,
                         "sha256": sha256(out_csv), "issues_csv": str(out_issues)}
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                     default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                          encoding="utf-8")
    print(f"\nSelesai -> {out_csv}\nLaporan -> {out_report}\nBaris perlu dicek -> {out_issues}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MergeError as e:
        sys.exit(f"DIBATALKAN: {e}")
