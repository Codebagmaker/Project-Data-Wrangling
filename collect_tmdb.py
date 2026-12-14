#!/usr/bin/env python3
"""
collect_tmdb.py - Pengumpulan data film TMDB rilisan 2020-2025 (Pendekatan B: urut revenue)

Proyek: "Klasifikasi Potensi Keberhasilan Komersial Film Rilisan 2020-2025 ..."

Ide:
  Label "profitabel atau tidak" hanya bisa dihitung untuk film yang revenue-nya terisi.
  Maka film diambil per bulan dengan discover sort_by=revenue.desc: film ber-revenue
  muncul paling depan, dan pengambilan detail BERHENTI begitu ditemui STOP_ZEROS film
  berturut-turut ber-revenue 0. Tidak ada saringan vote_count, jadi tidak bias ke film populer.

Alur:
  1. Cek asumsi (otomatis di awal; --check-only untuk hanya ini):
     memastikan urutan revenue.desc TMDB benar-benar menaruh film ber-revenue di depan
     dan film ber-revenue 0 di belakang. Gagal -> berhenti sebelum membuang request.
  2. 72 jendela bulanan diproses paralel; semua film revenue > 0 disimpan MENTAH.
  3. Aman dihentikan (Ctrl+C) dan dilanjutkan: jalankan ulang perintah yang sama.

Keluaran (folder --out-dir, default data/raw):
  tmdb_movies.jsonl       satu JSON mentah dari /movie/{id} per baris + kunci "_meta"
                          (collected_at, window, rank). popularity adalah SNAPSHOT saat
                          collected_at, bukan saat rilis.
  tmdb_progress.json      jendela selesai/gagal, id gagal, statistik per jendela
  tmdb_check_report.json  hasil cek asumsi urutan revenue

Pemakaian (PowerShell):
  pip install requests
  $env:TMDB_API_KEY="kunci_v3_anda"      # atau $env:TMDB_TOKEN="read_access_token_v4"
  python collect_tmdb.py --check-only    # uji asumsi dulu (+/- 75 request)
  python collect_tmdb.py                 # pengumpulan penuh

Catatan sampling yang perlu masuk laporan: include_adult=false; film dipilih berdasarkan
primary_release_date; hanya film dengan revenue > 0 yang diambil.
"""
import argparse
import calendar
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

# ------------------------------- Konfigurasi -------------------------------
START, END = date(2020, 1, 1), date(2025, 12, 31)
BASE = "https://api.themoviedb.org/3"
PAGE_SIZE, MAX_PAGES = 20, 500
DEFAULT_STOP_ZEROS = 20  # berhenti setelah sekian film berturut-turut ber-revenue 0

# Bulan yang pasti punya film ber-revenue, dipakai untuk menguji asumsi urutan
CHECK_MONTHS = [
    (date(2022, 3, 1), date(2022, 3, 31)),
    (date(2023, 10, 1), date(2023, 10, 31)),
    (date(2025, 6, 1), date(2025, 6, 30)),
]
CHECK_HEAD, CHECK_TAIL = 15, 10


class AuthError(RuntimeError):
    """API key/token ditolak: hentikan seluruh proses."""


class ApiError(RuntimeError):
    """Error TMDB yang tidak bisa diatasi dengan mengulang."""


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------ Klien HTTP ---------------------------------
class Client:
    def __init__(self, rps=20):
        self.rps = rps
        self.s = requests.Session()
        self.params = {}
        token, key = os.getenv("TMDB_TOKEN"), os.getenv("TMDB_API_KEY")
        if token:
            self.s.headers["Authorization"] = f"Bearer {token}"
        elif key:
            self.params["api_key"] = key
        else:
            sys.exit("Isi environment variable TMDB_API_KEY (v3) atau TMDB_TOKEN (v4).")
        self.lock = threading.Lock()
        self.next_at = 0.0

    def _wait(self):
        """Throttle aman antar-thread: jaga jarak 1/rps detik antar request."""
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_at)
            self.next_at = slot + 1 / self.rps
        if slot > now:
            time.sleep(slot - now)

    def get(self, path, **params):
        """GET JSON. 404 -> None. Mengulang hanya untuk 429, 5xx, dan gangguan jaringan."""
        last = None
        for attempt in range(6):
            self._wait()
            try:
                r = self.s.get(f"{BASE}{path}", params={**self.params, **params}, timeout=20)
            except requests.RequestException as e:
                last = repr(e)
                time.sleep(min(2 ** attempt, 30))
                continue
            code = r.status_code
            if code == 200:
                try:
                    return r.json()
                except ValueError:
                    last = "respons bukan JSON"
                    time.sleep(min(2 ** attempt, 30))
                    continue
            if code == 404:
                return None
            if code in (401, 403):
                raise AuthError(f"{code}: API key/token ditolak TMDB.")
            if code == 429:
                last = "429"
                time.sleep(float(r.headers.get("Retry-After", 2)))
                continue
            if code >= 500:
                last = str(code)
                time.sleep(min(2 ** attempt, 30))
                continue
            raise ApiError(f"{code} pada {path}: {r.text[:200]}")
        raise ApiError(f"Menyerah setelah 6 percobaan pada {path} (terakhir: {last})")


# ---------------------------- Penyimpanan & progres ------------------------
class Store:
    """JSONL append-only, aman antar-thread, tahan terhadap baris terpotong akibat crash."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.ids = set()
        if path.exists() and path.stat().st_size > 0:
            with open(path, "rb+") as f:
                raw = f.read()
                if not raw.endswith(b"\n"):
                    # Baris terakhir terpotong (crash saat menulis): buang, film itu akan
                    # diambil ulang. Dengan begitu SEMUA baris di file tetap JSON valid.
                    raw = raw[: raw.rfind(b"\n") + 1]
                    f.truncate(len(raw))
            for line in raw.decode("utf-8").splitlines():
                try:
                    self.ids.add(json.loads(line)["id"])
                except (ValueError, KeyError):
                    continue
        self.fh = open(path, "a", encoding="utf-8")

    def has(self, movie_id):
        with self.lock:
            return movie_id in self.ids

    def add(self, record, meta):
        with self.lock:
            if record["id"] in self.ids:
                return False
            self.fh.write(json.dumps({**record, "_meta": meta}, ensure_ascii=False) + "\n")
            self.fh.flush()
            self.ids.add(record["id"])
            return True

    def count(self):
        with self.lock:
            return len(self.ids)

    def close(self):
        self.fh.close()


class Progress:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data = {"done_windows": [], "failed_windows": {}, "failed_ids": [], "stats": {}}
        if path.exists():
            self.data.update(json.loads(path.read_text(encoding="utf-8")))

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atomik: file progres tidak pernah setengah tertulis

    def is_done(self, key):
        with self.lock:
            return key in self.data["done_windows"]

    def finish_window(self, key, stats, failed_ids):
        with self.lock:
            if key not in self.data["done_windows"]:
                self.data["done_windows"].append(key)
            self.data["failed_windows"].pop(key, None)
            self.data["stats"][key] = stats
            for i in failed_ids:
                if i not in self.data["failed_ids"]:
                    self.data["failed_ids"].append(i)
            self._save()

    def fail_window(self, key, reason):
        with self.lock:
            self.data["failed_windows"][key] = reason
            self._save()

    def set_failed_ids(self, ids):
        with self.lock:
            self.data["failed_ids"] = list(ids)
            self._save()


# ------------------------------ Logika inti --------------------------------
def month_windows():
    d = START
    while d <= END:
        last = date(d.year, d.month, calendar.monthrange(d.year, d.month)[1])
        yield d, min(last, END)
        d = last + timedelta(days=1)


def discover(c, d0, d1, page):
    return c.get("/discover/movie", **{
        "primary_release_date.gte": d0.isoformat(),
        "primary_release_date.lte": d1.isoformat(),
        "include_adult": "false",
        "include_video": "false",
        "language": "en-US",
        "sort_by": "revenue.desc",
        "page": page,
    }) or {}


def revenue_of(c, movie_id):
    d = c.get(f"/movie/{movie_id}")
    return (d.get("revenue") or 0) if d else None


def check_sort_assumption(c, out_dir: Path):
    """Uji asumsi inti: revenue.desc menaruh film ber-revenue di depan, yang 0 di belakang."""
    report, ok = [], True
    for d0, d1 in CHECK_MONTHS:
        first = discover(c, d0, d1, 1)
        total, pages = first.get("total_results", 0), min(first.get("total_pages", 1), MAX_PAGES)
        head_ids = [m["id"] for m in first.get("results", [])][:CHECK_HEAD]
        head = [revenue_of(c, i) or 0 for i in head_ids]
        tail = []
        if pages >= 3:
            last = discover(c, d0, d1, pages)
            tail_ids = [m["id"] for m in last.get("results", [])][-CHECK_TAIL:]
            tail = [revenue_of(c, i) or 0 for i in tail_ids]
        head_ok = bool(head) and head[0] > 0 and all(a >= b for a, b in zip(head, head[1:]))
        tail_ok = bool(tail) and all(r == 0 for r in tail)
        report.append({"window": f"{d0:%Y-%m}", "total_results": total, "pages": pages,
                       "head_revenue": head, "tail_revenue": tail,
                       "head_ok": head_ok, "tail_ok": tail_ok})
        ok &= head_ok and tail_ok
        print(f"[cek {d0:%Y-%m}] film={total:,} | depan menurun & >0: {'OK' if head_ok else 'GAGAL'} "
              f"| belakang semua 0: {'OK' if tail_ok else 'GAGAL'}")
    (out_dir / "tmdb_check_report.json").write_text(
        json.dumps({"checked_at": now_iso(), "passed": ok, "months": report}, indent=2),
        encoding="utf-8")
    if ok:
        print("CEK LULUS: urutan revenue.desc sesuai asumsi.")
    else:
        print("CEK GAGAL: urutan revenue.desc TIDAK sesuai asumsi. Pengumpulan dihentikan; "
              "lihat tmdb_check_report.json dan kabari saya hasilnya.")
    return ok


def collect_window(c, store, win, stop_zeros, stop_evt):
    """Kumpulkan film ber-revenue satu bulan. Kembalikan (statistik, id_gagal)."""
    d0, d1 = win
    key = f"{d0:%Y-%m}"
    st = {"total_results": None, "saved": 0, "already_saved": 0, "zero_seen": 0,
          "order_violations": 0, "stopped_by": None}
    failed, zero_streak, seen_zero, rank = [], 0, False, 0
    for page in range(1, MAX_PAGES + 1):
        if stop_evt.is_set():
            st["stopped_by"] = "interrupted"
            return st, failed
        data = discover(c, d0, d1, page)
        if st["total_results"] is None:
            st["total_results"] = data.get("total_results", 0)
        results = data.get("results", [])
        if not results:
            st["stopped_by"] = "end_of_results"
            return st, failed
        for item in results:
            if stop_evt.is_set():
                st["stopped_by"] = "interrupted"
                return st, failed
            rank += 1
            movie_id = item["id"]
            if store.has(movie_id):  # sudah tersimpan (resume) => revenue > 0 sudah diketahui
                st["already_saved"] += 1
                zero_streak = 0
                continue
            try:
                detail = c.get(f"/movie/{movie_id}")
            except ApiError:
                failed.append(movie_id)
                continue
            if detail is None:  # film sudah dihapus dari TMDB
                continue
            if (detail.get("revenue") or 0) > 0:
                if seen_zero:
                    st["order_violations"] += 1  # revenue > 0 muncul setelah 0: urutan tak sesuai
                zero_streak = 0
                store.add(detail, {"collected_at": now_iso(), "window": key, "rank": rank})
                st["saved"] += 1
            else:
                seen_zero = True
                st["zero_seen"] += 1
                zero_streak += 1
                if zero_streak >= stop_zeros:
                    st["stopped_by"] = "zero_revenue"
                    return st, failed
        if page >= min(data.get("total_pages", 1), MAX_PAGES):
            st["stopped_by"] = "end_of_results"
            return st, failed
    st["stopped_by"] = "max_pages"
    return st, failed


def retry_failed(c, store, progress):
    ids = list(progress.data["failed_ids"])
    if not ids:
        return
    print(f"Mengulang {len(ids)} film yang gagal pada run sebelumnya ...")
    still = []
    for movie_id in ids:
        if store.has(movie_id):
            continue
        try:
            detail = c.get(f"/movie/{movie_id}")
        except ApiError:
            still.append(movie_id)
            continue
        if detail and (detail.get("revenue") or 0) > 0:
            store.add(detail, {"collected_at": now_iso(),
                               "window": (detail.get("release_date") or "")[:7] or "retry",
                               "rank": None})
    progress.set_failed_ids(still)


# ---------------------------------- Main -----------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Kumpulkan film TMDB 2020-2025 (urut revenue).")
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rps", type=float, default=20, help="batas request/detik (TMDB ~40-50)")
    ap.add_argument("--stop-zeros", type=int, default=DEFAULT_STOP_ZEROS)
    ap.add_argument("--check-only", action="store_true", help="hanya uji asumsi urutan revenue")
    ap.add_argument("--skip-check", action="store_true", help="lewati uji asumsi (tidak disarankan)")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = Client(args.rps)

    if args.check_only or not args.skip_check:
        if not check_sort_assumption(client, out):
            return 2
        if args.check_only:
            return 0

    store = Store(out / "tmdb_movies.jsonl")
    progress = Progress(out / "tmdb_progress.json")
    stop = threading.Event()
    pending = [w for w in month_windows() if not progress.is_done(f"{w[0]:%Y-%m}")]
    print(f"Jendela: {len(pending)} belum selesai dari 72 | film tersimpan: {store.count():,}")

    retry_failed(client, store, progress)

    def run_window(win):
        key = f"{win[0]:%Y-%m}"
        try:
            st, failed = collect_window(client, store, win, args.stop_zeros, stop)
        except ApiError as e:
            progress.fail_window(key, str(e))
            print(f"[{key}] GAGAL (akan diulang pada run berikutnya): {e}", flush=True)
            return
        if st["stopped_by"] == "interrupted":
            return  # belum tuntas: jangan ditandai selesai
        progress.finish_window(key, st, failed)
        print(f"[{key}] total TMDB {st['total_results']:,} | baru {st['saved']} | "
              f"sudah ada {st['already_saved']} | gagal {len(failed)} | "
              f"urutan menyimpang {st['order_violations']} | berhenti: {st['stopped_by']}", flush=True)

    ex = ThreadPoolExecutor(args.workers)
    try:
        futures = [ex.submit(run_window, w) for w in pending]
        for f in as_completed(futures):
            f.result()  # AuthError dan bug tak terduga muncul di sini
    except KeyboardInterrupt:
        stop.set()
        print("\nDihentikan. Progres tersimpan; jalankan ulang perintah yang sama untuk melanjutkan.")
    except BaseException:
        stop.set()
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        store.close()

    d = progress.data
    violations = sum(s.get("order_violations", 0) for s in d["stats"].values())
    print(f"\nSelesai: {len(d['done_windows'])}/72 jendela | {store.count():,} film tersimpan | "
          f"jendela gagal: {len(d['failed_windows'])} | id gagal: {len(d['failed_ids'])}")
    if violations:
        print(f"PERINGATAN: {violations} film ber-revenue muncul setelah film ber-revenue 0. "
              f"Sebagian film mungkin terlewat; naikkan --stop-zeros lalu hapus jendela terkait "
              f"dari done_windows di tmdb_progress.json untuk mengulang.")
    return 0 if not d["failed_windows"] else 1


if __name__ == "__main__":
    sys.exit(main())
