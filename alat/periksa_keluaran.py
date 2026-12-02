"""Jalankan setiap listing buku dan cocokkan keluarannya dengan buku.

Keluaran yang tercetak di buku disimpan di alat/keluaran_buku/<bab>/<skrip>.txt.
Skrip ini menjalankan setiap listing (dari foldernya sendiri, seperti petunjuk
di buku) dan membandingkan keluarannya baris demi baris.

Pemakaian (dari folder akar repositori):
    python alat/periksa_keluaran.py              # semua bab dan Lampiran A
    python alat/periksa_keluaran.py 3 7 A        # hanya Bab 3, Bab 7, Lampiran A

Status per listing: OK (cocok), XX (beda, disertai diff), !! (gagal/timeout).
Listing dijalankan di salinan sementara agar berkas keluaran (misalnya gambar)
tidak mengotori folder kode.
"""
import difflib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

AKAR = pathlib.Path(__file__).resolve().parent.parent
HARAPAN = AKAR / "alat" / "keluaran_buku"


def kode_bab(berkas: str) -> str:
    folder = berkas.split("/")[0]  # bab07 atau lampA
    return "A" if folder == "lampA" else str(int(folder[3:]))


def main() -> int:
    pilih = {a.upper().lstrip("0") for a in sys.argv[1:]}
    daftar = json.loads((AKAR / "alat" / "daftar_listing.json").read_text(encoding="utf-8"))
    tmp = pathlib.Path(tempfile.mkdtemp()) / "kode"
    shutil.copytree(AKAR / "kode", tmp, ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
    hasil = {"OK": 0, "XX": 0, "!!": 0}
    try:
        for item in daftar:
            berkas = item["berkas"]
            harap = HARAPAN / (berkas[:-3] + ".txt")
            if not harap.exists() or (pilih and kode_bab(berkas) not in pilih):
                continue
            f = tmp / berkas
            try:
                r = subprocess.run([sys.executable, f.name], cwd=f.parent, env=env,
                                   capture_output=True, text=True, timeout=1800)
            except subprocess.TimeoutExpired:
                print(f"!! {berkas}: timeout")
                hasil["!!"] += 1
                continue
            buku = [b.rstrip() for b in harap.read_text(encoding="utf-8").rstrip("\n").splitlines()]
            jalan = [b.rstrip() for b in r.stdout.rstrip("\n").splitlines()]
            if r.returncode != 0:
                print(f"!! {berkas}: {r.stderr.strip()[-300:]}")
                hasil["!!"] += 1
            elif buku == jalan:
                print(f"OK {berkas}")
                hasil["OK"] += 1
            else:
                print(f"XX {berkas}")
                hasil["XX"] += 1
                for b in difflib.unified_diff(buku, jalan, "buku", "jalan", lineterm="", n=0):
                    print("   ", b)
            sys.stdout.flush()
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)
    print(f"\nringkasan: {hasil['OK']} cocok, {hasil['XX']} beda, {hasil['!!']} gagal")
    return 0 if hasil["XX"] == hasil["!!"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
