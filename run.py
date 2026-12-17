"""Satu pintu masuk untuk proyek EAS SPS PINN.

    python run.py                       buka dasbor (sama dengan python app.py)
    python run.py menu                  pilih dataset lewat menu interaktif
    python run.py all                   jalankan semua: verifikasi, Bagian 1-4, bonus, tabel laporan
    python run.py 1 2 3 4 bonus         jalankan bagian tertentu (urutan dijaga)

Pilih dataset:
    python run.py --data 322                    UCI 322 etilena-CO   -> Bagian 1, 2, 3
    python run.py --data 322 --mix CH4          UCI 322 etilena-CH4  -> Bagian 2, 3 (hasil *_CH4.json)
    python run.py --data 308                    UCI 308 -> Bagian 4 (sampel baku eth-1, ace-1, ace-0.1-eth-1)
    python run.py --data 308 --samples eth-1,ace-1   sampel pilihan (hasil part4_results_<sampel>.json)
    python run.py --data 270                    UCI 270 -> Bonus drift
    python run.py --data 308 270                beberapa dataset sekaligus

Tambahan: --dashboard (buka dasbor setelah selesai), --no-sweep (Bagian 4 tanpa sapuan tau_min),
verify, tables, --help.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORDER = ["verify", "1", "2", "3", "4", "bonus", "tables"]
NAME = {"verify": "Verifikasi SPS", "1": "Bagian 1", "2": "Bagian 2 (~5 menit)", "3": "Bagian 3 (~25 menit)",
        "4": "Bagian 4 (~5 menit per sampel)", "bonus": "Bonus", "tables": "Tabel laporan"}
DATASETS = {
    "322": "UCI 322  gas mixtures dinamis (Bagian 1-3)",
    "308": "UCI 308  flow modulation (Bagian 4)",
    "270": "UCI 270  drift 36 bulan (Bonus)",
}


def steps_for(data, mix):
    keys = []
    for d in data:
        if d == "322":
            keys += ["1", "2", "3"] if mix == "CO" else ["2", "3"]
        elif d == "308":
            keys += ["4"]
        elif d == "270":
            keys += ["bonus"]
    return [k for k in ORDER if k in keys]


def command(key, mix, samples, no_sweep):
    if key == "verify":
        return ["verify_sps.py"]
    if key == "tables":
        return ["make_tables.py"]
    cmd = ["eas_pinn.py", "--part", key]
    if key in ("2", "3"):
        cmd += ["--mix", mix]
    if key == "4":
        if samples:
            cmd += ["--samples", samples]
        if no_sweep:
            cmd += ["--no-sweep"]
    return cmd


def run_step(key, mix="CO", samples=None, no_sweep=False):
    label = NAME[key] + (f" [{mix}]" if key in ("2", "3") and mix != "CO" else "") + \
        (f" [{samples}]" if key == "4" and samples else "")
    print(f"\n=== {label} ===", flush=True)
    t0 = time.time()
    rc = subprocess.call([sys.executable, "-u", *command(key, mix, samples, no_sweep)], cwd=ROOT)
    print(f"=== {label}: {'selesai' if rc == 0 else f'GAGAL (kode {rc})'} dalam {time.time() - t0:.0f} s ===", flush=True)
    return rc


def dashboard():
    return subprocess.call([sys.executable, str(ROOT / "app.py")], cwd=ROOT)


def _ask(prompt, valid, default):
    while True:
        a = input(f"{prompt} [{default}]: ").strip() or default
        if all(x in valid for x in a.replace(",", " ").split()):
            return a.replace(",", " ").split()
        print(f"  pilihan harus salah satu dari: {', '.join(valid)}")


def menu():
    print("\nDataset yang ingin diproses:")
    opts = {"1": ("322", "CO"), "2": ("322", "CH4"), "3": ("308", None), "4": ("270", None)}
    print("  1) UCI 322 etilena + CO   (Bagian 1, 2, 3)")
    print("  2) UCI 322 etilena + CH4  (Bagian 2, 3; hasil disimpan terpisah *_CH4)")
    print("  3) UCI 308 flow modulation (Bagian 4)")
    print("  4) UCI 270 drift          (Bonus)")
    print("  5) Semua (seperti 'python run.py all')")
    pick = _ask("Pilih nomor (boleh beberapa, mis. 1 3)", list("12345"), "1")
    if "5" in pick:
        return ["all"]
    data, mix, args = [], "CO", []
    for p in pick:
        d, m = opts[p]
        data.append(d)
        if m:
            mix = m
    if "1" in pick and "2" in pick:
        print("  Catatan: CO dan CH4 dijalankan berurutan.")
    if "3" in pick:
        import eas_data as ed
        labs = sorted(set(ed.load_308()["meta"]["lab"]))
        print("  Sampel UCI 308 yang tersedia:\n   " + ", ".join(labs))
        s = input("  Sampel (pisahkan koma, Enter = eth-1,ace-1,ace-0.1-eth-1): ").strip()
        if s:
            args += ["--samples", s]
        if input("  Lewati sapuan tau_min agar lebih cepat? (y/N): ").strip().lower() == "y":
            args.append("--no-sweep")
    if "1" in pick and "2" in pick:
        return [["--data", *sorted(set(data)), "--mix", "CO", *args], ["--data", "322", "--mix", "CH4"]]
    return ["--data", *sorted(set(data)), "--mix", mix, *args]


def parse(argv):
    opt = {"mix": "CO", "samples": None, "no_sweep": False, "dashboard": False, "data": [], "steps": []}
    it = iter(argv)
    for a in it:
        al = a.lower()
        if al == "--mix":
            opt["mix"] = next(it, "CO").upper()
        elif al == "--samples":
            opt["samples"] = next(it, None)
        elif al == "--no-sweep":
            opt["no_sweep"] = True
        elif al == "--dashboard":
            opt["dashboard"] = True
        elif al == "--data":
            pass
        elif al in DATASETS:
            opt["data"].append(al)
        elif al == "all":
            opt["steps"] = list(ORDER)
        elif al in ORDER:
            opt["steps"].append(al)
        else:
            raise ValueError(a)
    if opt["mix"] not in ("CO", "CH4"):
        raise ValueError(f"--mix {opt['mix']}")
    return opt


def execute(argv):
    try:
        o = parse(argv)
    except ValueError as e:
        print(f"Argumen tidak dikenal: {e}\n{__doc__}")
        return 2
    keys = list(o["steps"])
    keys += [k for k in steps_for(o["data"], o["mix"]) if k not in keys]
    keys = [k for k in ORDER if k in keys]
    if not keys:
        print(__doc__)
        return 2
    if "3" in keys and "2" not in keys:
        sfx = "" if o["mix"] == "CO" else f"_{o['mix']}"
        if not (ROOT / "results" / f"part2_model{sfx}.pt").exists():
            print(f"Bagian 3 butuh results/part2_model{sfx}.pt: jalankan Bagian 2 dulu.")
            return 2
    for k in keys:
        if run_step(k, o["mix"], o["samples"], o["no_sweep"]) != 0:
            print("Dihentikan karena langkah di atas gagal.")
            return 1
    if "tables" not in keys:
        run_step("tables")
    print("\nSelesai. Hasil di results/, figur di figures/, tabel di laporan/tables/.")
    return 0


def main(argv):
    args = list(argv)
    if not args or [a.lower() for a in args] == ["dashboard"]:
        return dashboard()
    if args[0].lower() in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    want_dash = "--dashboard" in args
    if args[0].lower() == "menu":
        chosen = menu()
        runs = chosen if chosen and isinstance(chosen[0], list) else [chosen]
        for r in runs:
            print("\n> python run.py " + " ".join(r))
            rc = execute(r)
            if rc:
                return rc
        if input("\nBuka dasbor sekarang? (Y/n): ").strip().lower() != "n":
            return dashboard()
        return 0
    rc = execute([a for a in args if a != "--dashboard"])
    if rc == 0 and want_dash:
        return dashboard()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
