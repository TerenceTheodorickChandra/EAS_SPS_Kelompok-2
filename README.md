# EAS SPS Ganjil 2026/2027 – PINN untuk sinyal larik sensor gas

**Kelompok:** Terence Theodorick Chandra (2042251058), Ibeth Novvalent Hizbu Syawallullah Santos (2042251063),
Adzikra Maulana Fabiano Ramadhan (2042251069). Departemen Teknik Instrumentasi, Fakultas Vokasi, ITS.

Kode untuk keempat bagian dan bonus tugas EAS Sistem Pengolahan Sinyal.

## Struktur

| Berkas | Isi |
|---|---|
| `sps.py` | Implementasi sendiri Materi 1–3: DFT, konvolusi (langsung & FFT), FIR metode jendela (Kaiser), filter FIR fasa nol, desimasi, Savitzky–Golay (penghalusan & turunan, tepi mode *interp*), PSD Welch, Butterworth (bilinear + prewarping, SOS), `sosfilt` DF-II transposed, `sosfiltfilt` fasa nol, korelasi silang |
| `verify_sps.py` | Verifikasi `sps.py` terhadap SciPy (SciPy **hanya** dipakai di sini dan di perbandingan Bagian 1.3/1.4) |
| `eas_data.py` | Pembaca UCI 322/308/270, statistik cap waktu, interpolasi grid 100 Hz, desimasi dua tahap, `cache_322` |
| `eas_physics.py` | `chamber_response` (pers. 2), `MOXArray.simulate` / `MOXArray.residual` (pers. 3 dan 5), `ema_tau` |
| `eas_part1.py` | Bagian 1 (1.1–1.6) |
| `eas_pinn.py` | Bagian 2 (`part2`), Bagian 3 (`part3`), Bagian 4 (`part4`), bonus (`bonus`) |
| `run.py` | Pintu masuk tunggal: dasbor atau menjalankan bagian |
| `app.py`, `ui.py` | Dasbor Streamlit |
| `results/*.json` | `part1_metrics.json`, `part2_metrics.json`, `part3_results.json`, `part4_results.json`, `bonus_results.json` |
| `figures/*.png` | Semua figur laporan |
| `laporan/laporan_eas.pdf` | Laporan akhir (IEEE, 7 halaman); sumber LaTeX `laporan/laporan_eas.tex` |

## Menjalankan

Cara tercepat, semua lewat `run.py`:

```bash
python run.py              # buka dasbor
python run.py menu         # pilih dataset lewat menu interaktif
python run.py all          # verifikasi, Bagian 1-4, bonus, lalu tabel laporan (~50 menit)
python run.py 2 3          # bagian tertentu saja (urutan dijaga)
python run.py all --dashboard   # semua, lalu buka dasbor
```

### Memilih dataset

| Perintah | Dataset | Bagian | Berkas hasil |
|---|---|---|---|
| `python run.py --data 322` | UCI 322 etilena + CO | 1, 2, 3 | `part1/2/3_*.json` (dipakai laporan) |
| `python run.py --data 322 --mix CH4` | UCI 322 etilena + CH4 | 2, 3 | `part2_metrics_CH4.json`, `part3_results_CH4.json` |
| `python run.py --data 308` | UCI 308, sampel baku | 4 | `part4_results.json` |
| `python run.py --data 308 --samples eth-1,ace-0.3 --no-sweep` | UCI 308, sampel pilihan | 4 | `part4_results_eth-1+ace-0.3.json` |
| `python run.py --data 270` | UCI 270 | Bonus | `bonus_results.json` |

Beberapa dataset boleh sekaligus (`--data 308 270`). Hasil CH4 dan sampel non-baku disimpan
terpisah sehingga angka laporan (CO, sampel baku) tidak tertimpa. Di dasbor, dataset dipilih di
sidebar: halaman, grafik, dan tombol di halaman **Jalankan** menyesuaikan pilihan itu.

Perintah per bagian (setara):

```bash
pip install -r requirements.txt
# EAS_DATA berisi uci308/, uci270/, uci322/  (opsional: jika tidak diset, dipakai
# folder bawaan UCI di folder induk proyek)
export EAS_DATA=/path/ke/data
python eas_data.py              # mencetak ukuran ketiga dataset, membangun cache
python eas_pinn.py --part 1     # Bagian 1  (~20 s setelah cache ada)
python eas_pinn.py --part 2     # Bagian 2  (~5 menit: model utama + 4 ablasi)
python eas_pinn.py --part 3     # Bagian 3  (~20 menit: 45 run + baseline + varian transduktif)
python eas_pinn.py --part 4     # Bagian 4  (~15 menit: 3 sampel + sapuan tau_min)
python eas_pinn.py --part bonus # Bonus     (<1 menit)
```

Bagian 3 memakai model hasil Bagian 2 (`results/part2_model.pt`), jadi jalankan berurutan.

## Dasbor

```bash
pip install streamlit plotly
streamlit run app.py      # atau: python app.py
```

Halaman: Ringkasan, Bagian 1–4, Bonus (grafik interaktif dari `results/*.json`, model Bagian 2, dan
data cache), **Jalankan** (menjalankan tiap bagian di latar belakang dengan log), dan **Unduh**.
Gaya tampilan ada di `ui.py` dan `.streamlit/config.toml`.

## Catatan implementasi

* `SEED = 2026`; Bagian 3 memakai seed 2026, 2027, 2028 dan melaporkan rerata ± simpangan baku.
* Rentang UCI 322 (berkas etilena–CO): latih [1200, 19440) s, validasi [19440, 24000) s
  (20 % terakhir rentang latih), uji [24000, akhir] s. Label uji tidak dipakai untuk
  pelatihan, pemilihan λ, atau *early stopping* (tidak ada *early stopping*; λ dipilih dengan validasi).
* Kanal 2 dikeluarkan (rusak). Data sebelum t = 1200 s tidak dipakai untuk pelatihan.
* Kit starter dosen tidak tersedia saat kode ini ditulis; nama fungsi mengikuti teks soal
  (`cache_322`, `chamber_response`, `MOXArray.simulate`, `MOXArray.residual`, `part3`). Jika kit
  starter resmi dipakai, sesuaikan tanda tangannya dengan kit tersebut.
