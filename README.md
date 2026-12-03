
Nama    : Ilham Notohusodo
NIM     : 24120500018   

Kasus A: Deteksi penipuan pembukaan rekening bank

Sebuah bank digital menerima ribuan pengajuan buka rekening online setiap hari. Sebagian kecil diajukan penipu, misalnya dengan identitas palsu atau untuk menampung uang hasil kejahatan. Tim risiko ingin setiap pengajuan baru diberi skor: seberapa mungkin pengajuan ini penipuan

Data: Bank Account Fraud (BAF) varian base, bulan 0-3. Satu baris = satu pengajuan, dengan satu kolom label penipuan
Tujuan: tangkap sebanyak mungkin penipu, dengan syarat nasabah jujur yang ikut tertandai paling banyak 5%. Setiap nasabah jujur yang tertandai berarti calon pelanggan hilang dan tambahan kerja verifikasi manual
Angka yang dilaporkan: persentase penipu yang tertangkap saat nasabah jujur yang salah tertandai dibatasi 5% (TPR pada FPR 5%)

Kasus A
Bank Account Fraud (BAF), unduh di Kaggle: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022. Pakai varian Base saja, baris dengan kolom month 0-3. Penjelasan kolom ada di datasheet pada repo resmi: https://github.com/feedzai/bank-account-fraud


# Deteksi Penipuan Pembukaan Rekening Bank (BAF Base, bulan 0-3)

Skor kemungkinan penipuan untuk tiap pengajuan rekening baru. Tujuan: tangkap penipu sebanyak mungkin dengan nasabah jujur tertandai maksimal 5% (metrik: **TPR pada FPR 5%**).

## Data
`Base.csv` (Kaggle BAF, via `kagglehub`), hanya `month` 0-3: 547.975 dari 1.000.000 baris. `device_fraud_count` dibuang karena konstan (selalu 0).

## Metode
- **Preprocessing** (satu `Pipeline`, jadi model menerima tabel mentah dan bebas data leakage): nilai `-1` pada kolom penanda missing value (mis. `prev_address_months_count`, `bank_months_count`) diisi median data latih plus kolom penanda "hilang"; 5 kolom kategorikal di-encode ordinal dan dibaca sebagai kategori. `intended_balcon_amount` bernilai negatif kontinu (bukan `-1`), dibaca langsung.
- **Model:** `HistGradientBoostingClassifier` (scikit-learn), 29 fitur; `fraud_bool` dan `month` bukan fitur. Tiga konfigurasi dibandingkan; terpilih `sedang` (31 daun, learning rate 0,05, 215 iterasi, early stopping).

## Alasan memilih
Gradient boosting kuat untuk data tabular, tanpa scaling, mendukung kategori secara native, dan cepat untuk ratusan ribu baris. Penanda "hilang" dipertahankan karena data kosong bisa menjadi sinyal penipuan. Tanpa oversampling: threshold langsung dari FPR target.

## Cara membagi data
Berdasarkan **waktu**, bukan acak: **latih bulan 0-1** (260.060 baris), **validasi bulan 2** (136.979; 1.198 fraud), **uji bulan 3** (150.936). Di produksi model menilai pengajuan masa depan dan pola penipuan bergeser, jadi split acak membuat skor terlihat terlalu bagus. Konfigurasi dan threshold dipilih hanya di bulan 2; bulan 3 hanya mengecek threshold itu.

## Skor di data validasi (bulan 2)
**TPR pada FPR 5% = 53,0%** (FPR aktual 5,0%), ROC-AUC 0,882, PR-AUC 0,130, threshold 0,03008. Tiga konfigurasi memberi 52,6-53,0% (selisih di bawah kesalahan acak ±1,4 poin): setara.


<img width="600" height="480" alt="roc_validasi" src="https://github.com/user-attachments/assets/1b29e543-eb2e-460d-8691-b7d214a46175" />



Kurva ROC validasi; titik merah = TPR 0,53 pada FPR 5%.</em>

## Hasil uji (bulan 3) dan keterbatasan
Dengan threshold yang sama, bulan 3 memberi TPR 68,2% tetapi FPR **8,6%** (melewati 5%): pola data bergeser antarbulan, jadi threshold perlu dihitung ulang berkala. Angka resmi tetap skor validasi.

## Memuat model (scikit-learn harus versi yang sama dengan saat melatih)
```python
m = joblib.load("model/baf_model.joblib")   # pipeline, threshold, feature_cols
skor = m["pipeline"].predict_proba(df_baru[m["feature_cols"]])[:, 1]
tandai = skor >= m["threshold"]
```

## MLOps Minggu 3 — API publik Case A

`POST /predict` menerima satu pengajuan berupa JSON dengan **29 fitur wajib**. Daftar dan tipe fitur ada di Swagger. Kirim nilai mentah seperti di dataset BAF. Pipeline dalam `hasil_model.zip` menjalankan preprocessing dan inferensi. Kolom `fraud_bool`, `month`, dan `device_fraud_count` tidak dikirim.

Model dibaca sekali saat server dimulai. `model_version` adalah 12 karakter awal SHA-256 dari file model. `is_fraud` bernilai `true` saat `fraud_score >= threshold` yang tersimpan di file tersebut. `requirements-api.txt` memakai scikit-learn 1.6.1 sesuai versi model.

### Jalankan di komputer sendiri

Gunakan Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt
export BAF_API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python -m uvicorn app:app
```

Di Windows PowerShell, gunakan `.venv\Scripts\Activate.ps1` dan ganti baris `export` dengan `$env:BAF_API_KEY = python -c 'import secrets; print(secrets.token_hex(32))'`.

Buka `http://127.0.0.1:8000/docs`. Lihat key dari terminal lokal dengan `printenv BAF_API_KEY` atau `$env:BAF_API_KEY` di PowerShell, lalu masukkan melalui tombol **Authorize**.

### Deploy gratis ke Oracle Cloud sekali, lalu otomatis dari GitHub

1. Buat VM **Always Free Eligible**, shape **VM.Standard.A1.Flex**, **1 OCPU / 2 GB RAM**, Ubuntu ARM64, dan aktifkan public IPv4. Gunakan [Oracle Always Free](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm) sebagai acuan konfigurasi.
2. Siapkan hostname yang mengarah ke IPv4 VM. Gunakan domain yang kamu miliki, atau hostname gratis seperti `<IP-VM>.sslip.io`. Izinkan TCP 80 dan 443 di aturan jaringan Oracle dan firewall VM. Aktifkan SSH TCP 22 untuk koneksi dari GitHub-hosted runner dengan autentikasi kunci. Port internal 8000 hanya dipakai antar-container.
3. Di VM, pasang Git dan [Docker Engine dengan Compose plugin](https://docs.docker.com/engine/install/ubuntu/). Pastikan pengguna `ubuntu` bisa menjalankan `docker compose version`. Clone repo dan buat file konfigurasi privat. Ganti `<hostname-kamu>` dengan hostname tanpa `https://`.

   ```bash
   cd ~
   git clone https://github.com/IlhamNotohusodo/bank-account-fraud-detection.git
   umask 077
   mkdir -p ~/.config/baf
   # Buat file sekali. Pertahankan key ini saat melakukan deploy berikutnya.
   if [ ! -e ~/.config/baf/api.env ]; then
     printf 'BAF_DOMAIN=%s\nBAF_API_KEY=%s\n' \
       '<hostname-kamu>' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')" \
       > ~/.config/baf/api.env
   fi
   ```

4. Di repo GitHub, buka **Settings → Secrets and variables → Actions** dan isi konfigurasi berikut.

   | Jenis | Nama | Nilai |
   |---|---|---|
   | Variable | `OCI_HOST` | IPv4 publik VM. |
   | Variable | `BAF_DOMAIN` | Hostname publik, sama dengan file `api.env`. |
   | Secret | `OCI_SSH_KEY` | Private key khusus deploy. Pasang public key pasangannya di `~ubuntu/.ssh/authorized_keys`. |
   | Secret | `OCI_KNOWN_HOSTS` | Baris known_hosts untuk IP VM dengan public host key yang diverifikasi, misalnya `<IPv4> ssh-ed25519 <public-host-key>`. Ambil key host dari `/etc/ssh/ssh_host_ed25519_key.pub` melalui sesi VM yang sudah kamu percayai. |

5. Setelah commit API masuk ke `main`, jalankan **Actions → Fraud API CI and deploy → Run workflow**. Push berikutnya ke `main` otomatis menguji dan men-deploy. Jika workflow berhasil, URL Swagger muncul di ringkasan workflow. Caddy menyediakan HTTPS memakai hostname publik tersebut.

### Cara dosen menguji

- **Swagger.** Buka `https://<hostname>/docs`, klik **Authorize**, masukkan key yang diberikan terpisah, lalu buka **POST /predict → Try it out → Execute**. Contoh 29 fitur sudah ada di formulir.
- **Postman.** Impor [Bank_Account_Fraud.postman_collection.json](postman/Bank_Account_Fraud.postman_collection.json). Isi variabel koleksi `base_url` dengan `https://<hostname>` tanpa garis miring terakhir dan `api_key` dengan key yang diberikan. Jalankan tiga request dalam koleksi untuk mengecek respons `200`, `401`, dan `422`.
- **Hasil contoh.** Payload di [predict-request.json](examples/predict-request.json) diambil dari baris contoh dataset yang ditampilkan notebook, dengan presisi angka sebagaimana ditampilkan. Model menghasilkan `fraud_score` sekitar `0.0013332` dan `is_fraud: false` pada threshold `0.03007527707298322`.

Untuk menjalankan pengujian otomatis secara lokal:

```bash
python -m pip install httpx==0.28.1
python -m unittest discover -s tests -v
```
