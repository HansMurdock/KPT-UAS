# Panduan Skrip Presentasi & Video Demo (Maksimum 10 Menit)

**Judul Proyek:** Distributed 3D Ray Tracing & Fractal Render Farm  
**Mata Kuliah:** Komputasi Paralel dan Terdistribusi (3 SKS) — Universitas Siliwangi  
**Basis Tema:** Tema 3 — High-Performance Computing (HPC) for Matrix Computation (Matriks `4096 × 4096`)

---

## Persiapan Sebelum Merekam / Presentasi

1. **Siapkan 2 jendela yang rapi di layar:**
   - **Browser** (Chrome/Edge, zoom 90–100%) membuka `http://127.0.0.1:8000`
   - **Terminal PowerShell** di folder proyek `d:\Kuliah\KPT\Tugas Akhir KPT`
2. **Jalankan klaster lokal sebelum mulai merekam:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.cluster.local_launcher --workers 6 --threads 2 --port 8000
   ```
   *(Atau jika menggunakan Docker Desktop untuk demo Bonus +5%:)*
   ```powershell
   docker compose -f docker/docker-compose.yml up --build --scale worker=6
   ```
   Pastikan seluruh 6 worker berstatus **`ALIVE`** pada panel kiri Dashboard Web.
3. **Siapkan file gambar & grafik hasil eksperimen** di folder `results/charts/` dan `storage/outputs/` agar siap ditunjukkan di segmen 4.

---

## Alur Presentasi & Skenario Demo (Total 10 Menit)

### Segmen 1 — Pembukaan & Arsitektur Sistem (`00:00 – 01:30` | 90 detik)
- **Visual di layar:** Slide Judul + Diagram Arsitektur 5 Komponen Wajib (dari `README.md` atau `docs/LAPORAN_UAS_IEEE.md`).
- **Poin narasi kunci:**
  - Perkenalkan anggota kelompok dan judul proyek: **Distributed 3D Ray Tracing & Fractal Render Farm**.
  - Jelaskan transformasi **Tema 3 (matriks `4096 × 4096`)**: setiap elemen matriks merepresentasikan 1 piksel (total **16.777.216 piksel**). Di balik setiap piksel, pekerja mengeksekusi operasi **matriks transformasi kamera `4 × 4`**, proyeksi perspektif, `dot`/`cross` product vektor, pantulan/refraksi Fresnel (Opsi A: 3D Ray Tracing), maupun iterasi bilangan kompleks 3D Mandelbulb/Mandelbrot + konvolusi matriks `3×3 Sharpen` & `5×5 Bloom` (Opsi B).
  - Tunjukkan **5 komponen wajib arsitektur**:
    1. **Master / Coordinator Node** (FastAPI + Dynamic Tile Queue + Heartbeat Monitor)
    2. **Worker Node** (Numba `@njit(parallel=True)` + multi-process / Docker container)
    3. **Dual Communication Layer**: Mode 1 **MPI (`mpi4py`)** untuk benchmark HPC murni & Mode 2 **REST + WebSocket** untuk live visualization & fault tolerance
    4. **Shared Storage** (Scene JSON, atomic `.npy` tile checkpoint, output 4K PNG)
    5. **Monitoring Module** (Prometheus `/metrics`, Live Chart.js, Grafana + cAdvisor)
  - Jelaskan alasan memilih **Dynamic Master-Worker Scheduling** (1.024 tile ukuran `128 × 128`) alih-alih pembagian statis: beban rendering **non-seragam** (langit ringan, kaca refraktif & fraktal padat sangat berat).

---

### Segmen 2 — Demo Live Bucket Rendering & Komparasi 1 vs N Node (`01:30 – 04:00` | 150 detik)
- **Visual di layar:** Dashboard Web (`http://127.0.0.1:8000`).
- **Langkah demo langsung:**
  1. Di tab **Live Bucket Canvas**, pilih scene **`3D Ray Tracing — Crystal & Chrome Studio`**, resolusi **`4096 × 4096`**, tile **`128 × 128`**, quality **`2 SPP`**, penjadwalan **`Dynamic Queue`**.
  2. Klik **`▶ Mulai Render 4K`**.
  3. Sorot visualisasi langsung di layar:
     - Kotak warna-warni (`worker-1` biru, `worker-2` hijau, `worker-3` kuning, dst.) bergerak simultan dari tengah keluar (pola *spiral LPT*) menyapu kanvas 4K.
     - KPI di atas layar bergerak live: **Throughput (tiles/s & Mpx/s)**, **Avg Comm Latency (ms)**, dan **Progress %**.
     - Setelah 100%, tunjukkan status **`Integrity: 100%`** dan hash **SHA-256** serta hasil citra 4K (refraksi bola kaca, cermin krom, bayangan lantai checkerboard).
  4. *(Opsional cepat 20 detik)*: Pilih scene **`3D Mandelbulb Fractal + Matrix Convolution`** (resolusi `2048 × 2048` agar cepat) dan tunjukkan mesin fraktal + konvolusi tanpa sambungan (*zero-seam halo convolution*).
  5. Pindah ke tab **`Komparasi 1 vs N Node`**:
     - Pilih resolusi **`2048 × 2048`**, klik **`⚡ Jalankan Komparasi`**.
     - Tunjukkan panel kiri (**1 Node Sekuensial**) berjalan lambat sementara panel kanan (**N Node Paralel**) selesai jauh lebih cepat, lengkap dengan skor **`Live Speedup Ratio (S = T₁ / Tₙ)`**!

---

### Segmen 3 — Simulasi Fault Tolerance / Live Chaos Kill (`04:00 – 06:00` | 120 detik)
- **Visual di layar:** Tab **Live Bucket Canvas** + Panel kiri **Worker Nodes & Chaos Kill** + **Event & Fault Recovery Log**.
- **Langkah demo langsung:**
  1. Pilih scene `3D Ray Tracing — Crystal & Chrome Studio`, resolusi **`4096 × 4096`**, quality **`4 SPP`** (agar durasi render cukup nyaman ~10–15 detik untuk demonstrasi kill).
  2. Klik **`▶ Mulai Render 4K`**.
  3. Saat progress bar menyentuh **~40%**, klik tombol merah **`☠ Kill Node`** pada **`worker-2`** (atau jalankan `docker kill <container>` di terminal bila menggunakan Docker!).
  4. Arahkan perhatian penguji ke **4 kejadian beruntun secara real-time**:
     - Proses `worker-2` langsung mati total (`os._exit(137)` / SIGKILL) tanpa sinyal penutupan.
     - Dalam **~3 detik** (ambang *heartbeat timeout*), Master mendeteksi `worker-2` berstatus **`DEAD`**.
     - Kotak tile yang sedang dikerjakan `worker-2` langsung **berkedip MERAH (`RE-QUEUE!`)** di atas kanvas 4K dan masuk ke **Event Log**.
     - Dalam sepersekian detik, worker lain yang masih hidup otomatis mengambil alih tile tersebut (terlihat ikon `↻` pada kotak worker baru), dan render selesai hingga **100% utuh (0 piksel rusak, SHA-256 identik 100%)**!
  5. *(Opsional)* Klik tombol **`+ Worker`** untuk menunjukkan kemampuan klaster menambah node baru secara dinamis.

---

### Segmen 4 — Monitoring Stack & Analisis Ilmiah Data Eksperimen (`06:00 – 08:30` | 150 detik)
- **Visual di layar:** Tab **Telemetri & Monitoring** + Endpoint `/metrics` (atau Grafana `:3000`) + Grafik `results/charts/01..07`.
- **Langkah demo & penjelasan ilmiah:**
  1. Buka tab **`Telemetri & Monitoring`** untuk menunjukkan grafik **Live Throughput vs Latency**, **Distribusi Beban Tile per Worker** (merata berkat dynamic scheduling), dan **Beban CPU**. Klik **`Prometheus /metrics ↗`** untuk menunjukkan eksposur metrik OpenMetrics asli (`renderfarm_throughput_tiles_per_sec`, `renderfarm_fault_recovery_seconds`, dll.).
  2. Tampilkan 4 grafik utama dari `results/charts/`:
     - **Grafik 01 & 02 (Execution Time & Speedup vs Hukum Amdahl):** Tunjukkan penurunan waktu dari `P=1` ke `P=2, 4, 8, 16` serta kecocokan kurva empiris terhadap Hukum Amdahl.
     - **Grafik 03 (Efisiensi Paralel):** Jelaskan secara ilmiah mengapa efisiensi tinggi hingga `P=8` lalu menurun pada `P=16`: **saturasi 10 inti fisik CPU** (hyperthreading pada 16 thread logis + overhead koordinasi Master).
     - **Grafik 04 (Strong vs Weak Scaling):** Tunjukkan bahwa pada *weak scaling* (`1024 × 1024` px/node), waktu eksekusi relatif terjaga stabil sesuai **Hukum Gustafson**.
     - **Grafik 05 & 06 (Bottleneck Ukuran Tile & MPI vs REST):** Jelaskan mengapa **`128 × 128` adalah *sweet spot*** (`32 × 32` memicu *communication overhead* 16.384 pesan; `512 × 512` memicu *load imbalance*), mengapa **Dynamic Scheduling unggul atas Static**, serta selisih latensi **MPI biner vs HTTP REST+PNG**.

---

### Segmen 5 — Kesimpulan & Penutup (`08:30 – 10:00` | 90 detik)
- **Poin penutup:**
  - Ringkas pencapaian seluruh 6 parameter uji UAS (Speedup, Efficiency, Throughput, Latency, Fault Tolerance 100% integrity, Scalability 2–16 node) serta integrasi arsitektur Hybrid (Mode MPI HPC + Mode Live Fault-Tolerant + Docker/Prometheus/Grafana).
  - Sampaikan analisis jujur mengenai keterbatasan pengujian single-host multi-core (10 core fisik / 16 logical thread) dibandingkan klaster fisik multi-mesin serta saran pengembangan masa depan (akselerasi CUDA/GPU heterogen, protokol gRPC streaming biner, dan deployment Kubernetes autoscaling).
  - Tutup presentasi dengan salam dan ucapan terima kasih.

---

## Checklist Pertanyaan Q&A Dosen Penguji (Antisipasi)

1. **Kenapa memisahkan Mode 1 (MPI) dan Mode 2 (REST/FastAPI)?**
   > Karena standar MPI (`mpi4py` / OpenMPI) secara default bersifat *fail-stop* (jika 1 rank mati, seluruh `MPI_COMM_WORLD` ikut berhenti). Dengan memisahkan Mode 1 (HPC murni berlatensi rendah untuk *strong/weak scaling*) dan Mode 2 (REST + Heartbeat + Task Leasing untuk *fault tolerance* dan visualisasi live), kami memenuhi spesifikasi Tema 3 sekaligus lolos uji *Fault Tolerance* dan memperoleh data komparasi protokol komunikasi yang kuat secara ilmiah.
2. **Bagaimana membuktikan hasil render saat 1 node dimatikan benar-benar 100% utuh tanpa piksel rusak?**
   > Kami membandingkan nilai hash kriptografi **SHA-256** dari seluruh array piksel RGB (`4096 × 4096 × 3` byte) antara eksekusi normal dan eksekusi dengan *fault injection* (`kill` di 40%). Hasilnya 100% **bit-for-bit identik**.
3. **Kenapa pada konvolusi matriks fraktal (`3×3 Sharpen` & `5×5 Bloom`) tidak muncul garis sambungan (*seam*) antar tile?**
   > Karena setiap worker menghitung **2-pixel halo padding** di sekeliling batas tile sebelum menjalankan konvolusi `5×5` dan `3×3`, lalu memotong kembali ke ukuran tile interior. Hal ini juga telah dibuktikan lulus pada unit test otomatis (`test_fractal_halo_convolution_is_seamless`).
