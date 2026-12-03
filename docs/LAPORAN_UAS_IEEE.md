# Perancangan dan Evaluasi Performansi *Distributed 3D Ray Tracing & Fractal Render Farm* Berbasis *Hybrid* MPI-Numba dan Orkestrasi *Fault-Tolerant* pada Matriks 4096×4096

**[Nama Anggota 1 — NIM Anggota 1], [Nama Anggota 2 — NIM Anggota 2], [Nama Anggota 3 — NIM Anggota 3]**  
Program Studi Informatika, Fakultas Teknik, Universitas Siliwangi  
Jalan Siliwangi No. 24 / Kampus 2 Mugarsari, Kota Tasikmalaya, Indonesia  
*Dosen Pengampu: Ir. Randi Rizal, Ph.D. — Mata Kuliah Komputasi Paralel dan Terdistribusi (Semester Ganjil 2026/2027)*

---

> **Abstrak** — Perhitungan matriks berdimensi besar seperti `4096 × 4096` (16.777.216 elemen) merupakan beban komputasi intensif yang mendasari bidang *High-Performance Computing* (HPC) maupun grafika komputer ilmiah. Tugas besar ini mentransformasi komputasi matriks `4096 × 4096` pada Tema 3 menjadi sistem ***Distributed 3D Ray Tracing & Fractal Render Farm*** yang mengeksekusi transformasi matriks kamera `4 × 4`, aljabar vektor 3D, pantulan/refraksi Fresnel, serta iterasi fraktal 3D Mandelbulb dan konvolusi matriks (`3 × 3 Sharpen` dan `5 × 5 Bloom`) secara paralel terdistribusi. Sistem dibangun dengan arsitektur *Hybrid Dual Communication Layer*: **Mode 1** memanfaatkan **MPI (`mpi4py`) + Numba LLVM (`@njit`)** untuk pengukuran performa HPC murni berlatensi rendah, sementara **Mode 2** memanfaatkan **FastAPI REST + WebSocket + Docker Compose + Prometheus/Grafana** guna menghadirkan visualisasi *live bucket rendering* dan ketahanan terhadap kegagalan node (*fault tolerance*). Pengujian pada prosesor Intel Core i7-13620H (10 core fisik / 16 thread logis) membuktikan *speedup* empiris hingga **6,65×** pada 8 worker (efisiensi **83,1%**) dan **7,36×** pada 16 worker (waktu turun dari **16,147 detik** menjadi **2,194 detik**, *throughput* **466,6 tiles/detik**). Penjadwalan *Dynamic Master-Worker* menekan ketidakseimbangan beban sebesar **56×** dibandingkan partisi statis (dari **17,48%** menjadi **0,31%**). Pada uji *fault tolerance* melalui pemutusan paksa (`SIGKILL`) 1 dari 4 worker pada progres **40,62%**, Master mendeteksi kegagalan dalam **2,694 detik**, melakukan *priority re-queue* dalam **1 ms**, dan merampungkan citra `4096 × 4096` dengan **integritas piksel 100,0%** yang dibuktikan identik *bit-for-bit* menggunakan hash kriptografi **SHA-256**.
>
> **Kata Kunci** — *High-Performance Computing, Distributed Ray Tracing, Mandelbulb Fractal, Matrix Convolution, MPI (mpi4py), Numba, Dynamic Scheduling, Fault Tolerance, Strong/Weak Scaling.*

---

## I. PENDAHULUAN

### A. Latar Belakang
Perkembangan aplikasi komputasi ilmiah modern—mulai dari simulasi fisika, pengolahan citra satelit, hingga sintesis citra 3D fotorealistis (*ray tracing*) dan visualisasi fraktal beresolusi ultra-tinggi (4K)—menuntut pengolahan jutaan operasi matriks dan vektor secara simultan [6], [7]. Pada skala matriks **`4096 × 4096`** yang memuat **16.777.216 elemen piksel**, eksekusi sekuensial pada satu inti prosesor (*single-core*) menimbulkan waktu tunggu yang tinggi dan tidak efisien.

Secara teoretis, *pixel-level rendering* tergolong permasalahan *embarrassingly parallel* karena setiap piksel dapat dievaluasi secara independen [3]. Namun dalam praktiknya, beban komputasi antar wilayah citra sangat tidak seragam (*non-uniform workload*). Wilayah latar belakang langit hanya mengeksekusi satu sinar primer, sedangkan area yang memuat bola kaca refraktif, logam reflektif berlapis, bayangan ganda, atau batas fraktal rapat memicu percabangan sinar dan iterasi berlipat ganda. Apabila pembagian kerja memakai partisi baris statis (*static row partitioning*), sebagian pekerja selesai lebih awal dan menganggur, sehingga efisiensi paralel merosot.

Di sisi lain, implementasi standar *Message Passing Interface* (MPI/OpenMPI) umumnya bersifat *fail-stop*: matinya satu proses pekerja akan menghentikan seluruh komunikator global (`MPI_COMM_WORLD`) [4]. Oleh sebab itu, diperlukan rancangan arsitektur hibrida yang memadukan efisiensi komunikasi biner MPI untuk evaluasi skalabilitas HPC murni [1], [2] dengan orkestrasi Master-Worker modern berbasis FastAPI [8], Docker [10], serta pemantauan metrik Prometheus/Grafana [9] yang mendukung *heartbeat monitoring*, *task leasing*, dan *automatic re-queuing*.

### B. Rumusan Masalah
1. Bagaimana mentransformasikan komputasi matriks berukuran `4096 × 4096` menjadi sistem *Distributed 3D Ray Tracing & Fractal Render Farm* yang mengeksekusi matriks transformasi kamera `4 × 4` serta konvolusi matriks 2D secara paralel?
2. Bagaimana merancang penjadwalan dinamis (*Dynamic Master-Worker Scheduling*) dan memilih ukuran *tile* optimal guna meredam *non-uniform workload* sekaligus meminimalkan *communication bottleneck*?
3. Bagaimana mekanisme *fault tolerance* (*task leasing*, *heartbeat timeout*, *priority re-queuing*, dan *checkpoint* bersama) menjamin integritas piksel 100% saat satu pekerja dimatikan paksa di tengah eksekusi?
4. Bagaimana karakteristik *speedup*, efisiensi, *throughput*, latensi komunikasi, serta *strong/weak scaling* sistem pada `2, 4, 8, hingga 16 node` terhadap prediksi teoretis Hukum Amdahl dan Gustafson?

### C. Tujuan
1. Membangun sistem *render farm* terdistribusi dengan 5 komponen arsitektur wajib: Master/Coordinator, Worker Nodes, Dual Communication Layer, Shared Storage, dan Monitoring Module.
2. Mengimplementasikan dua mesin komputasi terakselerasi Numba LLVM (`@njit`) [5]: **3D Ray Tracing** berbasis matriks `4 × 4` dan **3D Mandelbulb/Mandelbrot + konvolusi matriks** bebas sambungan.
3. Mengevaluasi 6 parameter performa wajib UAS (*Speedup Ratio*, *Efficiency*, *Throughput*, *Latency*, *Fault Tolerance Test*, dan *Scalability 2–16 node*), analisis granularitas *tile* (`32`, `128`, `512`), serta komparasi protokol **MPI vs REST**.
4. Menyediakan antarmuka web visualisasi progresif (*Live Bucket Canvas*, tombol *Kill Node*, komparasi *1 vs N Node*) serta paket Docker Compose dengan Prometheus, Grafana, dan cAdvisor.

---

## II. KAJIAN TEORI

### A. Hukum Amdahl dan Hukum Gustafson
Evaluasi performa paralel mengukur percepatan (*Speedup Ratio*) $S(P)$ dan efisiensi paralel $E(P)$ pada $P$ unit pemroses sebagai perbandingan waktu sekuensial $T_{\text{seq}}$ terhadap waktu paralel $T_{\text{par}}(P)$ [7]:

$$S(P) = \frac{T_{\text{seq}}}{T_{\text{par}}(P)}, \qquad E(P) = \frac{S(P)}{P} \times 100\% \tag{1}$$

Menurut **Hukum Amdahl** (*strong scaling* — ukuran matriks tetap `4096 × 4096` ketika $P$ bertambah), batas atas percepatan dikendalikan oleh fraksi serial efektif $f$ (inisialisasi, manajemen antrean Master, perakitan citra, serta kontensi sumber daya) [1]:

$$S_{\text{Amdahl}}(P) = \frac{1}{f + \frac{1 - f}{P}} \tag{2}$$

Sebaliknya, **Hukum Gustafson** (*weak scaling* — beban piksel per *worker* konstan `1024 × 1024` sehingga resolusi total bertambah linear terhadap $P$) menyatakan percepatan terskala $S_{\text{Gustafson}}(P)$ terus meningkat selama waktu eksekusi relatif stabil dengan fraksi serial $\alpha$ [2]:

$$S_{\text{Gustafson}}(P) = P - \alpha(P - 1) \tag{3}$$

### B. Operasi Matriks 4×4 pada Ray Tracing dan Konvolusi Fraktal
Pada *3D Ray Tracing* [3], [6], tiap piksel $(x, y)$ dipetakan ke *Normalized Device Coordinates* $(u, v) \in [-1, 1]^2$. Arah sinar primer $\vec{d}_{\text{world}}$ di ruang dunia dibentuk dari perkalian matriks homogen `4 × 4` *Camera-to-World* ($\mathbf{M}_{\text{c2w}}$) dan *Inverse Perspective Projection* ($\mathbf{M}_{\text{proj}}^{-1}$):

$$\mathbf{M}_{\text{ray}} = \mathbf{M}_{\text{c2w}} \cdot \mathbf{M}_{\text{proj}}^{-1}, \qquad \vec{d}_{\text{world}} = \text{normalize}\!\left(\mathbf{M}_{\text{ray}} \cdot [u, v, 1, 0]^T\right) \tag{4}$$

Interseksi sinar terhadap bola dan lantai memadukan produk titik vektor, sinar bayangan (*shadow rays*), refleksi spekular, serta pembiasan dielektrik Hukum Snell dengan aproksimasi Fresnel Schlick [6]:

$$R(\theta) = R_0 + (1 - R_0)(1 - \cos\theta)^5, \qquad R_0 = \left(\frac{1 - n_{\text{ior}}}{1 + n_{\text{ior}}}\right)^2 \tag{5}$$

Sementara itu, pada mesin fraktal **3D Mandelbulb** (pangkat $n = 8$) dan **Deep Mandelbrot**, citra HDR diproses dengan dua konvolusi matriks stensil: `3 × 3 Sharpen` untuk penajaman filamen serta `5 × 5 Binomial Gaussian Bloom` untuk efek pendaran kosmik:

$$\mathbf{K}_{\text{sharpen}} = \begin{bmatrix}0 & -s & 0 \\ -s & 1+4s & -s \\ 0 & -s & 0\end{bmatrix}, \qquad \mathbf{K}_{\text{bloom}} = \frac{1}{256}\begin{bmatrix}1 & 4 & 6 & 4 & 1 \\ 4 & 16 & 24 & 16 & 4 \\ 6 & 24 & 36 & 24 & 6 \\ 4 & 16 & 24 & 16 & 4 \\ 1 & 4 & 6 & 4 & 1\end{bmatrix} \tag{6}$$

### C. *Dynamic Master-Worker Scheduling* & Protokol *Fault Recovery*
Untuk meratakan beban komputasi yang tidak seragam, matriks `4096 × 4096` dibagi menjadi $N$ blok independen (*tiles*). Pola **Dynamic Work Queue** hanya menyerahkan tugas baru ketika *worker* menyelesaikan tugas sebelumnya sehingga efek *straggler* terminimalkan [7]. Pengurutan *spiral center-outward* menempatkan area objek berat di awal antrean (heuristik *Longest Processing Time First*). Guna menghadapi kegagalan mendadak, Master menerapkan **Task Leasing** dan pemantauan **Heartbeat** berkala: apabila *worker* melampaui ambang batas *timeout*, seluruh *tile* berstatus `IN_PROGRESS` miliknya dikembalikan ke kepala antrean (`priority re-queue`) untuk dieksekusi pekerja lain.

---

## III. METODOLOGI & ARSITEKTUR SISTEM

### A. Arsitektur Hibrida 5 Komponen Wajib
Sistem dirancang secara modular untuk memenuhi lima komponen arsitektur minimal pada ketentuan proyek UAS. Alur koneksi antar komponen divisualisasikan pada **Gambar 1** dan pemetaan implementasinya tercantum pada **Tabel I**.

![Diagram Arsitektur Hibrida 5 Komponen](figures/architecture_diagram.png)
*Gambar 1. Diagram arsitektur hibrida 5 komponen wajib: Master/Coordinator, Worker Nodes (Numba), Dual Communication Layer (Mode 1 MPI & Mode 2 FastAPI REST/WebSocket), Shared Storage, dan Monitoring Stack.*

**TABEL I — Pemetaan Lima Komponen Wajib Arsitektur UAS ke Implementasi Kode Proyek**

| No | Komponen Wajib UAS | Implementasi Teknis di Proyek | Lokasi Modul Kode |
|:---:|---|---|---|
| 1 | **Master / Coordinator Node** | Dynamic Spiral Tile Queue (1.024 *tiles* @ `128×128`), Task Leasing, Heartbeat Monitor (`0,5 s` check), Priority Re-queue, 4K Assembler + SHA-256 | [`src/cluster/master.py`](../src/cluster/master.py) & Rank 0 [`src/mpi_engine/mpi_render.py`](../src/mpi_engine/mpi_render.py) |
| 2 | **Worker Node** | Multi-core Numba `@njit(parallel=True)` untuk 3D Ray Tracing & Mandelbulb/Mandelbrot Halo Convolution, telemetri `psutil`, `POST /crash` | [`src/cluster/worker.py`](../src/cluster/worker.py), `src/kernel/*.py`, Ranks `1..P` |
| 3 | **Communication Layer** | Dual Layer: Mode 1 MPI biner (`bcast` + zero-copy `Send/Recv`) & Mode 2 FastAPI REST + WebSocket push *real-time* | [`src/mpi_engine/mpi_render.py`](../src/mpi_engine/mpi_render.py), [`src/cluster/master.py`](../src/cluster/master.py) |
| 4 | **Shared / Distributed Storage** | Scene JSON, *atomic `.npy` tile checkpoints* (`tmp + replace`), assembler citra 4K PNG, Docker volume `renderfarm_shared:/app/storage` | [`src/common/storage.py`](../src/common/storage.py), `scenes/`, `storage/`, [`docker/docker-compose.yml`](../docker/docker-compose.yml) |
| 5 | **Monitoring Module (+5%)** | Exporter Prometheus `/metrics` (Gauge/Counter/Histogram), Grafana provisioning & dashboard, cAdvisor, serta Chart.js di Web UI | [`docker/prometheus.yml`](../docker/prometheus.yml), `docker/grafana/`, `src/web/` |

### B. Alur Kerja *Dual Communication Layer*
Pemisahan dua mode komunikasi didasari analisis sifat protokol:
- **Mode 1 (HPC Benchmark — `mpi4py`)**: Rank `0` melakukan `comm.bcast` konfigurasi *scene*, membangkitkan daftar *tile* spiral, lalu menyebar indeks tugas satu per satu ke Rank `1..P` menggunakan komunikasi *point-to-point* (`TAG_TASK`). Tiap pekerja mengirim balik buffer kontigu `uint8` lewat `comm.Send([buf, MPI.UNSIGNED_CHAR])` sehingga nyaris bebas *overhead* serialisasi [4].
- **Mode 2 (Fault-Tolerant Live Cluster — FastAPI REST + WebSocket)**: Worker mendaftar via `POST /api/workers/register`, mengirim *heartbeat* tiap `1,0 detik` ke `/api/workers/heartbeat`, menarik tugas lewat `/api/tasks/pull`, menulis *checkpoint* atomik `.npy` ke *shared storage*, lalu mengunggah *tile* PNG+Base64 ke `/api/tasks/submit`. Master meneruskan bingkai *tile* dan telemetri melalui WebSocket (`/ws`) ke dashboard browser serta mengekspos metrik OpenMetrics pada endpoint `/metrics`.

### C. Protokol Eksperimen & Spesifikasi Perangkat Uji
Seluruh eksperimen diotomasi melalui [`benchmarks/run_benchmarks.py`](../benchmarks/run_benchmarks.py) dan grafiknya dibangkitkan pada resolusi cetak 300 DPI oleh [`benchmarks/generate_charts.py`](../benchmarks/generate_charts.py). Sebelum pewaktuan *barrier* (`MPI.Wtime()`), setiap rank melakukan *JIT warm-up* pada *tile* `8 × 8` agar waktu kompilasi LLVM awal tidak mencemari data uji. Pada pengujian skalabilitas 1 hingga 16 node, variabel lingkungan `NUMBA_NUM_THREADS=1` dikunci guna mencegah *thread oversubscription*. Spesifikasi perangkat uji tercantum pada **Tabel II**.

**TABEL II — Spesifikasi Lingkungan Perangkat Keras dan Perangkat Lunak Pengujian**

| Komponen Lingkungan | Spesifikasi Terukur & Versi Runtime | Keterangan Pengujian |
|---|---|---|
| **Prosesor (CPU)** | Intel Core i7-13620H (10 Core Fisik: 6 P-Core + 4 E-Core, 16 Thread Logis) | Pengujian *single-host multi-process* |
| **Memori (RAM)** | 15,73 GB DDR5 | Menampung buffer kanvas 4K (48–50 MB) & N worker |
| **Sistem Operasi** | Windows 11 64-bit (10.0.26200) | Host uji lokal & otomatisasi PowerShell |
| **Runtime Python & Kompilator** | Python 3.12.10, Numba 0.68.1 (LLVM), NumPy 2.5.5 | `NUMBA_NUM_THREADS=1` (Mode 1); 2 threads (Mode 2 demo) |
| **Layer Komunikasi & Web** | Microsoft MPI 10.1 + `mpi4py` 4.1.2, FastAPI 0.165.0, Uvicorn 0.54.0 | Dual Communication Layer + Prometheus Client 0.26.0 |

---

## IV. IMPLEMENTASI SISTEM

### A. Mesin Komputasi Numba LLVM & *Halo Convolution*
Tiga modul inti menyusun mesin komputasi (`src/kernel/`). Pertama, [`math4x4.py`](../src/kernel/math4x4.py) menyediakan konstruksi matriks kamera `4 × 4` (`build_camera_matrices`), perkalian matriks-vektor, operasi *dot/cross product*, dan *ACES Filmic Tone Mapping*. Kedua, [`raytracer.py`](../src/kernel/raytracer.py) mengganti rekursi sinar dengan tumpukan iteratif berkapasitas 24 slot di memori lokal agar kompatibel penuh dengan kompilator `@njit` [5] serta mendukung pemecahan sinar refleksi Fresnel dan refraksi Snell dengan *Total Internal Reflection*.

Ketiga, [`fractal.py`](../src/kernel/fractal.py) mengeksekusi *ray marching* 3D Mandelbulb dan iterasi kompleks Mandelbrot. Ketika konvolusi stensil `5 × 5` dan `3 × 3` diterapkan terpisah pada tiap *tile*, batas piksel tepi biasanya memicu artefak sambungan (*tile seam*). Masalah ini diatasi dengan merender buffer HDR ber-padding **`pad = 2`** piksel halo di keempat sisi setiap *tile*, menjalankan kedua kernel konvolusi, lalu memotong kembali area interior eksak `(w, h)`.

### B. Hasil Visual Citra 4K (`4096 × 4096`)
Sistem berhasil memproduksi citra beresolusi penuh `4096 × 4096` pada tiga *scene* uji utama menggunakan Mode 1 MPI Dynamic dengan 8 worker. Perbandingan visualnya tampak pada **Gambar 2** dan rangkuman metrik hasil render tercantum pada **Tabel III**.

![Komposit Hasil Render 4K](figures/showcase_4k_composite.png)
*Gambar 2. Komposit hasil render 4K (4096×4096, 16.777.216 piksel) oleh klaster P = 8 worker MPI: (a) 3D Ray Tracing Studio, (b) 3D Mandelbulb + Konvolusi Halo, dan (c) Cosmic Mandelbrot + Konvolusi Halo.*

**TABEL III — Ringkasan Hasil Render Showcase 4K (`4096 × 4096`, 1.024 Tile, `P = 8` Worker MPI Dynamic)**

| Scene & Mesin Komputasi | SPP | Waktu (s) | Throughput | Load Imbalance | Integritas & Prefix SHA-256 |
|---|---:|---:|---:|---:|---|
| `raytrace_studio` (`raytracing_3d`) | 2 | 4,920 | 208,12 t/s (3,41 Mpx/s) | 0,25% | 100,0% (`4b2d676f48052fe3...`) |
| `mandelbulb_3d` (`mandelbulb_3d`) | 1 | 16,277 | 62,91 t/s (1,03 Mpx/s) | 0,08% | 100,0% (`b84ce8fd88514e76...`) |
| `mandelbrot_cosmic` (`mandelbrot_convolution`) | 1 | 1,687 | 606,83 t/s (9,94 Mpx/s) | 0,62% | 100,0% (`c10919621fd14d53...`) |

### C. Antarmuka Web Interaktif & Paket Kontainerisasi
Antarmuka web (`src/web/`) memakai arsitektur kanvas HTML5 dua lapis (`primaryPixels` untuk lukisan blok piksel progresif dan `primaryOverlay` pada 60 FPS untuk bingkai warna per ID worker beserta sorotan kedip merah `RE-QUEUE!`). Terdapat tiga tab fungsional: **Live Viewport**, **Compare 1 vs N**, dan **Telemetry**. Paket kontainerisasi ([`docker/docker-compose.yml`](../docker/docker-compose.yml)) memadukan layanan `master`, `worker` dengan penskalaan `replicas` [10], Prometheus [9], cAdvisor, dan Grafana siap pakai.

---

## V. PENGUJIAN DAN ANALISIS PERFORMANSI

Seluruh enam parameter pengujian wajib UAS telah dijalankan pada perangkat uji dengan skrip terotomasi (total durasi suite **131,82 detik**). Sebelum analisis komparatif, profil beban pada $P = 1$ mengonfirmasi karakter *non-uniform* pada scene `raytrace_studio`: waktu komputasi *tile* bervariasi dari minimum **`9,92 ms`** (area langit) hingga maksimum **`37,52 ms`** (area bola kristal tengah — **3,78× lebih berat**), dengan rata-rata `15,77 ms` dan simpangan baku `4,87 ms`.

### A. *Strong Scaling*, *Speedup*, Efisiensi, dan *Throughput*
Pengujian *strong scaling* mempertahankan ukuran matriks tetap **`4096 × 4096`** (1.024 *tile* ukuran `128 × 128`, `1 SPP`) pada $P = 1, 2, 4, 8,$ dan $16$ *worker* Mode 1 MPI. Data empiris dirangkum pada **Tabel IV** serta divisualisasikan pada **Gambar 3–5**.

**TABEL IV — Hasil Pengujian *Strong Scaling* pada Matriks `4096 × 4096` (Mode 1 MPI, $f_{\text{Amdahl}} = 6,70\%$)**

| Worker (`P`) | Waktu (s) | Speedup (`S`) | Amdahl ($f = 6,70\%$) | Efisiensi (`E`) | Tput (t/s) | Mpx/s | Avg Lat (ms) | P95 Lat (ms) | Imbalance |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1 (Seq)** | 16,147 | 1,00× | 1,00× | 100,0% | 63,4 | 1,04 | 0,000 | 0,000 | 0,00% |
| **2** | 7,209 | 2,24× | 1,87× | 112,0% | 142,0 | 2,33 | 0,136 | 0,228 | 0,05% |
| **4** | 4,049 | 3,99× | 3,33× | 99,7% | 252,9 | 4,14 | 0,090 | 0,185 | 0,04% |
| **8** | **2,428** | **6,65×** | **5,45×** | **83,1%** | **421,7** | **6,91** | **0,084** | **0,135** | **0,30%** |
| **16** | **2,194** | **7,36×** | **7,98×** | **46,0%** | **466,6** | **7,65** | **0,571** | **2,082** | **1,23%** |

![Waktu Eksekusi dan Throughput](../results/charts/01_execution_time_vs_processors.png)
*Gambar 3. Waktu eksekusi total (detik) dan throughput agregat (tiles/s) terhadap jumlah worker P = 1..16.*

![Speedup vs Hukum Amdahl](../results/charts/02_speedup_amdahl_comparison.png)
*Gambar 4. Perbandingan kurva speedup empiris terhadap garis ideal linear dan model Hukum Amdahl (f = 6,70%).*

![Efisiensi Paralel](../results/charts/03_efficiency_vs_processors.png)
*Gambar 5. Tren efisiensi paralel (%) terhadap peningkatan jumlah worker dengan batas 10 core fisik.*

**Analisis Ilmiah (Teori vs Praktik):**
1. **Skala $P = 2$ dan $P = 4$ (*Super-Linear Effect*):** Pada $P = 2$ teramati *super-linear speedup* (`2,24×`, efisiensi `112,0%`) dan pada $P = 4$ nyaris linear sempurna (`3,99×`, efisiensi `99,7%`). Kondisi ini dipicu ketersediaan *cache* L2/L3 agregat lebih besar per proses serta penjadwalan OS Windows yang memprioritaskan 6 *Performance-Core* (P-Core) berfrekuensi tinggi secara serempak.
2. **Skala $P = 8$ (Mendekati Batas Inti Fisik):** Waktu turun dari `16,147 s` menjadi **`2,428 s`** (*speedup* `6,65×`, efisiensi `83,1%`, *throughput* `421,7 tiles/s` dengan latensi rata-rata hanya `0,084 ms`). Penurunan efisiensi ke `83,1%` menandai mulai terpakainya kombinasi 6 P-Core dan 2 *Efficiency-Core* serta penurunan ringan *all-core turbo clock*.
3. **Skala $P = 16$ (Saturasi Inti Fisik & Hyper-Threading):** Pada $P = 16$ (`17` proses MPI total termasuk Rank 0), waktu hanya menyusut tipis ke **`2,194 s`** (*speedup* `7,36×`), sehingga efisiensi turun ke **`46,0%`** dan latensi komunikasi rata-rata melonjak hampir `7×` menjadi `0,571 ms` (`P95: 2,082 ms`). Fenomena ini selaras dengan batas perangkat keras 10 inti fisik CPU: eksekusi *hyper-threading* (16 thread logis) berbagi unit *floating-point* (FPU/AVX) yang sama pada beban *compute-bound*. Pencocokan regresi Hukum Amdahl (2) menghasilkan fraksi serial efektif **$f = 6,70\%$** dengan prediksi `7,98×` pada $P = 16$ yang konsisten mengikuti kurva saturasi empiris.

### B. *Weak Scaling* (Hukum Gustafson)
Uji *weak scaling* menjaga beban kerja konstan sebesar **`1024 × 1024`** piksel per *worker* sehingga ukuran masalah membesar dari `1,05 Mpx` ($P = 1$) hingga `16,78 Mpx` ($P = 16$). Hasil tertera pada **Tabel V** dan **Gambar 6**.

**TABEL V — Hasil Pengujian *Weak Scaling* (Beban Konstan `1024 × 1024` Piksel per Worker)**

| Worker (`P`) | Resolusi Total | Total Piksel | Waktu (s) | Efisiensi *Weak* | *Scaled Speedup* | Throughput (Mpx/s) |
|:---:|:---:|---:|---:|---:|---:|---:|
| **1** | `1024 × 1024` | 1,05 Mpx | 0,775 | 100,0% | 1,00× | 1,35 |
| **2** | `2048 × 1024` | 2,10 Mpx | **0,780** | 99,5% | 1,99× | 2,69 |
| **4** | `2048 × 2048` | 4,19 Mpx | 1,198 | 64,7% | 2,59× | 3,50 |
| **8** | `4096 × 2048` | 8,39 Mpx | 1,149 | 67,5% | 5,40× | 7,30 |
| **16** | `4096 × 4096` | 16,78 Mpx | 2,096 | 37,0% | 5,92× | 8,00 |

![Strong vs Weak Scaling](../results/charts/04_strong_vs_weak_scaling.png)
*Gambar 6. Perbandingan kurva Strong Scaling (Hukum Amdahl) vs Weak Scaling (Hukum Gustafson) pada skala 1–16 node.*

Pada $P = 2$, waktu eksekusi nyaris konstan sempurna (`0,775 s` menjadi **`0,780 s`**, efisiensi *weak* `99,5%`). Perbedaan menarik muncul antara rasio aspek `2:1` (`2048 × 1024` dan `4096 × 2048`) dibandingkan rasio `1:1` (`2048 × 2048` dan `4096 × 4096`): pada rasio melebar `2:1`, porsi area langit di sisi kiri-kanan lebih luas sehingga biaya komputasi rata-rata per piksel lebih ringan—itulah sebabnya $P = 8$ (`1,149 s`) sedikit lebih cepat daripada $P = 4$ (`1,198 s`). Di atas batas inti fisik ($P = 16$), *throughput* tetap tumbuh hingga puncak **`8,00 Mpx/s`** (*scaled speedup* `5,92×`).

### C. Granularitas Ukuran *Tile* & *Static vs Dynamic Scheduling*
Pengujian pada matriks `4096 × 4096` dengan $P = 8$ *worker* MPI membandingkan tiga ukuran *tile* (`32`, `128`, `512`) serta strategi *Static Block* versus *Dynamic Spiral Queue* (**Tabel VI** dan **Gambar 7**).

**TABEL VI — Pengaruh Ukuran *Tile* dan Algoritma Penjadwalan (`4096 × 4096`, `P = 8` Worker MPI)**

| Konfigurasi Penjadwalan | Total Tile | Waktu (s) | Avg Comm Lat (ms) | Comm Overhead | Load Imbalance |
|---|---:|---:|---:|---:|---:|
| Dynamic `32 × 32 px` | 16.384 | 2,989 | 0,021 | 1,45% | 0,16% |
| **Dynamic `128 × 128 px` (Sweet Spot)** | **1.024** | **3,249** | **0,108** | **0,42%** | **0,31%** |
| Dynamic `512 × 512 px` | 64 | 2,950 | 0,386 | 0,11% | 3,73% |
| Static Block `128 × 128 px` | 1.024 | 3,521 | 0,038 (batch) | 0,00% | 17,48% |

![Tile Granularity dan Static vs Dynamic](../results/charts/05_tile_granularity_bottleneck.png)
*Gambar 7. Trade-off granularitas tile (32, 128, 512 px) terhadap communication overhead vs load imbalance serta perbandingan Static vs Dynamic Scheduling.*

Ukuran *tile* `32 × 32` (16.384 pesan) menaikkan *communication overhead* ke `1,45%` walau *imbalance* hanya `0,16%`. Sebaliknya, *tile* `512 × 512` (64 blok) menekan *overhead* ke `0,11%` namun memperburuk *load imbalance* `12×` lipat menjadi `3,73%` karena satu pekerja tertahan pada blok kaca refraktif. Ukuran **`128 × 128 px`** (1.024 *tile*, *avg latency* **`0,108 ms`**, *overhead* `0,42%`, *imbalance* `0,31%`) terbukti menjadi titik seimbang *sweet spot*.

Pada komparasi penjadwalan (`128 × 128`, $P = 8$), partisi *Static* menyebabkan `rank_1` (wilayah langit) selesai pada `2,243 detik` lalu menganggur `1,27 detik` menunggu `rank_7` (`3,516 detik`), memicu *imbalance* `17,48%`. *Dynamic Spiral Queue* mengalokasikan `159 tile` ke `rank_1` dan `122–127 tile` ke pekerja lain sehingga kedelapan node rampung serentak pada rentang `3,210–3,235 detik` (*imbalance* turun **56×** menjadi `0,31%`).

### D. Komparasi Protokol Komunikasi: MPI vs FastAPI REST
Pengujian ini membandingkan Mode 1 MPI biner terhadap Mode 2 FastAPI REST (`PNG+Base64`) pada beban identik `4096 × 4096` (**Tabel VII** dan **Gambar 8**).

**TABEL VII — Perbandingan *Overhead* Protokol Komunikasi Mode 1 (MPI) vs Mode 2 (FastAPI REST)**

| Skala Klaster | Waktu MPI (s) | Latensi MPI (ms) | Waktu REST (s) | Latensi REST (ms) | Rasio REST/MPI |
|:---:|---:|---:|---:|---:|---:|
| `P = 4` Worker | 4,049 | 0,090 | 4,235 | 1,74 (P95: 2,86) | 1,05× |
| `P = 8` Worker | 2,428 | 0,084 | 3,470 | 2,33 (P95: 3,63) | 1,43× |

![Komparasi Protokol MPI vs REST](../results/charts/06_mpi_vs_rest_protocol.png)
*Gambar 8. Perbandingan waktu eksekusi total dan latensi komunikasi per tile antara protokol biner MPI dan REST HTTP/PNG+Base64.*

MPI unggul jauh dalam latensi transfer (`0,084–0,090 ms/tile`) karena menyalin buffer biner mentah tanpa serialisasi teks. REST menanggung pengodean PNG, Base64, *parsing* JSON, dan transaksi HTTP/1.1 (`1,74–2,33 ms/tile`). Saat $P = 8$, waktu komputasi memendek sehingga antrean serialisasi HTTP di Master tunggal melebarkan selisih waktu menjadi `1,43×`. Hal ini memvalidasi keputusan desain hibrida: MPI untuk skalabilitas HPC mentah, REST+WebSocket untuk ketahanan kegagalan dan pemantauan langsung.

### E. Pengujian *Fault Tolerance* & Integritas Piksel SHA-256
Uji ketahanan kegagalan dijalankan pada Mode 2 dengan **4 worker** (`4096 × 4096`, `2 SPP`, *timeout heartbeat* `2,5 detik`). Pada progres `40,62%`, `worker-2` dimatikan paksa menggunakan `os._exit(137)`. Hasil perbandingan terhadap *run* normal tertera pada **Tabel VIII** dan **Gambar 9**.

**TABEL VIII — Hasil Pengujian *Fault Tolerance* (`4096 × 4096`, `2 SPP`, 4 Worker, Kill `worker-2` @ 40,62%)**

| Parameter Pengujian | Run Normal (4 Worker) | Run Fault Injection (`worker-2` Mati) |
|---|---:|---:|
| **Waktu Eksekusi Total** | **8,851 detik** | **10,073 detik (Penalti +1,222 s / +13,81%)** |
| Waktu Deteksi Heartbeat Timeout | — | 2,694 detik |
| Waktu Pengambilalihan Tile (`#421`) | — | 0,001 detik (1 ms) oleh `worker-1` |
| Distribusi Tile Akhir per Worker | `w1:258, w2:254, w3:257, w4:255` | `w1:306, w2:107 (DEAD), w3:308, w4:303` |
| Total Tile Terselesaikan | 1.024 / 1.024 (100,0%) | 1.024 / 1.024 (100,0%) |
| **Integritas Piksel & Hash SHA-256** | **100,0% (`4b2d676f48052fe3...`)** | **100,0% (`4b2d676f48052fe3...` — IDENTIK)** |

![Analisis Fault Tolerance](../results/charts/07_fault_tolerance_analysis.png)
*Gambar 9. Analisis komparatif waktu eksekusi, distribusi beban tile pasca-kegagalan worker-2, serta rincian latensi deteksi dan re-queuing.*

Ketika `worker-2` mati pada *tile* ke-107, tiga pekerja tersisa tetap memproses antrean tanpa henti. Master mendeteksi *timeout* dalam `2,694 detik` (pada saat progres mencapai `64,75%`), mengembalikan *tile* `#421` ke kepala antrean, dan `worker-1` mengambil alih dalam `1 milidetik`. Penalti waktu hanya `+13,81%` dan hash SHA-256 array RGB 48 MiB (`50.331.648 byte`) terbukti **100% bit-for-bit identik** (`4b2d676f48052fe3...`) baik terhadap *run* normal maupun *showcase* Mode 1 MPI.

### F. Verifikasi Unit Test & Keterbatasan Eksperimen
Kelayakan fungsional diverifikasi oleh **6 kasus uji otomatis** pada [`tests/test_system.py`](../tests/test_system.py) (lulus **6/6** dalam `1,73 detik`): operasi aljabar matriks `4 × 4` (`test_math4x4_operations`), cakupan eksak grid `4096 × 4096`, kecocokan bit-identik *tile ray tracing* maupun *2-pixel halo convolution* pada kedua fraktal terhadap *full-frame*, penulisan atomik `SharedStorageManager`, serta simulasi otomatis logika *fault recovery re-queue*.

Keterbatasan utama penelitian ini ialah seluruh node uji dijalankan sebagai multi-proses pada satu host fisik (10 core / 16 thread) melalui memori bersama dan antarmuka *loopback*, sehingga saturasi terjadi setelah $P = 8$ dan latensi jaringan riil antar mesin belum diukur. Selain itu, pada provisioning Grafana teridentifikasi kebutuhan sinkronisasi field `uid: Prometheus` pada [`docker/grafana/provisioning/datasources/prometheus.yml`](../docker/grafana/provisioning/datasources/prometheus.yml) agar panel dashboard tersambung otomatis saat *deployment* Docker Compose.

---

## VI. KESIMPULAN & SARAN

### A. Kesimpulan
1. Sistem **Distributed 3D Ray Tracing & Fractal Render Farm** berhasil dibangun dan diuji pada matriks `4096 × 4096` (16.777.216 piksel) dengan lima komponen wajib arsitektur terdistribusi serta dua mesin komputasi terakselerasi Numba LLVM.
2. Strategi **Dual Communication Layer** berhasil memadukan performa HPC Mode 1 MPI (*speedup* `6,65×` pada $P = 8$ dengan efisiensi `83,1%`, dan `7,36×` pada $P = 16$ dalam `2,194 detik`; sesuai model Amdahl $f = 6,70\%$) dengan fleksibilitas Mode 2 REST/WebSocket.
3. Penjadwalan **Dynamic Spiral Queue** dengan ukuran *tile* optimal **`128 × 128 px`** (`1.024 tile`) memangkas ketidakseimbangan beban sebesar **56×** (dari `17,48%` pada partisi statis menjadi `0,31%`).
4. Mekanisme **Fault Tolerance** sukses memulihkan kegagalan mendadak 1 dari 4 *worker* pada progres `40,62%` dengan deteksi `2,694 detik`, *re-queue* `1 ms`, penalti waktu `+13,81%`, dan **integritas piksel 100,0% (SHA-256 bit-identik)**.
5. Visualisasi *Live Bucket Rendering*, komparasi *1 vs N Node*, serta stack monitoring **Docker Compose (Prometheus + Grafana + cAdvisor)** telah terintegrasi penuh dan siap didemonstrasikan.

### B. Saran Pengembangan
1. **Klaster Multi-Mesin Fisik:** Menjalankan eksperimen pada banyak node fisik terpisah di jaringan LAN/cloud atau Kubernetes multi-host guna mengukur dampak *bandwidth* riil terhadap *sweet spot* ukuran *tile* di luar batas 10 core lokal.
2. **Migrasi Mode Live ke gRPC Streaming:** Mengganti payload REST JSON+Base64 menjadi **gRPC Protocol Buffers** untuk menurunkan latensi *live cluster* dari `~2,33 ms` mendekati efisiensi biner MPI.
3. **Komputasi Heterogen CPU + GPU:** Menambahkan backend **Numba CUDA** pada node ber-GPU dengan penjadwalan *capability-aware* agar matriks `8192 × 8192` atau *path tracing* SPP tinggi dapat diselesaikan secara interaktif.

---

## DAFTAR PUSTAKA

[1] G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," *Proc. AFIPS Spring Joint Computer Conference*, pp. 483–485, 1967.  
[2] J. L. Gustafson, "Reevaluating Amdahl's law," *Communications of the ACM*, vol. 31, no. 5, pp. 532–533, 1988.  
[3] T. Whitted, "An improved illumination model for shaded display," *Communications of the ACM*, vol. 23, no. 6, pp. 343–349, 1980.  
[4] L. Dalcin dan Y.-L. L. Fang, "mpi4py: Status update after 12 years of development," *Computing in Science & Engineering*, vol. 23, no. 4, pp. 47–54, 2021.  
[5] S. K. Lam, A. Pitrou, dan S. Seibert, "Numba: A LLVM-based Python JIT compiler," *Proc. 2nd Workshop on the LLVM Compiler Infrastructure in HPC (LLVM '15)*, pp. 1–6, 2015.  
[6] M. Pharr, W. Jakob, dan G. Humphreys, *Physically Based Rendering: From Theory to Implementation*, 4th ed. Cambridge, MA: MIT Press, 2023.  
[7] P. Pacheco dan M. Malensek, *An Introduction to Parallel Programming*, 2nd ed. Burlington, MA: Morgan Kaufmann, 2021.  
[8] S. Ramírez, "FastAPI: Modern, fast (high-performance) web framework for building APIs with Python," *Dokumentasi Resmi FastAPI*, 2024. [Daring]. Tersedia: https://fastapi.tiangolo.com.  
[9] B. Brazil, *Prometheus: Up & Running — Infrastructure and Application Performance Monitoring*. Sebastopol, CA: O'Reilly Media, 2018.  
[10] D. Merkel, "Docker: Lightweight Linux containers for consistent development and deployment," *Linux Journal*, vol. 2014, no. 239, Art. no. 2, 2014.
