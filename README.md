# Distributed 3D Ray Tracing & Fractal Render Farm

**Pengembangan Tema 3: High-Performance Computing (HPC) for Matrix Computation (Matriks `4096 × 4096`)**  
Mata Kuliah **Komputasi Paralel dan Terdistribusi (3 SKS)** — Program Studi Informatika, Fakultas Teknik, Universitas Siliwangi  
Dosen Pengampu: *Ir. Randi Rizal, Ph.D.*

---

## 1. Gambaran Umum Proyek

Proyek ini mengimplementasikan sistem **bucket rendering terdistribusi berkinerja tinggi** yang memetakan kewajiban komputasi matriks `4096 × 4096` (total **16.777.216 piksel**) ke dalam dua mesin komputasi paralel terakselerasi **Numba `@njit(parallel=True)`**:

1. **Opsi A — 3D Ray Tracing Engine (`raytracing_3d`)**:
   - Operasi eksplisit **matriks transformasi kamera `4 × 4`** (`CamToWorld × InvProj`) serta aljabar vektor 3D (`dot`/`cross` product) per piksel.
   - Multi-bounce Whitted Ray Tracing iteratif: pencahayaan Blinn-Phong multi-lampu, bayangan (*shadow rays* + transmisi parsial kaca), refleksi cermin/logam, refraksi dielektrik kaca (**Hukum Snell + Aproksimasi Fresnel Schlick**), *anti-aliasing* supersampling (SPP), dan *ACES Filmic Tone Mapping*.
2. **Opsi B — 3D Mandelbulb & Deep Mandelbrot Fractal + Matrix Convolution (`mandelbulb_3d`, `mandelbrot_convolution`)**:
   - *Distance Estimator Ray Marching* 3D Mandelbulb pangkat-8 dengan transformasi kamera `4 × 4`, normal gradien 3D, *ambient occlusion*, serta iterasi kompleks Mandelbrot kedalaman tinggi.
   - Pasca-pemrosesan **Konvolusi Matriks** (`3 × 3 Sharpen` + `5 × 5 Gaussian Bloom`) dengan teknik **2-pixel halo padding** agar batas antar *tile* **100% bebas sambungan (*zero-seam*)**.

---

## 2. Topologi & 5 Komponen Wajib Arsitektur Sistem

Sistem menerapkan strategi **Dual Communication Layer (Hybrid HPC + Fault-Tolerant Containerized Orchestration)**:
- **Mode 1 — HPC Benchmark (`mpi4py` + Numba)**: Komunikasi biner *point-to-point* berlatensi sub-milidetik (`< 0.1 ms`) untuk pengujian *strong scaling*, *weak scaling*, *speedup*, efisiensi, dan *communication bottleneck*.
- **Mode 2 — Fault-Tolerant Live Cluster (FastAPI REST + WebSocket + Docker Compose)**: Visualisasi *Live Bucket Rendering* progresif, simulasi pemutusan paksa node (*Chaos Kill* / `docker kill`), *automatic re-queuing*, komparasi *Side-by-Side (1 vs N Node)*, serta pemantauan **Prometheus + Grafana + cAdvisor (Bonus +5%)**.

```mermaid
flowchart TD
    UI["Web Visualization & Control Dashboard\n(Live 4K Canvas | Kill Node | 1 vs N Compare | Chart.js)"]
    MON["Monitoring Stack (Bonus +5%)\nPrometheus + Grafana + cAdvisor"]
    MASTER["1. Master / Coordinator Node\n(FastAPI / MPI Rank 0)\n- Dynamic Spiral Tile Queue (1.024 tiles)\n- Task Leasing & Heartbeat Monitor (3s)\n- Auto Re-queuing & /metrics Exporter"]
    COMM["3. Dual Communication Layer\nMode 1: MPI (mpi4py) | Mode 2: REST + WebSocket"]
    W1["2. Worker Node 1\nNumba @njit(parallel=True)\n4x4 Matrix & Ray/Fractal Kernel"]
    W2["2. Worker Node 2\nNumba @njit(parallel=True)\n4x4 Matrix & Ray/Fractal Kernel"]
    WN["2. Worker Node N (2..16)\nNumba @njit(parallel=True)\n4x4 Matrix & Ray/Fractal Kernel"]
    STORE["4. Shared / Distributed Storage\n(Docker Shared Volume / Local Shared Dir)\nScene JSON | Atomic Tile Checkpoints (.npy) | 4K PNG"]

    UI <-->|WebSocket / REST| MASTER
    MON -->|Scrape /metrics| MASTER
    MASTER <--> COMM
    COMM <--> W1
    COMM <--> W2
    COMM <--> WN
    W1 --> STORE
    W2 --> STORE
    WN --> STORE
    MASTER <--> STORE
```

| Komponen Wajib UAS | Implementasi di Proyek | Lokasi Kode |
|---|---|---|
| **1. Master / Coordinator Node** | Dynamic Tile Queue, Task Leasing, Heartbeat Monitor, Auto Re-queue, 4K Assembler | [`src/cluster/master.py`](src/cluster/master.py), [`src/mpi_engine/mpi_render.py`](src/mpi_engine/mpi_render.py) |
| **2. Worker Node** | Multi-core Numba `@njit` worker (Ray Tracing 3D + Mandelbulb/Mandelbrot + Convolution) | [`src/cluster/worker.py`](src/cluster/worker.py), [`src/kernel/`](src/kernel/) |
| **3. Communication Layer** | Mode 1: `mpi4py` binary P2P; Mode 2: FastAPI REST + WebSocket live push | [`src/mpi_engine/mpi_render.py`](src/mpi_engine/mpi_render.py), [`src/cluster/`](src/cluster/) |
| **4. Shared / Distributed Storage** | Scene JSON, atomic `.npy` tile checkpoint, assembler PNG 4K + verifikasi integritas SHA-256 | [`src/common/storage.py`](src/common/storage.py), `storage/`, `scenes/` |
| **5. Monitoring Module (+5%)** | Prometheus `/metrics` exporter, Live Telemetry Chart.js, Grafana Dashboard & cAdvisor | [`docker/docker-compose.yml`](docker/docker-compose.yml), [`docker/prometheus.yml`](docker/prometheus.yml), [`docker/grafana/`](docker/grafana/) |

---

## 3. Struktur Direktori

```text
.
├── README.md
├── requirements.txt
├── scenes/                            # 4 definisi scene 3D JSON (Ray Tracing & Fraktal)
│   ├── raytrace_studio.json
│   ├── raytrace_orbital.json
│   ├── mandelbulb_3d.json
│   └── mandelbrot_cosmic.json
├── src/
│   ├── common/                        # Konfigurasi, skema Pydantic, SharedStorageManager
│   ├── kernel/                        # Matriks 4x4, Ray Tracer 3D, Mandelbulb/Mandelbrot + Konvolusi
│   ├── mpi_engine/                    # Mode 1: HPC MPI Engine (mpi4py Dynamic & Static)
│   ├── cluster/                       # Mode 2: FastAPI Master, Worker, Local Multi-Process Launcher
│   └── web/                           # Dashboard Web Live Bucket Canvas + Chaos Kill + 1 vs N Compare
├── benchmarks/
│   ├── run_benchmarks.py              # Suite uji otomatis 6 parameter UAS + 4K Showcase
│   └── generate_charts.py             # Generator 7 grafik 300-DPI bergaya IEEE
├── docker/                            # Dockerfile, docker-compose.yml, Prometheus, Grafana provisioning
├── scripts/                           # Skrip cepat PowerShell untuk Windows
├── tests/                             # Unit & integration test (pytest)
├── results/                           # Dataset JSON/CSV eksperimen & 7 grafik 300-DPI
├── storage/                           # Checkpoints & citra 4K hasil render
└── docs/
    ├── LAPORAN_UAS_IEEE.md            # Draft Laporan Akhir 6 Bab berformat IEEE
    └── PANDUAN_DEMO_10_MENIT.md       # Skrip presentasi & demo 10 menit
```

---

## 4. Dependensi & Instalasi

### Prasyarat
- **Python 3.12** (disarankan untuk dukungan wheel penuh `numba` dan `mpi4py`)
- **MPI Runtime**:
  - Windows: **Microsoft MPI (MS-MPI)** (`mpiexec`)
  - Linux / macOS / Docker: **OpenMPI** (`mpirun` / `mpiexec`)
- *(Opsional untuk Bonus +5%)*: **Docker Desktop** / Docker Engine + Docker Compose v2

### Instalasi Lingkungan Virtual (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Verifikasi Instalasi (Unit & Integration Test)
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/test_system.py
```

---

## 5. Cara Menjalankan Sistem

### A. Mode 2 — Live Interactive Cluster Lokal (Tanpa Docker — Siap Demo)
Jalankan 1 Master + 6 Worker (masing-masing 2 thread Numba) dalam satu perintah:
```powershell
.\scripts\start_live_cluster.ps1 -Workers 6 -Threads 2 -Port 8000
```
Atau langsung via Python:
```powershell
.\.venv\Scripts\python.exe -m src.cluster.local_launcher --workers 6 --threads 2 --port 8000
```
Lalu buka browser di:
- **Live Render Farm Dashboard**: `http://127.0.0.1:8000`
- **Prometheus Metrics Exporter**: `http://127.0.0.1:8000/metrics`

### B. Mode 2 — Deployment Penuh Docker Compose + Prometheus + Grafana + cAdvisor (Bonus +5%)
```bash
# Jalankan dengan 4 worker (default), atau skalakan ke 2, 4, 8, hingga 16 worker:
docker compose -f docker/docker-compose.yml up --build --scale worker=8

# Simulasi Fault Tolerance secara langsung dari terminal:
docker ps
docker kill <nama_kontainer_worker>
```
Akses layanan monitoring:
- **Web Dashboard**: `http://localhost:8000`
- **Prometheus**: `http://localhost:9090`
- **Grafana** (login `admin` / `admin`, dashboard terpasang otomatis): `http://localhost:3000`
- **cAdvisor**: `http://localhost:8080`

### C. Mode 1 — HPC MPI Engine (`mpi4py`)
```powershell
# Baseline sekuensial (1 node, 4096 x 4096):
$env:NUMBA_NUM_THREADS="1"
mpiexec -n 1 .\.venv\Scripts\python.exe -m src.mpi_engine.mpi_render --scene raytrace_studio --width 4096 --height 4096 --tile-size 128 --spp 1

# Paralel terdistribusi (1 Master + 8 Worker = 9 MPI ranks):
.\scripts\run_mpi_demo.ps1 -Scene raytrace_studio -Workers 8 -Width 4096 -Height 4096 -TileSize 128 -Spp 2

# Render 4K Fraktal 3D Mandelbulb + Matrix Convolution:
.\scripts\run_mpi_demo.ps1 -Scene mandelbulb_3d -Workers 8 -Width 4096 -Height 4096 -TileSize 128 -Spp 1
```
*(Catatan di Linux/Docker OpenMPI untuk 16 worker pada mesin ber-core lebih sedikit, tambahkan `--oversubscribe` pada `mpirun`.)*

### D. Menjalankan Seluruh Suite Benchmark & Membuat Grafik 300-DPI
```powershell
.\scripts\run_all_benchmarks.ps1
```

---

## 6. Ringkasan Hasil Pengujian Perangkat Keras Aktual

Diukur pada **Intel Core i7-13620H (10 Core Fisik / 16 Thread Logis, RAM 15,73 GB)** pada matriks **`4096 × 4096` (16.777.216 piksel, 1.024 tile `128 × 128`)**:

### Strong Scaling (Mode 1 MPI, `raytrace_studio` 4096×4096)
| Worker (`P`) | Waktu Total (s) | Speedup (`S`) | Efisiensi (`E`) | Throughput (tiles/s) | Avg Comm Latency (ms) |
|---:|---:|---:|---:|---:|---:|
| **1** (Seq) | 16,147 | 1,00× | 100,0% | 63,4 | 0,000 |
| **2** | 7,209 | 2,24× | 112,0% | 142,0 | 0,136 |
| **4** | 4,049 | 3,99× | 99,7% | 252,9 | 0,090 |
| **8** | 2,428 | 6,65× | 83,1% | 421,7 | 0,084 |
| **16** | 2,194 | 7,36× | 46,0% | 466,6 | 0,571 |

### Temuan Utama Lainnya
- **Dynamic vs Static Scheduling (`P = 8`)**: Dynamic Spiral Queue menekan *load imbalance* dari **17,48%** (Static) menjadi hanya **0,31%** (**56× lebih merata**).
- **Komparasi Protokol (`P = 8`, `4096 × 4096`)**: MPI mencapai latensi **0,08 ms/tile** (`2,43 s`) dibanding REST+PNG **2,33 ms/tile** (`3,47 s`, rasio `1,43×`).
- **Uji Fault Tolerance (`4096 × 4096`, `2 SPP`, 4 Worker, Kill `worker-2` @ 40,6%)**:
  - Waktu normal: **8,851 s** vs dengan kegagalan 1 node: **10,073 s** (penalti `+13,81%`).
  - Deteksi timeout: **2,694 s**; pengambilalihan tile (*priority re-queue*): **0,001 s (1 ms)**.
  - **Integritas citra akhir: 100,0%** dengan hash kriptografi **SHA-256 bit-for-bit identik** (`4b2d676f48052fe3...`) terhadap hasil render normal maupun hasil MPI Mode 1!

---

## 7. Hasil Render 4K (`4096 × 4096`) & Grafik Evaluasi

| 3D Ray Tracing Studio (4K) | 3D Mandelbulb + Konvolusi (4K) | Cosmic Mandelbrot + Konvolusi (4K) |
|:---:|:---:|:---:|
| ![Raytrace 4K](storage/outputs/showcase_raytrace_studio_4096x4096_preview.png) | ![Mandelbulb 4K](storage/outputs/showcase_mandelbulb_3d_4096x4096_preview.png) | ![Mandelbrot 4K](storage/outputs/showcase_mandelbrot_cosmic_4096x4096_preview.png) |

Seluruh 7 grafik performa 300-DPI tersimpan di [`results/charts/`](results/charts/), laporan ilmiah lengkap 6 bab berformat IEEE tersedia di [`docs/LAPORAN_UAS_IEEE.md`](docs/LAPORAN_UAS_IEEE.md), dan skrip presentasi 10 menit tersedia di [`docs/PANDUAN_DEMO_10_MENIT.md`](docs/PANDUAN_DEMO_10_MENIT.md).
