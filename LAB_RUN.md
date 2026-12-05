# Running fnn on the lab's Jetson (no internet)

Target: Jetson Orin Nano (sm_87). The lab board used on 2026-12-03 (label CAD03, hostname
`ubuntu`) was a Jetson Orin Nano Engineering Reference Developer Kit Super with L4T R36.5
(Ubuntu 22.04), CUDA 12.6, g++ 11.4, Python 3.10.12, glibc 2.35, 6 ARM cores and 7.4 GB of
RAM shared by CPU and GPU, in power mode MAXN_SUPER (mode 2). An earlier version of this file
assumed Ubuntu 24.04, CUDA 13.2, g++ 13.3, glibc 2.39 and a 25 W mode; that was wrong for this
board (see `results/lab_machine_ubuntu.txt`). Nothing below needs internet access or pip.
The tests and benchmarks use only the Python standard library.

## 0. Before the lab (on your PC)

```sh
make lab-bundle      # writes fnn.bundle (whole git repo), fnn_src.tgz (sources only) and fnn_data.tgz
```

- `fnn_data.tgz` holds only what `make test-cuda` and the GPU benchmark read: the processed
  train/test CSVs of mushroom, chess, connect4, adult, covertype_50k, covertype_200k and
  covertype, about 20 MB. It has no raw data and no fold files.
- Copy `fnn.bundle`, `fnn_src.tgz` and `fnn_data.tgz` to the USB stick.

## 1. Get the code and data onto the Jetson

```sh
lsblk                                  # find the USB stick; usually auto-mounted:
ls /media/$USER/                       # e.g. /media/$USER/USB
USB=/media/$USER/USB                   # adjust
cd ~
git clone $USB/fnn.bundle fnn          # or, without git:  mkdir fnn && tar xzf $USB/fnn_src.tgz -C fnn
cd fnn
tar xzf $USB/fnn_data.tgz              # -> data/processed/*.train.csv, *.test.csv
ls data/processed | wc -l              # 14 files
```

## 2. CUDA toolchain

```sh
export PATH=/usr/local/cuda/bin:$PATH  # JetPack puts nvcc here, not on PATH
nvcc --version                         # "release 12.6" on the lab board; note the exact version
which nvcc g++; g++ --version          # g++ 11.4 on the lab board; nvcc 12.6 accepts it as host compiler
```

If `nvcc` is missing, check `ls /usr/local/ | grep cuda`. A versioned directory such as
`/usr/local/cuda-12.6/bin` works the same way. The Makefile also finds
`/usr/local/cuda/bin/nvcc` by itself when PATH lacks it.

## 3. Record the machine state (before any run)

```sh
mkdir -p results
H=$(hostname)
{ date; uname -a; cat /etc/nv_tegra_release 2>/dev/null; nvcc --version | tail -n 2;
  sudo nvpmodel -q; tr -d '\0' < /proc/device-tree/model; echo; python3 --version;
  free -h; df -h .; } > results/lab_machine_$H.txt 2>&1
cat results/lab_machine_$H.txt         # the lab board said MAXN_SUPER (mode 2); record what it says
```

- Do not change the power mode or run `jetson_clocks` unless the lab allows it. If you do,
  record it, since both change the timings.
- `nvpmodel -q` needs sudo. Without it, `cat /etc/nvpmodel.conf | grep -i "POWER_MODEL"`
  shows the available modes.

Start logging utilization and memory for the whole session (stop it at step 7):

```sh
tegrastats --interval 1000 --logfile results/tegrastats_$H.log &
```

## 4. Build

```sh
make -j6                               # ./fnn, ./fnn_debug, ./fnn_f64 (CPU)
make cuda                              # ./fnn_cuda; prints the nvcc version and host compiler
make bench/gemm_bench tests/test_fmath_cuda
```

`make cuda` builds sm_87 code, so no JIT happens on the Orin.

## 5. Tests

```sh
make test-offline   2>&1 | tee results/lab_test_$H.log        # CPU suite without the .venv (< 10 min)
make test-cuda      2>&1 | tee results/lab_test_cuda_$H.log   # GPU suite (~3 min)
```

**What to expect.**
- **`make test-offline`.** On glibc 2.35 (the lab board) `FMATH expf ... differing=2` and
  `FMATH tanhf ... differing=118658824` are expected: that libm is not what `fmath.h` ports.
  It is informational, and fnn uses its own port on every machine. The NumPy check prints
  SKIP if NumPy is not installed. Expect 29 checks, 0 failures, 0 sanitizer reports.
- **`make test-cuda`.** Device `fmath` must equal host `fmath` (`differing=0`), and every
  CPU-vs-GPU `--exact` row must say byte-identical.
- **compute-sanitizer needs root on the Jetson.** As a normal user it prints `Error: GPU
  debugging features are disabled` and `ERROR SUMMARY: 1 error`, and `make test-cuda` then
  reports the two memcheck rows as FAIL (14 of 16 pass; the program itself runs normally).
  Run the memory check with sudo instead (`sudo` resets PATH, hence the full path):

```sh
{ sudo /usr/local/cuda/bin/compute-sanitizer --tool memcheck ./fnn_cuda train \
    --train data/examples/blobs3_train.csv --test data/examples/blobs3_test.csv --epochs 2 --batch 16
  sudo /usr/local/cuda/bin/compute-sanitizer --tool memcheck ./fnn_cuda train \
    --train data/examples/blobs3_train.csv --test data/examples/blobs3_test.csv --epochs 2 --batch 16 --exact
} 2>&1 | tee results/lab_memcheck_sudo_$H.log    # expect "ERROR SUMMARY: 0 errors" twice
```

## 6. Benchmarks

```sh
make bench-gpu-quick 2>&1 | tee results/lab_bench_quick_$H.log   # reduced subset, 2 min 5 s on the lab board
make bench-gpu       2>&1 | tee results/lab_bench_full_$H.log    # everything, 24 min 25 s on the lab board
```

- **Interruptions.** Both are resumable: rerunning skips finished rows, so a stopped
  terminal costs only the run in progress.
- **Output files** (each row has the hostname and device):
  `results/gpu_<host>.csv`, `results/gpu_sweep_<host>.csv`, `results/gpu_kernels_<host>.csv`,
  `results/gpu_machine_<host>.txt`.
- **If time is short, run only the quick one.** Quick and full rows go to the same files,
  marked `run=quick` / `run=full`.

## 7. Copy the results back

```sh
kill %1 2>/dev/null || sudo pkill tegrastats      # stop tegrastats
free -h >> results/lab_machine_$H.txt
cp results/*$H* $USB/                             # gpu_$H.csv, gpu_*_$H.*, lab_*_$H.*, tegrastats_$H.log
sync; ls -la $USB/
```

## 8. Back on your PC

```sh
cp /media/.../*<jetson-host>* results/
make plots                                        # adds the Jetson to the GPU figures
git add results/*<jetson-host>* && git commit -m "Jetson GPU results"
```

## Troubleshooting

| symptom | fix |
|---|---|
| `nvcc: command not found` | `export PATH=/usr/local/cuda/bin:$PATH` |
| `no host compiler accepted by nvcc` | `make cuda NVCC_HOST=g++-13` (or whichever `g++-N` exists) |
| `fnn_cuda: CUDA error ... no CUDA-capable device` | another process holds the GPU, or the board is in a low power state; reboot, check `tegrastats` |
| running out of memory on covertype | close other programs; the full covertype GPU run peaked at 356 MB RSS + 145 MB device memory (shared) on the lab board |
| memcheck FAIL: `GPU debugging features are disabled` | compute-sanitizer needs root on the Jetson; run it with sudo (step 5) |
| `make test-cuda` prints SKIP | `./fnn_cuda` could not use the GPU; run it by hand to see the CUDA error |
