# Running fnn on the lab's Jetson (no internet)

Target: Jetson Orin Nano (sm_87) with Ubuntu 24.04, CUDA 13.2, g++ 13.3, Python 3.12, 7.4 GB
of RAM shared by CPU and GPU, 25 W power mode. Nothing below needs internet access or pip.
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
nvcc --version                         # expect "release 13.x"; note the exact version
which nvcc g++; g++ --version          # g++ 13.3 is accepted by CUDA 13 as host compiler
```

If `nvcc` is missing, check `ls /usr/local/ | grep cuda`. A versioned directory such as
`/usr/local/cuda-13.2/bin` works the same way. The Makefile also finds
`/usr/local/cuda/bin/nvcc` by itself when PATH lacks it.

## 3. Record the machine state (before any run)

```sh
mkdir -p results
H=$(hostname)
{ date; uname -a; cat /etc/nv_tegra_release 2>/dev/null; nvcc --version | tail -2
  sudo nvpmodel -q; free -h; df -h .; } > results/lab_machine_$H.txt 2>&1
cat results/lab_machine_$H.txt         # the power mode must say 25W (as last time)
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
make test-offline   2>&1 | tee results/lab_test_$H.log        # CPU suite without the .venv (~5 min)
make test-cuda      2>&1 | tee results/lab_test_cuda_$H.log   # GPU suite (~5-10 min)
```

**What to expect.**
- **`make test-offline`.** `FMATH tanhf ... differing=N` is expected on glibc 2.39: its
  `tanhf` is not the correctly rounded one fnn ports. It is informational, and fnn uses
  its own port on every machine. The NumPy check prints SKIP if NumPy is not installed.
- **`make test-cuda`.** Here `compute-sanitizer` should work, unlike under WSL2. Device
  `fmath` must equal host `fmath` (`differing=0`), and every CPU-vs-GPU `--exact` row
  must say byte-identical.

## 6. Benchmarks

```sh
make bench-gpu-quick 2>&1 | tee results/lab_bench_quick_$H.log   # reduced subset, ~10 min
make bench-gpu       2>&1 | tee results/lab_bench_full_$H.log    # everything; budget ~45-60 min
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
cp results/gpu_*_$H.* results/gpu_exactness_$H.csv results/lab_*_$H.* results/tegrastats_$H.log $USB/
sync; ls -la $USB/
```

## 8. Back on your PC

```sh
cp /media/.../gpu_*_<jetson-host>.* /media/.../lab_* results/
make plots                                        # adds the Jetson to the GPU figures
git add results/gpu_*_<jetson-host>.* results/lab_* && git commit -m "Jetson GPU results"
```

## Troubleshooting

| symptom | fix |
|---|---|
| `nvcc: command not found` | `export PATH=/usr/local/cuda/bin:$PATH` |
| `no host compiler accepted by nvcc` | `make cuda NVCC_HOST=g++-13` (or whichever `g++-N` exists) |
| `fnn_cuda: CUDA error ... no CUDA-capable device` | another process holds the GPU, or the board is in a low power state; reboot, check `tegrastats` |
| running out of memory on covertype | close other programs; the full covertype run needs ~0.6 GB host + device (shared) |
| `make test-cuda` prints SKIP | `./fnn_cuda` could not use the GPU; run it by hand to see the CUDA error |
