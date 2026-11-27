# baremetal-os-n4120

> [!NOTE]
> **Disclaimer & Attribution:**
> This repository is an **experimental, educational port** of [**alesha-pro/llm.asm**](https://github.com/alesha-pro/llm.asm) (MIT License) adapted to run on an **Intel Celeron N4120** (`SSE2 + SSSE3 + SSE4.1`, without `AVX2`, `FMA`, `F16C`, or `XSAVE`).
>
> **Not affiliated with, endorsed by, or maintained by the original author (`alesha-pro`).** This repo exists solely to learn from and experiment with pure x86-64 assembly inference and bare-metal OS engineering on older/low-power hardware.

---

## What Changed From Upstream (`alesha-pro/llm.asm`)

The upstream project requires `AVX2 + FMA + F16C + XSAVE` (Intel Haswell / AMD Excavator or newer). The Intel Celeron N4120 (Goldmont Plus) only supports up to **`SSE2 + SSSE3 + SSE4.1 + SSE4.2`**.

This port keeps **Phase 1 (`01-qwen3-inference`)** and **Phase 2 (`02-baremetal-os`)** with zero C, zero libc, and zero external runtime libraries, while porting all SIMD and FPU initialization code:

- **Boot & SMP (`02-baremetal-os/boot.asm`, `smp.asm`):** Checks CPUID leaf `1` for `SSE2 + SSSE3 + SSE4.1` instead of `AVX2 + FMA + F16C + XSAVE`, and initializes `CR0.MP` + `CR4.OSFXSR | CR4.OSXMMEXCPT` + `MXCSR` without `OSXSAVE` / `xgetbv` / `xsetbv`.
- **128-bit SSE2/SSSE3/SSE4.1 Kernels (`shared/math.asm`, `shared/matmul.asm`):**
  - Replaced all 256-bit `ymm` / VEX (`v*`) instructions and FMA (`vfmadd*` / `vfnmadd*`) with 128-bit legacy `xmm` SSE2/SSSE3/SSE4.1 sequences (`pabsb`, `psignb`, `pmaddubsw`, `pmaddwd`, `paddd`, `pmovsxbd`, `roundps`, `roundsd`, `blendvps`, `pmaxsb`).
  - Added software IEEE-754 `fp16 -> fp32` block-scale decoding so `.asmbin` v2 (`614 MiB`) models work without hardware `F16C` (`vcvtph2ps`), alongside v1 FP32-scale models.
- **Zero-AVX Cleanliness (`runtime.asm`, `kernel.asm`, `transformer.asm`, `syscalls.asm`, `main.asm`, `test_math.asm`):** Replaced every VEX scalar instruction (`vmovss`, `vaddsd`, `vxorps`, `vzeroupper`, etc.) so `objdump -d` contains **zero** AVX/FMA/F16C/XSAVE opcodes.
- **GitHub Actions CI (`.github/workflows/build-and-test.yml`):** Assembles everything in the cloud (`ubuntu-latest`), audits binaries with `objdump -d`, runs `scripts/test_math.py`, boots `build/asm-llm-os.elf` in QEMU with `-cpu qemu64,+ssse3,+sse4.1,+sse4.2,-avx,-avx2,-fma,-f16c`, and uploads ready-to-run artifacts.

---

## Downloading Prebuilt Binaries (Recommended for Low-RAM WSL2)

Every push triggers the **Build & Verify (SSE4.1 / No-AVX)** workflow on GitHub Actions and uploads **`baremetal-os-n4120-binaries`**:
- `asm-llm` — static Linux x86-64 CLI & chat binary (`FAST_Q8=1`)
- `test_math` — SIMD/math kernel test binary
- `asm-llm-os.elf` — bootable Multiboot 1 bare-metal kernel (~24 KB)

You can also trigger the workflow manually (**Actions → Build & Verify (SSE4.1 / No-AVX) → Run workflow** with `build_qwen_iso=true`) to export `Qwen/Qwen3-0.6B` on the GitHub runner and download **`baremetal-os-n4120-qwen3-iso`** (containing `models/qwen3-0.6b-q8_0.asmbin` and `build/asm-llm-os.iso`).

---

## How-To: Running on a Fresh Debian / Ubuntu WSL2 Instance

### 1. Prepare a Dedicated WSL2 Instance (Windows PowerShell)

1. *(Optional)* Configure your WSL2 memory limit in `%UserProfile%\.wslconfig` (`2GB` is sufficient to run `asm-llm` directly; `2560MB` is recommended if running QEMU inside WSL2):
   ```ini
   [wsl2]
   memory=2560MB
   ```
2. Shut down any active WSL2 instances to free RAM, then install or launch a dedicated distro:
   ```powershell
   wsl --shutdown
   wsl --install -d Debian
   ```
   *(If `Debian` is already in use, install another distro such as `Ubuntu-24.04`, or use `wsl --import <CustomName> <InstallDir> <rootfs.tar>`. To switch cleanly later, run `wsl --shutdown` followed by `wsl -d <DistroName>`.)*

### 2. Extract the Artifacts Into WSL2 Storage

Extracting onto the native WSL2 Linux filesystem (e.g. `~/qwen-os`) rather than `/mnt/c` avoids slow 9P I/O when loading the `614 MiB` model:

```bash
sudo apt update && sudo apt install -y unzip
mkdir -p ~/qwen-os && cd ~/qwen-os

# 1) Extract asm-llm, test_math, and asm-llm-os.elf
unzip /mnt/c/Users/<YourUsername>/Downloads/baremetal-os-n4120-binaries.zip

# 2) Extract models/qwen3-0.6b-q8_0.asmbin (omit the trailing path to also extract build/asm-llm-os.iso)
unzip /mnt/c/Users/<YourUsername>/Downloads/baremetal-os-n4120-qwen3-iso.zip models/qwen3-0.6b-q8_0.asmbin

chmod +x asm-llm test_math
```

### 3. Option A: Run `asm-llm` Directly in WSL2 (Fastest, Lowest RAM ~750 MiB)

Runs natively on your CPU with zero virtualization overhead:

```bash
cd ~/qwen-os

# Single-shot prompt
./asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 128 -t 3 -c 512

# Interactive multi-turn chat (preserves KV-cache across turns)
./asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 3 -c 512
```

*(Adjust `-t` to match your vCPU count. `-c 512` keeps the KV-cache arena at ~113 MiB; increase to `-c 1024` or `-c 2048` if you have >= 2.5 GiB WSL2 RAM.)*

### 4. Option B: Boot the Bare-Metal OS (`asm-llm-os.elf`) in QEMU KVM Inside WSL2

1. Install QEMU:
   ```bash
   sudo apt install -y qemu-system-x86
   ```
2. Boot the bare-metal kernel over COM1 serial (`-nographic`):
   ```bash
   cd ~/qwen-os
   qemu-system-x86_64 -enable-kvm -cpu host -m 1G -smp 3 \
     -kernel asm-llm-os.elf \
     -initrd models/qwen3-0.6b-q8_0.asmbin \
     -append 'ctx=512 max_tokens=128' \
     -nographic
   ```
   *(If `/dev/kvm` reports a permission error, add your user with `sudo usermod -aG kvm $USER` and reopen WSL, or run with `sudo`. Use `-m 1536M` or `-m 2G` if raising `ctx=` to `1024` or `2048`. If your host has WSLg enabled and you want the 80×25 VGA window, replace `-nographic` with `-vga std -serial stdio`.)*

3. Interactive commands at the `asm-llm>` prompt:
   - `/clear` — reset conversation KV-cache
   - `/think` / `/nothink` — toggle Qwen3 `<think>` reasoning mode
   - `/bench` — run the built-in benchmark prompt
   - `/halt` — clean ACPI shutdown (or press `Ctrl+A` then `X` in `-nographic` to exit QEMU)

### 5. Option C: Boot `asm-llm-os.iso` Directly on Windows (No WSL2 Needed)

Extract `build/asm-llm-os.iso` from `baremetal-os-n4120-qwen3-iso.zip` and attach it as an optical drive in **Oracle VirtualBox** (64-bit `Other/Unknown`, **0 GB hard disk**, `1536–2048 MB` RAM, `3–4` CPUs) or Windows QEMU (`-cdrom asm-llm-os.iso`).

---

## Building & Running Manually (WSL2 / Linux / QEMU)

Requirements (on a build host or dedicated >= 2 GiB WSL2 instance):

```bash
sudo apt install nasm binutils qemu-system-x86 python3 python3-numpy
```

Build and run the ISA audit + math tests:

```bash
make inference test-math os
make isa-check
python3 scripts/test_math.py build/test_math
```

Boot the bare-metal OS with QEMU (enforcing no AVX, or `-enable-kvm -cpu host` on an N4120):

```bash
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 3 \
  -kernel build/asm-llm-os.elf \
  -initrd models/qwen3-0.6b-q8_0.asmbin \
  -append 'ctx=1024 max_tokens=128' \
  -nographic
```

*(Tip: passing `ctx=512` or `ctx=1024` reduces KV-cache arena RAM usage if running inside a 2 GiB WSL2 instance.)*

---

## License

MIT License — see [LICENSE](LICENSE). Original work copyright (c) `alesha-pro` ([alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)).
