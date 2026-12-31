#!/usr/bin/env sh
set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
verify_core=no
verify_reference=no
verify_benchmark=no
install_cuda=no
check_metal=no
check_sme=no
init_submodules=yes

usage() {
    cat <<'EOF'
Usage: scripts/install-dependencies.sh [options]

Install the packages needed to build and test blas-rust on Linux or macOS.

Options:
  --verify              Run the default locked Rust test suite after setup.
  --verify-reference    Run the vendored Reference-LAPACK test suite.
  --verify-benchmark    Run the smoke benchmark validation (builds providers).
  --cuda                Install the Ubuntu CUDA toolkit package and validate
                        NVIDIA driver/toolkit availability.
  --metal               Check macOS Xcode/SDK requirements for the Metal backend.
  --sme                 Check Apple Silicon/Xcode requirements for SME/SME2.
  --no-submodules       Do not initialize the three vendored submodules.
  -h, --help            Show this help.

The CUDA backend's Cargo feature is configured for CUDA 13 bindings. The
Ubuntu package may provide an older toolkit; actual CUDA 13 use requires an
NVIDIA CUDA 13 toolkit and a compatible driver installed by NVIDIA's installer
or a CUDA 13 package repository.

Metal and SME2 require macOS Apple Silicon, Xcode, and the macOS SDK. SME2
requires M4-class hardware. A Linux installer cannot provision those.
EOF
}

for argument do
    case "$argument" in
        --verify) verify_core=yes ;;
        --verify-reference) verify_reference=yes ;;
        --verify-benchmark) verify_benchmark=yes ;;
        --cuda) install_cuda=yes ;;
        --metal) check_metal=yes ;;
        --sme) check_sme=yes ;;
        --no-submodules) init_submodules=no ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$argument" >&2; usage >&2; exit 2 ;;
    esac
done

os=$(uname -s)
arch=$(uname -m)

if test "$os" = Linux; then
    if ! command -v apt-get >/dev/null 2>&1; then
        printf '%s\n' 'This Linux installer supports apt-based distributions only.' >&2
        exit 1
    fi
    if test "$(id -u)" -ne 0 && ! command -v sudo >/dev/null 2>&1; then
        printf '%s\n' 'Run as root or install sudo before using this script.' >&2
        exit 1
    fi
    sudo_cmd=
    if test "$(id -u)" -ne 0; then
        sudo_cmd=sudo
    fi
    $sudo_cmd apt-get update
    $sudo_cmd apt-get install -y \
        build-essential clang gfortran git curl ca-certificates make tar \
        python3

    if test "$install_cuda" = yes; then
        printf '%s\n' 'Installing Ubuntu nvidia-cuda-toolkit. This may not be CUDA 13.'
        $sudo_cmd apt-get install -y nvidia-cuda-toolkit
    fi
elif test "$os" = Darwin; then
    if ! command -v xcode-select >/dev/null 2>&1; then
        printf '%s\n' 'Xcode command-line tools are required.' >&2
        exit 1
    fi
    if ! xcode-select -p >/dev/null 2>&1; then
        printf '%s\n' 'Run: xcode-select --install' >&2
        exit 1
    fi
    if command -v brew >/dev/null 2>&1; then
        brew install gcc git python3
    else
        printf '%s\n' 'Homebrew is not installed; GNU Fortran and Python 3 are optional.'
        printf '%s\n' 'Install Homebrew, then run: brew install gcc git python3'
    fi
else
    printf 'Unsupported operating system: %s\n' "$os" >&2
    exit 1
fi

if ! command -v cargo >/dev/null 2>&1; then
    if ! command -v curl >/dev/null 2>&1; then
        printf '%s\n' 'curl is required to install Rust.' >&2
        exit 1
    fi
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    . "$HOME/.cargo/env"
fi
rustup toolchain install stable
rustup default stable

if test "$init_submodules" = yes; then
    git -C "$repo" submodule update --init \
        vendor/reference-lapack vendor/openblas vendor/blis
fi

if test "$install_cuda" = yes; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        printf '%s\n' 'NVIDIA driver/nvidia-smi not found. Install a compatible NVIDIA driver.' >&2
        exit 1
    fi
    if ! command -v nvcc >/dev/null 2>&1; then
        printf '%s\n' 'nvcc not found. Install CUDA 13 toolkit or set CUDA_HOME/PATH.' >&2
        exit 1
    fi
    cuda_version=$(nvcc --version | sed -n 's/.*release \([^,]*\).*/\1/p')
    printf 'Detected CUDA toolkit: %s\n' "${cuda_version:-unknown}"
    if test "${cuda_version:-}" != 13.0 && test "${cuda_version:-}" != 13.1; then
        printf '%s\n' 'WARNING: Cargo uses cuda-13000 bindings; install CUDA 13 for full compatibility.'
    fi
fi

if test "$check_metal" = yes; then
    if test "$os" != Darwin; then
        printf '%s\n' 'Metal requires macOS Apple Silicon and Xcode.' >&2
        exit 1
    fi
    if test "$arch" != arm64; then
        printf '%s\n' 'The native Metal backend build targets Apple Silicon.' >&2
        exit 1
    fi
    xcodebuild -version >/dev/null 2>&1 || {
        printf '%s\n' 'Xcode is required; install it from the Mac App Store.' >&2
        exit 1
    }
    xcrun --sdk macosx --show-sdk-path >/dev/null
    printf '%s\n' 'Metal requirements detected.'
fi

if test "$check_sme" = yes; then
    if test "$os" != Darwin || test "$arch" != arm64; then
        printf '%s\n' 'SME/SME2 requires macOS Apple Silicon; SME2 requires M4-class hardware.' >&2
        exit 1
    fi
    xcodebuild -version >/dev/null 2>&1 || {
        printf '%s\n' 'Xcode is required; install it from the Mac App Store.' >&2
        exit 1
    }
    xcrun --sdk macosx --show-sdk-path >/dev/null
    printf '%s\n' 'SME/SME2 build requirements detected; hardware SME2 support is runtime-checked.'
fi

cd "$repo"
if test "$verify_core" = yes; then
    cargo test --locked
fi
if test "$verify_reference" = yes; then
    cargo test --locked --release --features reference-lapack
fi
if test "$verify_benchmark" = yes; then
    scripts/benchmark --suite core --tier smoke --validate-only \
        --provider openblas --provider portable --provider blis --provider faer
fi

printf '%s\n' 'Dependency setup complete.'
printf '%s\n' 'Core test: cargo test --locked'
printf '%s\n' 'Reference-LAPACK test: cargo test --locked --release --features reference-lapack'
printf '%s\n' 'x86/threaded test: cargo test --locked --features x86,threading --test x86 --test threaded_gemm'
printf '%s\n' 'CUDA no-GPU fallback: CUDA_VISIBLE_DEVICES=-1 cargo test --locked --release --features cuda --test cuda'
