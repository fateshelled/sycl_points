#!/usr/bin/env bash
#
# detect_sycl_aot_targets.sh
# -----------------------------------------------------------------------------
# Detect the available SYCL devices on this machine and emit an explicit
# Ahead-Of-Time (AOT) compilation target specification suitable for passing
# to CMake.
#
# Usage:
#   ./detect_sycl_aot_targets.sh [--impl IntelDPCPP|AdaptiveCpp] [--print-cmake]
#
#   --impl <impl>   SYCL implementation. Default: $SYCL_IMPL or "IntelDPCPP".
#   --print-cmake   Also print ready-to-use CMake -D arguments.
#
# Examples:
#   ./detect_sycl_aot_targets.sh --impl IntelDPCPP --print-cmake
#       -> spir64_gen,nvidia_gpu_sm_120
#       -> -DSYCL_AOT_TARGETS="spir64_gen,nvidia_gpu_sm_120" -DSYCL_AOT_INTEL_GPU_DEVICE="12.70.4"
#   ./detect_sycl_aot_targets.sh --impl AdaptiveCpp --print-cmake
#       -> omp;generic;cuda:sm_120
#       -> -DACPP_TARGETS="omp;generic;cuda:sm_120"
#
# Notes:
#   * For Intel DPC++, output is a comma-separated list of -fsycl-targets triples.
#     For AdaptiveCpp, output is a semicolon-separated list of --acpp-targets.
#   * NVIDIA compute capability is read from `nvidia-smi` (falls back to a
#     generic nvptx64/cuda target if unavailable, with a warning).
#   * AdaptiveCpp does not support explicit AOT for Intel GPUs; 'generic' is
#     emitted instead when an Intel GPU is detected.
# -----------------------------------------------------------------------------

set -euo pipefail

IMPL="${SYCL_IMPL:-IntelDPCPP}"
PRINT_CMAKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --impl)
      if [[ $# -lt 2 ]]; then
        echo "error: --impl requires a value" >&2
        exit 1
      fi
      IMPL="$2"
      shift 2
      ;;
    --print-cmake)
      PRINT_CMAKE=1
      shift
      ;;
    --help|-h)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    IntelDPCPP|AdaptiveCpp)
      IMPL="$1"
      shift
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      exit 1
      ;;
  esac
done

if [[ "$IMPL" != "IntelDPCPP" && "$IMPL" != "AdaptiveCpp" ]]; then
  echo "error: unknown SYCL_IMPL '$IMPL' (expected IntelDPCPP or AdaptiveCpp)" >&2
  exit 1
fi

# ---- gather device list -------------------------------------------------------
has_nvidia=0
has_intel_gpu=0
has_amd=0
has_cpu=0
intel_gpu_lines=""
intel_gpu_device=""

parse_sycl_ls() {
  local device_lines="$1"
  local line header backend devtype lower before_bracket
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    if [[ "$line" =~ ^\[([^]:]+):([^]]+)\] ]]; then
      backend="${BASH_REMATCH[1]}"
      devtype="${BASH_REMATCH[2]}"
    else
      continue
    fi
    lower="$(echo "$line" | tr '[:upper:]' '[:lower:]')"
    backend="$(echo "$backend" | tr '[:upper:]' '[:lower:]')"
    devtype="$(echo "$devtype" | tr '[:upper:]' '[:lower:]')"

    case "$backend" in
      *cuda*) has_nvidia=1 ;;
      *hip*)  has_amd=1 ;;
      host)   has_cpu=1 ;;
    esac

    if [[ "$devtype" == "cpu" ]]; then
      has_cpu=1
    elif [[ "$devtype" == "gpu" && "$lower" == *intel* ]]; then
      has_intel_gpu=1
      intel_gpu_lines+="$line"$'\n'
      if [[ -z "$intel_gpu_device" ]]; then
        # Extract IP version before the trailing bracket metadata, e.g.
        # "Intel(R) Graphics 12.70.4 [1.17.39395+14]" -> "12.70.4"
        before_bracket="${line%\[*}"
        if [[ "$before_bracket" =~ Intel\(R\)[^,[]*[[:space:]]([0-9]+\.[0-9]+\.[0-9]+) ]]; then
          intel_gpu_device="${BASH_REMATCH[1]}"
        elif [[ "$before_bracket" =~ Graphics[[:space:]]([0-9]+\.[0-9]+\.[0-9]+) ]]; then
          intel_gpu_device="${BASH_REMATCH[1]}"
        elif [[ "$before_bracket" =~ ([0-9]+\.[0-9]+\.[0-9]+) ]]; then
          intel_gpu_device="${BASH_REMATCH[1]}"
        fi
      fi
    fi
  done <<< "$device_lines"
}

parse_acpp_info() {
  local info_lines="$1"
  local current_backend=""
  local line lower
  while IFS= read -r line; do
    lower="$(echo "$line" | tr '[:upper:]' '[:lower:]')"
    if [[ "$lower" == *"loaded backend"* ]]; then
      if [[ "$lower" == *"cuda"* ]]; then
        current_backend="cuda"
      elif [[ "$lower" == *"hip"* ]]; then
        current_backend="hip"
      elif [[ "$lower" == *"openmp"* ]]; then
        current_backend="openmp"
      elif [[ "$lower" == *"level zero"* ]]; then
        current_backend="level_zero"
      elif [[ "$lower" == *"opencl"* ]]; then
        current_backend="opencl"
      else
        current_backend=""
      fi
      continue
    fi
    if [[ "$lower" == *"found device:"* ]]; then
      case "$current_backend" in
        cuda)   has_nvidia=1 ;;
        hip)    has_amd=1 ;;
        openmp) has_cpu=1 ;;
        level_zero|opencl)
          if [[ "$lower" == *"cpu"* ]]; then
            has_cpu=1
          elif [[ "$lower" == *"intel"* ]]; then
            has_intel_gpu=1
            intel_gpu_lines+="$line"$'\n'
          fi
          ;;
      esac
    fi
  done <<< "$info_lines"
}

if [[ "$IMPL" == "AdaptiveCpp" ]] && command -v acpp-info >/dev/null 2>&1; then
  parse_acpp_info "$(acpp-info 2>/dev/null || true)"
elif command -v sycl-ls >/dev/null 2>&1; then
  parse_sycl_ls "$(sycl-ls 2>/dev/null || true)"
else
  if [[ "$IMPL" == "AdaptiveCpp" ]]; then
    echo "error: neither acpp-info nor sycl-ls found in PATH." >&2
  else
    echo "error: sycl-ls not found in PATH. Source the SYCL toolchain (e.g. setvars.sh) first." >&2
  fi
  exit 1
fi

# ---- NVIDIA compute capability ------------------------------------------------
nvidia_sm=""
if [[ "$has_nvidia" -eq 1 ]]; then
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' \r' || true)"
  if [[ "$cc" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
    maj="${BASH_REMATCH[1]}"
    min="${BASH_REMATCH[2]}"
    # strip leading zero on minor (e.g. 12.0 -> sm_120, 9.0 -> sm_90)
    min="$((10#$min))"
    nvidia_sm="sm_${maj}${min}"
  else
    echo "warning: could not read NVIDIA compute capability (nvidia-smi); using generic target." >&2
  fi
fi

# ---- Intel GPU arch (fallback when IP version is unavailable) -----------------
intel_arch=""
if [[ "$has_intel_gpu" -eq 1 && -z "$intel_gpu_device" ]]; then
  gpu_name="$(echo "$intel_gpu_lines" | tr '[:upper:]' '[:lower:]')"
  case "$gpu_name" in
    *battlemage*|*b580*|*b570*) intel_arch="bmg" ;;
    *arc*|*alchemist*|*a3*|*a5*|*a7*) intel_arch="dg2" ;;
    *ponte*vecchio*|*max*)        intel_arch="pvc" ;;
    *tiger*lake*|*tgllp*)         intel_arch="tgllp" ;;
    *ice*lake*|*icllp*)           intel_arch="icllp" ;;
    *skylake*|*skl*)              intel_arch="skl" ;;
  esac
fi

# ---- AMD gfx (best-effort via rocminfo) --------------------------------------
amd_gfx=""
if [[ "$has_amd" -eq 1 ]]; then
  amd_gfx="$(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9a-f]+' || true)"
fi

# ---- build target list --------------------------------------------------------
targets=()
extra_cmake_args=""

if [[ "$IMPL" == "IntelDPCPP" ]]; then
  [[ "$has_cpu" -eq 1 ]] && targets+=("spir64_x86_64")
  if [[ "$has_intel_gpu" -eq 1 ]]; then
    if [[ -n "$intel_gpu_device" ]]; then
      targets+=("spir64_gen")
      extra_cmake_args=" -DSYCL_AOT_INTEL_GPU_DEVICE=\"${intel_gpu_device}\""
    elif [[ -n "$intel_arch" ]]; then
      targets+=("intel_gpu_${intel_arch}")
    else
      targets+=("spir64_gen")
      echo "warning: Intel GPU arch not mapped; pass -DSYCL_AOT_INTEL_GPU_DEVICE=<id> (or *) for AOT." >&2
    fi
  fi
  if [[ "$has_nvidia" -eq 1 ]]; then
    if [[ -n "$nvidia_sm" ]]; then
      targets+=("nvidia_gpu_${nvidia_sm}")
    else
      targets+=("nvptx64-nvidia-cuda")
    fi
  fi
  if [[ "$has_amd" -eq 1 ]]; then
    if [[ -n "$amd_gfx" ]]; then
      targets+=("amd_gpu_${amd_gfx}")
    else
      targets+=("amdgcn-amd-amdhsa")
    fi
  fi
  IFS=','; TARGET_LIST="${targets[*]}"; IFS=$' \t\n'
  CMAKE_VAR="SYCL_AOT_TARGETS"
else # AdaptiveCpp
  [[ "$has_cpu" -eq 1 ]] && targets+=("omp")
  if [[ "$has_intel_gpu" -eq 1 ]]; then
    targets+=("generic")
    echo "note: AdaptiveCpp does not support explicit AOT for Intel GPU; including 'generic' target." >&2
  fi
  if [[ "$has_nvidia" -eq 1 ]]; then
    if [[ -n "$nvidia_sm" ]]; then
      targets+=("cuda:${nvidia_sm}")
    else
      targets+=("cuda")
      echo "warning: NVIDIA compute capability unknown; 'cuda' without sm may not AOT." >&2
    fi
  fi
  if [[ "$has_amd" -eq 1 ]]; then
    if [[ -n "$amd_gfx" ]]; then
      targets+=("hip:${amd_gfx}")
    else
      targets+=("hip")
    fi
  fi
  IFS=';'; TARGET_LIST="${targets[*]}"; IFS=$' \t\n'
  CMAKE_VAR="ACPP_TARGETS"
fi

if [[ -z "${TARGET_LIST:-}" ]]; then
  echo "error: no SYCL devices detected." >&2
  exit 1
fi

echo "$TARGET_LIST"

if [[ "$PRINT_CMAKE" -eq 1 ]]; then
  echo "-D${CMAKE_VAR}=\"${TARGET_LIST}\"${extra_cmake_args}"
fi
