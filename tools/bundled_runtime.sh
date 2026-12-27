# Select the Tensile directories independently. Packages can contain a mix of
# newer architecture subdirectories and older top-level database shards.
use_bundled_runtime() {
  local lib=$1 arch=$2 dir
  local rocblas_db="$lib/rocblas/library" hipblaslt_db="$lib/hipblaslt/library"
  [[ $arch =~ ^gfx[[:alnum:]]+(:[[:alnum:]_]+[+-])*$ ]] || {
    echo 'Invalid bundled GPU_ARCH' >&2; return 1
  }
  [[ ! -d "$rocblas_db/$arch" ]] || rocblas_db="$rocblas_db/$arch"
  [[ ! -d "$hipblaslt_db/$arch" ]] || hipblaslt_db="$hipblaslt_db/$arch"
  for dir in "$rocblas_db" "$hipblaslt_db"; do
    [[ -d "$dir" ]] || { echo "Missing bundled kernel database: $dir" >&2; return 1; }
  done
  export ROCBLAS_TENSILE_LIBPATH="$rocblas_db" HIPBLASLT_TENSILE_LIBPATH="$hipblaslt_db"
  export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}
