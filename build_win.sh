#!/usr/bin/env bash
# Windows (TheRock) 编译入口：与 Linux build.sh 并列，产物输出到 build/。
#
# 用法:
#   bash build_win.sh            # 全部产物：引擎、benchmark、API、启动器
#   bash build_win.sh qwen4-api  # 35B GGUF API and model-provided chat template
#   bash build_win.sh bench      # 性能测试工具 → build/qwenox-bench.exe
#   bash build_win.sh api        # OpenAI HTTP 前端 → build/qwenox-win.exe
#   bash build_win.sh launcher   # 免脚本启动器 → ./start_win.exe（双击即用，托盘程序）
#   bash build_win.sh web-launcher # 网页方案管理 → ./launcher_settings.exe
#   bash build_win.sh eng-cli    # 引擎协议诊断客户端 → build/eng-cli-win.exe
#   bash build_win.sh test       # 编 build/ktest-win.exe 并运行 kernel 单测
#   bash build_win.sh webp-test  # CPU WebP/工具图片回归（测试需要 Pillow）
#   bash build_win.sh qwen27-test # Qwen27 HGN 格式单测（不加载模型）
#   TOK_DIR=... bash build_win.sh snap-cuts-test # 检查点切分新旧等价测试
#   TOK_DIR=... bash build_win.sh literal-test # 控制 token 原文/图像占位符编码回归
#   QWENOX_ENGINE_OUT=build/qwenox-engine-candidate.exe bash build_win.sh engine
#   QWENOX_API_OUT=build/qwenox-api-candidate.exe bash build_win.sh api
#                                # 独立候选产物；GDEC_*_OUT 旧名兼容，目录须已存在
#
# 前置：TheRock 多架构包（默认 C:\therock-dist-windows-multiarch-10.0.0\...，
# 可用 THEROCK=/path 覆盖）；GPU_ARCH 默认 gfx1151。
# API 另需 Python 3.12+、CMake、Ninja；首次构建下载校验固定版本 WebP 源码。
#
# 脚本同时准备好运行环境（只需做一次，之后重复运行为幂等跳过）：
# - winlibs 暂存：hipcc 的 -l<name> 解析找 <name>.lib；TheRock 的 hipBLASLt
#   只有 libhipblaslt.dll.a —— 改名暂存一份（lld-link 直接吃 .dll.a 内容）。
# - 运行依赖 DLL 复制到 exe 旁（屏蔽 System32 里 HIP SDK 7.2 的旧 DLL）;
#   origami.dll 是 libhipblaslt.dll 的静态依赖（lld 的 "?" 报错不点名它）。
# - rocBLAS/hipBLASLt kernel db junction：rocBLAS 按 <exe目录>/rocblas/library
#   找 db（缺主索引 TensileLibrary.dat 时回退扫描 gfx1151/ 分片目录，目录必须
#   能枚举），TheRock 的 db 实际在 bin/rocblas/library —— mklink /J 免管理员。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
TR="${THEROCK:-/c/therock-dist-windows-multiarch-10.0.0/therock-dist-windows-multiarch-10.0.0}"
HIPCC="$TR/bin/hipcc.exe"
# hipcc 会读 HIP_PATH 定位 clang（实测指向坏路径直接编译失败；指向 HIP SDK 7.2
# 时靠布局差异侥幸回退自定位，不该依赖）。强制 HIP_PATH 指向 TheRock，屏蔽机器
# 上其他 HIP/ROCm 安装（SDK 6.4/7.1/7.2 会设 HIP_PATH/HIP_PATH_64/HIP_PATH_72）。
# ROCM_PATH 则必须不设：clang 看到它会去 $ROCM_PATH/amdgcn/bitcode 找设备库，
# 而 TheRock 的设备库在 lib/llvm/amdgcn/bitcode，靠 clang 自定位才找得到。
TR_WIN="$(cygpath -w "$TR")"
export HIP_PATH="$TR_WIN"
unset ROCM_PATH HIP_PATH_64 HIP_PATH_71 HIP_PATH_72
GPU_ARCH="${GPU_ARCH:-gfx1151}"
TARGET="${1:-all}"
[[ "$TARGET" == all || "$TARGET" == engine || "$TARGET" == bench || "$TARGET" == api || "$TARGET" == qwen4-api || "$TARGET" == launcher || "$TARGET" == web-launcher || "$TARGET" == eng-cli || "$TARGET" == test || "$TARGET" == v2-test || "$TARGET" == v006-test || "$TARGET" == webp-test || "$TARGET" == qwen27-test || "$TARGET" == snap-cuts-test || "$TARGET" == literal-test ]] || { sed -n '2,12p' "$0" >&2; exit 2; }

# Host-only targets still use TheRock clang, but need neither HIP nor GPU
# runtime/database staging. Preserve the existing GPU toolchain for other targets.
NEED_HIP=1
[[ "$TARGET" == api || "$TARGET" == qwen4-api || "$TARGET" == launcher || "$TARGET" == web-launcher || "$TARGET" == eng-cli || "$TARGET" == webp-test || "$TARGET" == qwen27-test || "$TARGET" == snap-cuts-test || "$TARGET" == literal-test ]] && NEED_HIP=0
[[ "$NEED_HIP" == 0 || -x "$HIPCC" ]] || { echo "找不到 TheRock hipcc: $HIPCC（设 THEROCK=...）" >&2; exit 1; }
mkdir -p build
for d in msvcp140.dll vcruntime140.dll vcruntime140_1.dll; do
  [[ -f "build/$d" ]] || cp "/c/windows/System32/$d" build/
done

if [[ "$NEED_HIP" == 1 ]]; then
mkdir -p build build/winlibs
[[ -f build/winlibs/rocblas.lib ]]   || cp "$TR/lib/rocblas.lib" build/winlibs/
[[ -f build/winlibs/amdhip64.lib ]]  || cp "$TR/lib/amdhip64.lib" build/winlibs/
[[ -f build/winlibs/hipblaslt.lib ]] || cp "$TR/lib/libhipblaslt.dll.a" build/winlibs/hipblaslt.lib

for d in amdhip64_7.dll rocm_kpack.dll amd_comgr.dll rocblas.dll libhipblaslt.dll origami.dll; do
  [[ -f "build/$d" ]] || cp "$TR/bin/$d" build/
done

# kernel db 拷真身而非 junction：rocBLAS 按 <exe目录>/rocblas/library 找 db
# （缺主索引 TensileLibrary.dat 时回退枚举 gfx<arch>/ 分片目录，目录必须能
# 枚举）。只拷本机架构分片（rocblas 17M + hipblaslt 13M；全架构是 703M+530M）。
# 拷完 build/ 即自包含：目标机器无需安装 TheRock/ROCm 运行库，拷走即用。
for d in rocblas hipblaslt; do
  [[ ! -L "build/$d" ]] || rm "build/$d"  # 旧版 junction：删链接换真身
  if [[ ! -d "build/$d/library/$GPU_ARCH" ]]; then
    mkdir -p "build/$d/library"
    cp -r "$TR/bin/$d/library/$GPU_ARCH" "build/$d/library/" \
      || { echo "kernel db 拷贝失败：$TR/bin/$d/library/$GPU_ARCH" >&2; exit 1; }
    echo "[db] build/$d/library/$GPU_ARCH 已拷贝"
  fi
done
# rocBLAS 顶层另有按 arch 命名的 fallback 分片（KB 级），一并带上
for f in "$TR/bin/rocblas/library/"*"$GPU_ARCH"*; do
  [[ -f "$f" ]] || continue
  b="$(basename "$f")"
  [[ -f "build/rocblas/library/$b" ]] || cp "$f" build/rocblas/library/
done
fi

# _CRT_NONSTDC_NO_DEPRECATE：屏蔽 MSVC 头文件对 strdup 等 POSIX 名的
# deprecated 标记（_CRT_NONSTDC_DEPRECATE → __declspec(deprecated)）。
FLAGS=(-O3 -std=c++17 --offload-arch="$GPU_ARCH" -D_CRT_SECURE_NO_WARNINGS
       -D_CRT_NONSTDC_NO_DEPRECATE
       -I"$TR/include" -Lbuild/winlibs -lrocblas -lhipblaslt)

build_engine() {
    local out="${QWENOX_ENGINE_OUT:-${GDEC_ENGINE_OUT:-build/qwenox-engine-win.exe}}"
    echo "[编译] $out"
    # 先编到临时文件再原子替换，编译失败保留上次成功的二进制（对齐 Linux build.sh）
    "$HIPCC" "${FLAGS[@]}" src/gpu/qwenox.cpp -o "$out.tmp" \
      && mv -f "$out.tmp" "$out"
}

build_bench() {
    local objdir=build/.bench-obj
    local cxx="$TR/lib/llvm/bin/clang++.exe"
    mkdir -p "$objdir"
    "$cxx" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE \
      -Isrc/api -Ithird_party -Ithird_party/miniz \
      -c src/api/tokenizer.cpp -o "$objdir/tokenizer.obj" || return 1
    echo "[编译] build/qwenox-bench.exe"
    "$HIPCC" "${FLAGS[@]}" -std=c++17 -Ithird_party src/gpu/bench_main.cpp \
      -Xlinker "$objdir/tokenizer.obj" \
      -o build/qwenox-bench.exe.tmp \
      && mv -f build/qwenox-bench.exe.tmp build/qwenox-bench.exe
}

build_api() {
    local out="${QWENOX_API_OUT:-${GDEC_API_OUT:-build/qwenox-win.exe}}"
    local extra=()
    if [[ "${1:-}" == qwen4 ]]; then
        out="${QWENOX_QWEN4_API_OUT:-build/qwenox-api-35b-win.exe}"
        mkdir -p "$(dirname "$out")"
        extra=(-DQWENOX_QWEN4_API -Ithird_party/llama/common src/api/jinja_template.cpp
               third_party/llama/common/unicode.cpp third_party/llama/common/jinja/{lexer,parser,runtime,string,value}.cpp)
    fi
    # OpenAI HTTP 前端：纯主机 C++，用 TheRock 自带 clang++（不拖 HIP 依赖）。
    # PNG/JPEG 使用 stb_image，WebP 使用固定版本静态解码库；均无新增 DLL。
    CXX="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$CXX" ]] || { echo "找不到 TheRock clang++: $CXX" >&2; exit 1; }
    build_webp
    echo "[编译] $out"
    "$CXX" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Isrc/api -Ithird_party -I"$TR/include" "${WEBP_FLAGS[@]}" "${extra[@]}" \
      src/api/http.cpp src/api/engine_client.cpp src/api/tokenizer.cpp \
      src/api/chat_template.cpp src/api/json_py.cpp src/api/toolparse.cpp \
      src/api/vision.cpp src/api/reqstat.cpp src/api/reqstat_read.cpp \
      src/api/snap_cuts.cpp src/api/main.cpp -lws2_32 -o "$out.tmp" \
      && mv -f "$out.tmp" "$out"
}

build_webp() {
    python tools/build_webp_win.py --cc "$(cygpath -w "$TR/lib/llvm/bin/clang.exe")"
    WEBP_FLAGS=(-Ibuild/deps/libwebp-1.6.0/src build/deps/libwebp-1.6.0-build/webpdecoder.lib)
}

build_launcher() {
    # 免脚本启动器：原生 Win32，双击即用（不需要 Git Bash / PowerShell）。
    CXX="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$CXX" ]] || { echo "找不到 TheRock clang++: $CXX" >&2; exit 1; }
    # GUI 子系统（托盘程序，双击不出控制台）；入口仍是 main()。
    # 链接器/llvm-rc 选项用 - 前缀：Git Bash 会把 / 开头的参数当路径改写。
    RES=()
    if "$CXX" -dumpmachine | grep -q msvc; then
      GUI_LDFLAGS=(-Xlinker -subsystem:windows -Xlinker -entry:mainCRTStartup)
      # exe 文件图标（可选）：TheRock 带 llvm-rc 就编进去；没有也不影响托盘图标。
      RC="$TR/lib/llvm/bin/llvm-rc.exe"
      if [[ -x "$RC" ]] && "$RC" -no-preprocess -fo build/launch_win.res src/launch_win.rc; then
        RES=(build/launch_win.res)
      elif command -v rc.exe >/dev/null 2>&1 && rc.exe -nologo -I src -fo build/launch_win.res src/launch_win.rc; then
        # TheRock bundles without llvm-rc can use the Windows SDK from vcvars.
        RES=(build/launch_win.res)
      else
        echo "提示：llvm-rc 不可用，start_win.exe 文件不带图标（托盘图标不受影响）" >&2
      fi
    else
      GUI_LDFLAGS=(-mwindows)
    fi
    echo "[编译] start_win.exe"
    LAUNCH_SRC=(-O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS src/launch_win.cpp
                -lws2_32 -lshell32 -luser32 -ladvapi32 "${GUI_LDFLAGS[@]}" -o start_win.exe)
    if ! "$CXX" "${LAUNCH_SRC[@]}" ${RES[@]+"${RES[@]}"}; then
      [[ ${#RES[@]} -gt 0 ]] || exit 1
      echo "提示：带图标资源链接失败，改为不带文件图标重试" >&2
      "$CXX" "${LAUNCH_SRC[@]}"
    fi
}

build_web_launcher() {
    CXX="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$CXX" ]] || { echo "找不到 TheRock clang++: $CXX" >&2; exit 1; }
    "$CXX" -O2 -std=c++17 tools/gen_static_inc.cpp -o build/gen_static_inc.exe
    ./build/gen_static_inc.exe src/launcher_static src/launcher_static_gen.inc
    "$CXX" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Ithird_party \
      tools/launcher_memory_probe.cpp -ladvapi32 -o build/qwenox-memory-probe.exe
    local gui=(-mwindows) res=()
    if "$CXX" -dumpmachine | grep -q msvc; then
        gui=(-Xlinker -subsystem:windows -Xlinker -entry:mainCRTStartup)
        local rc="$TR/lib/llvm/bin/llvm-rc.exe"
        if [[ -x "$rc" ]] && "$rc" -no-preprocess -fo build/launcher_settings.res src/launcher_settings.rc; then
            res=(build/launcher_settings.res)
        elif command -v rc.exe >/dev/null 2>&1 && rc.exe -nologo -I src -fo build/launcher_settings.res src/launcher_settings.rc; then
            res=(build/launcher_settings.res)
        fi
    fi
    "$CXX" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Ithird_party \
      src/launcher_settings.cpp src/api/http.cpp src/api/json_py.cpp \
      -lws2_32 -luser32 -lshell32 -ladvapi32 -lgdi32 "${gui[@]}" ${res[@]+"${res[@]}"} -o launcher_settings.exe
}

build_eng_cli() {
    CXX="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$CXX" ]] || { echo "找不到 TheRock clang++: $CXX" >&2; exit 1; }
    echo "[编译] build/eng-cli-win.exe"
    "$CXX" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Isrc/api -Ithird_party \
      src/api/engine_client.cpp src/api/tokenizer.cpp src/api/eng_cli.cpp \
      -lws2_32 -o build/eng-cli-win.exe
}

build_test() {
    python tools/ple_table_test.py --cxx "$TR/lib/llvm/bin/clang++.exe"
    python tools/kv_admission_test.py --cxx "$TR/lib/llvm/bin/clang++.exe"
    python tools/kv_page_test.py --cxx "$TR/lib/llvm/bin/clang++.exe"
    python tools/kvsnap_writer_test.py --cxx "$TR/lib/llvm/bin/clang++.exe"
    echo "[编译] build/ktest-win.exe"
    "$HIPCC" "${FLAGS[@]}" -I src/gpu tools/ktest.cu -o build/ktest-win.exe
    echo "[运行] ktest-win（预期末尾 ALL PASS）"
    (cd build && HIP_PATH="$TR_WIN" ROCM_PATH="$TR_WIN" ./ktest-win.exe)
}

case "$TARGET" in
  literal-test)
    : "${TOK_DIR:?Set TOK_DIR to the model tokenizer directory}"
    build_webp
    "$TR/lib/llvm/bin/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS \
      -Isrc/api -Ithird_party "${WEBP_FLAGS[@]}" \
      src/api/tokenizer.cpp src/api/chat_template.cpp src/api/json_py.cpp \
      src/api/vision.cpp tools/api_literal_test.cpp -o build/api-literal-test.exe
    build/api-literal-test.exe "$TOK_DIR" "${LITERAL_ROUNDS:-3000}"
    ;;
  snap-cuts-test)
    : "${TOK_DIR:?Set TOK_DIR to the model tokenizer directory}"
    build_webp
    "$TR/lib/llvm/bin/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS \
      -Isrc/api -Ithird_party "${WEBP_FLAGS[@]}" \
      src/api/snap_cuts.cpp src/api/snap_cuts_test.cpp src/api/chat_template.cpp \
      src/api/tokenizer.cpp src/api/json_py.cpp src/api/vision.cpp \
      -o build/snap-cuts-test.exe
    build/snap-cuts-test.exe "$TOK_DIR" "${SNAP_CUTS_ROUNDS:-2000}"
    ;;
  qwen27-test)
    "$TR/lib/llvm/bin/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS tools/qwen27_format_test.cpp -o build/qwen27-format-test.exe
    build/qwen27-format-test.exe
    ;;
  webp-test)
    build_webp
    "$TR/lib/llvm/bin/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS \
      -Isrc/api -Ithird_party "${WEBP_FLAGS[@]}" \
      src/api/http.cpp src/api/engine_client.cpp src/api/tokenizer.cpp \
      src/api/chat_template.cpp src/api/json_py.cpp src/api/toolparse.cpp \
      src/api/vision.cpp src/api/reqstat.cpp src/api/reqstat_read.cpp \
      src/api/snap_cuts.cpp tools/webp_api_test.cpp -lws2_32 -o build/webp-api-test.exe
    python tools/webp_api_test.py --test-bin build/webp-api-test.exe
    ;;
  v006-test)
    # Pass the existing tokenizer directory; tests never download weights.
    : "${TOK_DIR:?Set TOK_DIR to the model tokenizer directory}"
    build_webp
    "$TR/lib/llvm/bin/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS \
      -Isrc/api -Ithird_party -I"$TR/include" "${WEBP_FLAGS[@]}" \
      src/api/http.cpp src/api/engine_client.cpp src/api/tokenizer.cpp \
      src/api/chat_template.cpp src/api/json_py.cpp src/api/toolparse.cpp \
      src/api/vision.cpp src/api/reqstat.cpp src/api/reqstat_read.cpp \
      src/api/snap_cuts.cpp tools/v006_api_test.cpp -lws2_32 -o build/v006-api-test.exe
    build/v006-api-test.exe "$TOK_DIR"
    "$HIPCC" "${FLAGS[@]}" -Isrc/gpu tools/v006_gpu_test.cu -o build/v006-gpu-test.exe
    build/v006-gpu-test.exe
    ;;

  v2-test)
    "$TR/lib/llvm/bin/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS tools/hgn_v2_test.cpp -o build/hgn-v2-test.exe
    build/hgn-v2-test.exe
    "$HIPCC" -O2 -std=c++17 --offload-arch="$GPU_ARCH" tools/hgn_v2_gpu_test.cpp -o build/hgn-v2-gpu-test.exe
    build/hgn-v2-gpu-test.exe
    "$HIPCC" -O3 -std=c++17 --offload-arch="$GPU_ARCH" tools/hgn_v2_moe_test.cpp -o build/hgn-v2-moe-test.exe
    build/hgn-v2-moe-test.exe
    "$HIPCC" -O3 -std=c++17 --offload-arch="$GPU_ARCH" tools/hgn_v2_upstream_test.cpp -o build/hgn-v2-upstream-test.exe
    build/hgn-v2-upstream-test.exe
    ;;

  all)
    build_engine
    build_bench
    build_api
    build_launcher
    build_web_launcher
    ;;
  engine) build_engine ;;
  bench) build_bench ;;
  api) build_api ;;
  qwen4-api) build_api qwen4 ;;
  launcher) build_launcher ;;
  web-launcher) build_web_launcher ;;
  eng-cli) build_eng_cli ;;
  test) build_test ;;
esac
echo '[完成] 编译输出位于 build/；启动服务用 ./start_win.exe（或 bash start_win.sh）'
