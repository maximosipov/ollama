# Building on a 2019 MacBook Pro / AMD Radeon Pro 5500M (4GB)

This branch adds Vulkan/MoltenVK correctness and usability fixes for running
ollama's GPU-accelerated Vulkan runner on an Intel Mac with a discrete AMD GPU
(this hardware has no CUDA/ROCm and Metal is broken for this GPU class — see
below), plus two desktop UI features:

- **Vulkan-relative device index fix** — ollama's own device filtering passed a
  CPU-inclusive global index where ggml's discovery expects a Vulkan-relative
  one, silently selecting the wrong GPU on multi-device Macs.
- **`OLLAMA_IMAGE_MIN_TOKENS`** — upstream hardcodes `--image-min-tokens 1024`
  for the vision runner; configurable here because the default costs 2.6x the
  natural prefill work and collapses sustained throughput on this thermally
  constrained laptop.
- **`OLLAMA_GPU_PERCENT` + a desktop "GPU offload" slider** — global control
  over what percentage of a model's layers run on the GPU vs CPU, converted to
  an absolute `num_gpu` in the scheduler.
- **Bundled Vulkan/MoltenVK runtime defaults** — so a packaged `.app` sets the
  right environment without a shell wrapper. `GGML_VK_VISIBLE_DEVICES=0` here is
  **load-bearing**: an integrated GPU that overreports its "VRAM" (shared
  system memory) against a discrete GPU's real VRAM otherwise gets selected by
  the scheduler and produces incorrect output or aborts.
- **Raw-protocol chat tab** — a debug view of the literal `/api/chat` request,
  rendered prompt, and streamed response for whatever model you're running.

The GPU correctness and performance work itself lives in the
[llama.cpp fork](https://github.com/maximosipov/llama.cpp/tree/macbook-pro-2019-radeon-5500m-4gb),
whose commits step 1a cherry-picks into the runner ollama builds.

## Why Vulkan, not Metal

ggml's Metal backend re-reads model weights over PCIe every token on an Intel
Mac with a discrete (non-unified-memory) GPU — Vulkan/MoltenVK keeps weights
resident on the GPU instead. All builds below explicitly disable Metal.

Official macOS Ollama also ships **no Vulkan runner at all**, so on this machine
the Radeon shows up as `id=cpu` ([ollama#13127](https://github.com/ollama/ollama/issues/13127))
and you get CPU speeds. This branch builds the runner upstream doesn't ship.

## Requires MoltenVK >= 1.4.2

Up to 1.4.1, MoltenVK reported `subgroupSize 64` on AMD Macs while Metal runs
32-wide SIMD groups, so every subgroup reduction spanned the wrong lane count.
That is the root cause behind the matmul corruption and the NaN in the hybrid
model shaders. `brew list --versions molten-vk` must report >= 1.4.2; the
llama.cpp fixes gate their workarounds on `driverVersion` so older drivers still
work, but the flash-attention and quantized-KV gains need 1.4.2.

## Dependencies (Homebrew)

```sh
brew install go node cmake molten-vk vulkan-loader vulkan-headers spirv-headers shaderc glslang
```

Requires `go` >= 1.26 and Node/npm for the desktop UI build.

## Part 1 — CLI server (fastest path to a working `ollama serve`)

### 1a. Get the Vulkan-fixed llama.cpp source

ollama vendors a **specific pinned commit** of llama.cpp (recorded in this repo's
`LLAMA_CPP_VERSION`) and carries its own model-loader compat patches
(`llama/compat/*.patch`) written against that exact commit. Since llama.cpp's
master moves fast, those compat patches do **not** apply cleanly against the
fork's `macbook-pro-2019-radeon-5500m-4gb` branch tip — a few days of upstream
drift in `llama-model-loader.cpp` is enough to break the match.

So: check out ollama's pinned commit and cherry-pick the fix commits onto it,
rather than branching from the fork's tip.

```sh
git clone --branch macbook-pro-2019-radeon-5500m-4gb https://github.com/maximosipov/llama.cpp.git llama.cpp-radeon
git clone --branch macbook-pro-2019-radeon-5500m-4gb https://github.com/maximosipov/ollama.git ollama-radeon

cd llama.cpp-radeon
LLAMA_TAG="$(cat ../ollama-radeon/LLAMA_CPP_VERSION)"
LLAMA_SHA="$(git ls-remote https://github.com/ggml-org/llama.cpp.git "refs/tags/$LLAMA_TAG" | cut -f1)"
git fetch https://github.com/ggml-org/llama.cpp.git "$LLAMA_SHA"
git checkout -b radeon-for-ollama "$LLAMA_SHA"

# The fix commits from the macbook-pro branch, oldest first. Explicit SHAs -- a
# commit-message grep is not safe here, upstream llama.cpp history has its own
# unrelated "vulkan: fix ..." commits that would also match. If a future
# LLAMA_CPP_VERSION bump makes these stop applying, the changes are narrow
# (ggml-vulkan.cpp + 3 .comp shaders) -- diff them by hand and re-apply.
git cherry-pick 70eba8d88 4e95db0af eed919072 b89dfc7d9 06cacfa2b \
                6cb05e920 46dd694fb 8f9c65cec ee68acdb2 35955f2b3
git submodule update --init --recursive --depth 1
cd ..

cp -R llama.cpp-radeon llama.cpp-radeon-ollama
( cd llama.cpp-radeon-ollama && git apply ../ollama-radeon/llama/compat/001-llama-cpp-hooks.patch )
```

What those ten commits are, in order:

| Commit | What it does |
|---|---|
| `70eba8d88` | matmul subgroup correctness on MoltenVK (RDNA1 + older Intel iGPUs) |
| `4e95db0af` | NaN `SSM_SCAN` / `GATED_DELTA_NET` — hybrid/state-space models |
| `eed919072` | diagnostic env knobs (opt-in, no default change) |
| `b89dfc7d9` | disable subgroup clustered ops — fixes the q8_1 activation quantizer |
| `06cacfa2b` | enable emulated integer dot for matmul: **+68% prefill** |
| `6cb05e920` | flash-attention subgroup diagnostic knob (superseded by the next one) |
| `46dd694fb` | **run flash attention on the GPU** — it was silently falling back to CPU |
| `8f9c65cec` | guard the broken q8_0 `mul_mat_vecq` path |
| `ee68acdb2` | trust MoltenVK subgroups from 1.4.2 onwards |
| `35955f2b3` | keep q8_0 off the flash-attention MMQ path |

Verified on 2026-12-12: all ten cherry-pick cleanly onto `b13085`, and ollama's compat
patch still applies on top. The SHAs are from the llama.cpp fork's branch
`radeon-rebased-2026-12-11` (based on `2fff9e6ba`), which must be pushed to the fork
before this recipe works from a fresh clone.

### 1b. Build

```sh
cd ollama-radeon
P="$(brew --prefix)"

# ollama's CMake does not forward -DVulkan_* into its nested llama.cpp build,
# so a "Vulkan SDK" layout of symlinks is how you point it at MoltenVK instead
# of patching ollama's CMake. FindVulkan honors $VULKAN_SDK.
mkdir -p vulkan-sdk/include vulkan-sdk/lib vulkan-sdk/bin
ln -sfn "$P/opt/vulkan-headers/include/vulkan"   vulkan-sdk/include/vulkan
ln -sfn "$P/opt/vulkan-headers/include/vk_video" vulkan-sdk/include/vk_video
ln -sfn "$P/opt/spirv-headers/include/spirv"     vulkan-sdk/include/spirv
ln -sfn "$P/opt/vulkan-loader/lib/libvulkan.dylib" vulkan-sdk/lib/libvulkan.dylib
ln -sfn "$P/opt/vulkan-loader/lib/libvulkan.1.dylib" vulkan-sdk/lib/libvulkan.1.dylib
ln -sfn "$P/opt/shaderc/bin/glslc"             vulkan-sdk/bin/glslc
ln -sfn "$P/opt/glslang/bin/glslangValidator"  vulkan-sdk/bin/glslangValidator
export VULKAN_SDK="$PWD/vulkan-sdk"

export OLLAMA_LLAMA_CPP_SOURCE="$PWD/../llama.cpp-radeon-ollama"

# The source above is already patched; without SKIP_COMPAT_PATCH ollama neither applies
# the patch to an OLLAMA_LLAMA_CPP_SOURCE tree nor links the compat sources.
cmake -B build \
  -DOLLAMA_LLAMA_BACKENDS="vulkan" \
  -DGGML_METAL=OFF \
  -DOLLAMA_LLAMA_CPP_SKIP_COMPAT_PATCH=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release --parallel "$(sysctl -n hw.ncpu)"

# The CMake build produces the runner payload under build/lib/ollama; the CLI
# binary itself is a plain go build.
CGO_ENABLED=1 go build -o build/ollama .
```

Gate — the Vulkan runner must exist and carry no Metal:

```sh
find build -name "*ggml-vulkan*"                       # expect build/lib/ollama/vulkan/libggml-vulkan.so
otool -L build/lib/ollama/vulkan/libggml-vulkan.so | grep -i metal   # expect no output
```

### 1c. Run

```sh
export VK_ICD_FILENAMES="$(brew --prefix)/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json"
export DYLD_LIBRARY_PATH="$(brew --prefix)/opt/molten-vk/lib:$(brew --prefix)/opt/vulkan-loader/lib:${DYLD_LIBRARY_PATH:-}"
export OLLAMA_VULKAN=1
export GGML_VK_VISIBLE_DEVICES=0       # see "load-bearing" note above — pin the discrete GPU
export GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1  # the fork's emulated int dot is 1.5-3x slower prefill on current llama.cpp
export OLLAMA_FLASH_ATTENTION=1        # see below — this reverses the old advice
export OLLAMA_IMAGE_MIN_TOKENS=512     # vision models only
export OLLAMA_HOST=127.0.0.1:11434     # or any port that doesn't collide with another install

./build/ollama serve &
./build/ollama pull qwen3:1.7b         # or any small model to sanity-check
./build/ollama run qwen3:1.7b "How much is 20+34?"
./build/ollama ps                      # confirm PROCESSOR shows GPU, not CPU
```

**On `OLLAMA_FLASH_ATTENTION`.** Earlier revisions of this file said `0`,
"measured 3.6x slower on MoltenVK/RDNA1". That measurement was real but the
explanation was wrong: `FLASH_ATTN_EXT` was *unsupported* on Vulkan for AMD Macs,
so ggml was silently running every attention op on the **CPU** — the 3.6x was the
round trip, not a slow kernel. Commit `16ea5d8e7` routes the scalar shader
through its subgroup-free path, flash attention runs on the GPU, and it becomes
the faster option for decode. It is also what makes quantized KV usable at all.

### 1d. Verify the GPU-offload percent control

```sh
OLLAMA_GPU_PERCENT=0   ./build/ollama ps   # after a run: expect ~100% CPU
OLLAMA_GPU_PERCENT=100 ./build/ollama ps   # expect 100% GPU
```
(Restart `ollama serve` with the env var set before each check — it's read at
model-load time.)

## Part 2 — Desktop app + DMG (needed to see the GPU slider and raw-protocol tab)

The two UI features on this branch are only reachable through the desktop app,
not the CLI. This produces a self-contained, ad-hoc-signed `.app` and `.dmg` —
no Apple Developer identity required, but Gatekeeper will need one manual
override on first launch (see the end of this section).

```sh
cd ollama-radeon
VERSION="$(git describe --tags --first-parent --abbrev=7 --long --always | sed 's/^v//')"
P="$(brew --prefix)"

# 2a. UI. Do NOT run `go generate ./...` first -- it regenerates
# app/ui/app/codegen/gotypes.gen.ts via tscriptify and will silently remove the
# hand-added GPUPercent field the slider patch depends on.
( cd app/ui/app && npm install && npm run build )

# 2b. Server + Vulkan runner payload (same VULKAN_SDK / OLLAMA_LLAMA_CPP_SOURCE
# setup as Part 1, amd64 only -- this Mac is Intel, no need for the arm64 leg
# upstream's own build script produces).
export VULKAN_SDK="$PWD/vulkan-sdk"     # from step 1b, or repeat those symlinks
export OLLAMA_LLAMA_CPP_SOURCE="$PWD/../llama.cpp-radeon-ollama"
cmake -B build/darwin-amd64 \
  -DCMAKE_OSX_ARCHITECTURES=x86_64 -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
  -DCMAKE_INSTALL_PREFIX=dist/darwin-amd64/ \
  -DOLLAMA_PAYLOAD_INSTALL_PREFIX=dist/darwin-amd64/ \
  -DOLLAMA_GO_OUTPUT=dist/darwin-amd64/ollama \
  -DOLLAMA_VERSION="$VERSION" \
  -DOLLAMA_LLAMA_BACKENDS="vulkan" -DGGML_METAL=OFF
GOOS=darwin GOARCH=amd64 CGO_ENABLED=1 \
  cmake --build build/darwin-amd64 --config Release \
    --target ollama-local --target ollama-llama-server-backends \
    --parallel "$(sysctl -n hw.ncpu)"

# 2c. App bundle
rm -rf dist/Ollama.app
cp -a app/darwin/Ollama.app dist/Ollama.app
touch dist/Ollama.app
GOARCH=amd64 CGO_ENABLED=1 GOOS=darwin go build \
  -o dist/Ollama.app/Contents/MacOS/Ollama \
  -ldflags="-s -w -X=github.com/ollama/ollama/app/version.Version=$VERSION" \
  ./app/cmd/app
plutil -replace CFBundleShortVersionString -string "$VERSION" dist/Ollama.app/Contents/Info.plist
plutil -replace CFBundleVersion -string "$VERSION" dist/Ollama.app/Contents/Info.plist

mkdir -p dist/Ollama.app/Contents/Resources
cp -a dist/darwin-amd64/ollama dist/Ollama.app/Contents/Resources/ollama
chmod a+x dist/Ollama.app/Contents/Resources/ollama
cp -a dist/darwin-amd64/lib/ollama/. dist/Ollama.app/Contents/Resources/

# 2d. Make the Vulkan stack self-contained -- libggml-vulkan.so otherwise links
# an absolute Homebrew path that won't exist on another machine.
RES=dist/Ollama.app/Contents/Resources
cp -f "$P/opt/vulkan-loader/lib/libvulkan.1.dylib" "$RES/libvulkan.1.dylib"
cp -f "$P/opt/molten-vk/lib/libMoltenVK.dylib"      "$RES/libMoltenVK.dylib"
install_name_tool -id @rpath/libvulkan.1.dylib "$RES/libvulkan.1.dylib"
install_name_tool -id @rpath/libMoltenVK.dylib "$RES/libMoltenVK.dylib"
OLD=$(otool -L "$RES/vulkan/libggml-vulkan.so" | awk '/libvulkan/ {print $1}')
install_name_tool -change "$OLD" @rpath/libvulkan.1.dylib "$RES/vulkan/libggml-vulkan.so"
install_name_tool -add_rpath @loader_path/.. "$RES/vulkan/libggml-vulkan.so" 2>/dev/null || true
cat > "$RES/vulkan/MoltenVK_icd.json" <<'JSON'
{"file_format_version":"1.0.0","ICD":{"library_path":"../libMoltenVK.dylib","api_version":"1.2.0","is_portability_driver":true}}
JSON

# 2e. Ad-hoc sign + DMG (no Apple identity needed)
codesign -f -s - --deep dist/Ollama.app
hdiutil create -volname "Ollama Radeon" -srcfolder dist/Ollama.app -ov -format UDZO dist/Ollama-radeon.dmg
```

Install and first launch:

```sh
open dist/Ollama-radeon.dmg          # drag to /Applications
xattr -dr com.apple.quarantine "/Applications/Ollama.app"
open "/Applications/Ollama.app"
```

`xattr` is required, not optional — an ad-hoc signature (no Apple Developer ID)
means Gatekeeper blocks the first launch otherwise.

## Verify

- **CLI**: `./build/ollama ps` shows the AMD Radeon (not the integrated GPU) as
  PROCESSOR at 100% GPU, and a text prompt returns coherent, non-garbled output.
- **Device pin**: the serve log must show `inference compute ... "AMD Radeon Pro
  5500M" ... total="4.0 GiB"`. `id=cpu` means the Vulkan runner wasn't found.
- **GPU slider**: in the desktop app's Settings, the "GPU offload" slider has
  Auto/CPU/25/50/75/All stops; moving it and re-running a prompt should shift
  `ollama ps`'s CPU/GPU split accordingly.
- **Raw protocol tab**: in a chat, the second tab should show the JSON request,
  the rendered prompt (e.g. `<|im_start|>user...` for Qwen-family models), and
  the streamed NDJSON response chunks for the turn you just sent.
- **Regression check for the device-index fix**: if your Mac has more than one
  Vulkan-visible device, confirm `ollama ps` reports the *discrete* GPU as
  PROCESSOR, not an integrated GPU that happens to report more "VRAM".

Reference points measured on this machine:

| Workload | Result |
|---|---|
| Qwen3-1.7B text generation | ~67 tok/s, 100% GPU (CPU fallback: 24 tok/s) |
| Qwen3-VL-4B vision, `OLLAMA_IMAGE_MIN_TOKENS=512` | 32 tok/s, 4/4 grounded |
| Qwen3-VL-4B vision, upstream default (1024) | 8.3–15.3 tok/s, decays across requests |
| VRAM, Qwen3-VL-4B | ~3.2–3.6 GiB of 4080 MiB, no CPU spill |
