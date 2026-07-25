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

## Why Vulkan, not Metal

ggml's Metal backend re-reads model weights over PCIe every token on an Intel
Mac with a discrete (non-unified-memory) GPU — Vulkan/MoltenVK keeps weights
resident on the GPU instead. All builds below explicitly disable Metal.

## Dependencies (Homebrew)

```sh
brew install go node cmake molten-vk vulkan-loader vulkan-headers spirv-headers shaderc glslang
```

Requires `go` >= 1.26 and Node/npm for the desktop UI build.

## Part 1 — CLI server (fastest path to a working `ollama serve`)

### 1a. Get the Vulkan-fixed llama.cpp source

The [llama.cpp fork, same branch name](https://github.com/maximosipov/llama.cpp/tree/macbook-pro-2019-radeon-5500m-4gb)
carries the GPU correctness fixes (MoltenVK/RDNA1 matmul + SSM_SCAN/
GATED_DELTA_NET), branched off llama.cpp's own master tip. ollama vendors a
**specific pinned commit** of llama.cpp (recorded in this repo's
`LLAMA_CPP_VERSION`) and carries its own model-loader compat patches
(`llama/compat/*.patch`) written against that exact commit — since llama.cpp's
master moves fast, those compat patches do **not** apply cleanly against the
`macbook-pro-2019-radeon-5500m-4gb` branch tip (verified: a few days of
upstream drift in `llama-model-loader.cpp` is enough to break the match).

So: clone the fork, then build the *ollama-compatible* base by checking out
ollama's pinned commit (still from this same fork — the commit is reachable
from its history regardless of which branch you started on) and
cherry-picking just the 3 fix commits onto it, rather than branching from the
`macbook-pro-2019-radeon-5500m-4gb` tip directly:

```sh
git clone --branch macbook-pro-2019-radeon-5500m-4gb https://github.com/maximosipov/llama.cpp.git llama.cpp-radeon
git clone --branch macbook-pro-2019-radeon-5500m-4gb https://github.com/maximosipov/ollama.git ollama-radeon

cd llama.cpp-radeon
LLAMA_TAG="$(cat ../ollama-radeon/LLAMA_CPP_VERSION)"
LLAMA_SHA="$(git ls-remote https://github.com/ggml-org/llama.cpp.git "refs/tags/$LLAMA_TAG" | cut -f1)"
git fetch origin "$LLAMA_SHA" --quiet 2>/dev/null || git fetch https://github.com/ggml-org/llama.cpp.git "$LLAMA_SHA" --quiet
git checkout -b radeon-for-ollama "$LLAMA_SHA"
# The 3 fix commits from the macbook-pro branch, oldest first (explicit SHAs --
# a commit-message grep is not safe here, upstream llama.cpp history has its own
# unrelated "vulkan: fix ..." commits that would also match). If ollama bumps its
# pinned llama.cpp far enough that these no longer cherry-pick cleanly, the fixes
# are narrow (ggml-vulkan.cpp + 2 .comp shaders) -- diff them by hand from the
# macbook-pro-2019-radeon-5500m-4gb branch and re-apply.
git cherry-pick 7847fca13 595936bcd a91f29c5f
cd ..

cp -R llama.cpp-radeon llama.cpp-radeon-ollama
( cd llama.cpp-radeon-ollama && \
  git apply ../ollama-radeon/llama/compat/*.patch ../ollama-radeon/llama/compat/models/*.patch )
```

### 1b. Build

```sh
cd ollama-radeon
P="$(brew --prefix)"

# ollama's CMake does not forward -DVulkan_* into its nested llama.cpp build,
# so a "Vulkan SDK" layout of symlinks is how you point it at MoltenVK instead
# of patching ollama's CMake. FindVulkan honors $VULKAN_SDK.
mkdir -p vulkan-sdk/include vulkan-sdk/lib vulkan-sdk/bin
ln -sfn "$P/opt/vulkan-headers/include/vulkan" vulkan-sdk/include/vulkan
ln -sfn "$P/opt/spirv-headers/include/spirv"   vulkan-sdk/include/spirv
ln -sfn "$P/opt/vulkan-loader/lib/libvulkan.dylib" vulkan-sdk/lib/libvulkan.dylib
ln -sfn "$P/opt/vulkan-loader/lib/libvulkan.1.dylib" vulkan-sdk/lib/libvulkan.1.dylib
ln -sfn "$P/opt/shaderc/bin/glslc"             vulkan-sdk/bin/glslc
ln -sfn "$P/opt/glslang/bin/glslangValidator"  vulkan-sdk/bin/glslangValidator
export VULKAN_SDK="$PWD/vulkan-sdk"

export OLLAMA_LLAMA_CPP_SOURCE="$PWD/../llama.cpp-radeon-ollama"

cmake -B build \
  -DOLLAMA_LLAMA_BACKENDS="vulkan" \
  -DGGML_METAL=OFF \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release --parallel "$(sysctl -n hw.ncpu)"
```

The `ollama` binary and its runner payload land under `build/` (search
`find build -name ollama -type f`, or check for a top-level `ollama` binary if
your cmake version symlinks it out).

### 1c. Run

```sh
export VK_ICD_FILENAMES="$(brew --prefix)/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json"
export DYLD_LIBRARY_PATH="$(brew --prefix)/opt/molten-vk/lib:$(brew --prefix)/opt/vulkan-loader/lib:${DYLD_LIBRARY_PATH:-}"
export OLLAMA_VULKAN=1
export OLLAMA_FLASH_ATTENTION=0        # measured 3.6x slower on MoltenVK/RDNA1
export GGML_VK_VISIBLE_DEVICES=0       # see "load-bearing" note above — pin the discrete GPU
export OLLAMA_HOST=127.0.0.1:11434     # or any port that doesn't collide with another install

./build/ollama serve &
./build/ollama pull qwen3:1.7b         # or any small model to sanity-check
./build/ollama run qwen3:1.7b "How much is 20+34?"
./build/ollama ps                      # confirm PROCESSOR shows GPU, not CPU
```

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
  PROCESSOR, and a text prompt returns coherent, non-garbled output.
- **GPU slider**: in the desktop app's Settings, the "GPU offload" slider has
  Auto/CPU/25/50/75/All stops; moving it and re-running a prompt should shift
  `ollama ps`'s CPU/GPU split accordingly.
- **Raw protocol tab**: in a chat, the second tab should show the JSON request,
  the rendered prompt (e.g. `<|im_start|>user...` for Qwen-family models), and
  the streamed NDJSON response chunks for the turn you just sent.
- **Regression check for the device-index fix**: if your Mac has more than one
  Vulkan-visible device, confirm `ollama ps` reports the *discrete* GPU as
  PROCESSOR, not an integrated GPU that happens to report more "VRAM".
