#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${CARGO:=cargo}"
: "${CARGO_TARGET_DIR:=$here/target}"
export CARGO_TARGET_DIR
# Separate targets prevent the GUI cdylib/rlib from overwriting the engine's data-only rlib.
# Both artifacts use the same SIMD and validated stack settings.
export RUSTFLAGS='-C target-feature=+simd128 -C link-arg=-zstack-size=8388608'
"$CARGO" build --target-dir "$CARGO_TARGET_DIR/engine-wasm" --manifest-path "$here/Cargo.toml" --locked --target wasm32-unknown-unknown --release --jobs "${CARGO_BUILD_JOBS:-4}"
wasm-bindgen --target web --out-dir "$here/www/pkg" \
  "$CARGO_TARGET_DIR/engine-wasm/wasm32-unknown-unknown/release/conchordal_web.wasm"

"$CARGO" build --target-dir "$CARGO_TARGET_DIR/gui-wasm" --manifest-path "$here/../../gui/Cargo.toml" --locked --target wasm32-unknown-unknown --release --features browser --lib --jobs "${CARGO_BUILD_JOBS:-4}"
wasm-bindgen --target web --out-dir "$here/www/gui-pkg" \
  "$CARGO_TARGET_DIR/gui-wasm/wasm32-unknown-unknown/release/conchordal_web_ui.wasm"

# Optional binaryen pass. The feature flags are rustc's wasm32 defaults plus simd128,
# so validation accepts what rustc emitted and no further feature is introduced.
if command -v wasm-opt >/dev/null 2>&1; then
  for wasm in "$here/www/pkg/conchordal_web_bg.wasm" "$here/www/gui-pkg/conchordal_web_ui_bg.wasm"; do
    wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-multivalue \
      --enable-mutable-globals --enable-nontrapping-float-to-int \
      --enable-reference-types --enable-sign-ext -o "$wasm.opt" "$wasm"
    mv "$wasm.opt" "$wasm"
  done
else
  echo "build.sh: wasm-opt not found; the wasm files are not post-optimized" >&2
fi
