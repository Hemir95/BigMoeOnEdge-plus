# NPU (Hexagon) prefill slower than the CPU: cause and fix

Branch `fix/npu-v85` of the Hemir95 fork. Test build `0.7.2-npu85.1`, package `com.hemir95.bmoeplus.npuv85`
("BMOE+ NPU85 test"), which installs beside the official `com.bigmoe.onedge`.

**Status: built by CI, not yet run on a phone.** That it compiles says nothing about speed. Measure it (last section).

## Cause (read in this repository's code)

BigMoeOnEdge+ 0.7.x pairs the engine core of BigMoeOnEdge **0.39** with a vendored llama.cpp from 2026-11-23
(`9f57b445`), whose Hexagon backend is the one after llama.cpp #31744. Upstream BigMoeOnEdge made the same
pairing in its 0.43.0 to 0.44.0 releases and fixed it in 0.44.1; its changelog for 0.44.1 describes this exact
fault. This fork never took that fix.

1. `ggml-hexagon.cpp`, `ggml_backend_hexagon_buffer_set_tensor` (before this branch): every write flushed the DSP
   queue (`sess->flush_sync()`) and then only copied the bytes. Tiling, the re-layout the NPU's matmul needs,
   happened later in `ggml_hexagon_tensor_repack`, called from `ggml_hexagon_graph_repack` on the graph's thread,
   for the WHOLE tensor, through a full temporary copy.
2. `core/src/moe/device_arena.cpp` (0.39) refills two expert slots per layer from loader threads while the NPU
   computes (`worker()` calls `ggml_backend_tensor_set` per expert). It was written for a backend that tiles on
   that write. With the newer backend each refilled layer was re-tiled whole and serially by the graph, or read
   in the wrong layout, and the loader threads flushed a queue that is not thread-safe.
3. The Hexagon host buffer is on by default in that backend (`opt_hostbuf = true`). `main` turned it off with
   `setenv` inside `nativeLoadModel` and `nativeCapabilities`, but the backend reads its variables once, when
   ggml first builds its registry, and `nativeNpuStatus` reaches that point without setting anything.

Also true, and NOT changed here (see "Left as it was"): the expert slots are held for the whole session
(`PrefillDeviceConfig::slots_on_demand = false`, never set by the bridge), the KV cache is forced to f16 with the
NPU on (`native-bridge.cpp`), and the default batch width is 512. Polling (`GGML_HEXAGON_OPPOLL=1`) exists only on
the `test/hostbuf-oppoll` branch; this branch leaves it at the backend's default, off.

## What this branch changes

| Change | Origin | Licence |
|---|---|---|
| A weight written in whole 2-D slices is tiled on the writer's thread; a weight write does not flush the DSP queue (`ggml-hexagon.cpp`, `htp-repack.cpp`, `htp-repack.h`) | `Helldez/llama.cpp` commit `09e3dc4ca51e` by Helldez, the commit BigMoeOnEdge v0.47.0 pins. Applied unmodified: `patches/0009-hexagon-tile-weight-at-write.patch` | MIT (llama.cpp) |
| A layer's weights that are not a matmul's matrix (norms, biases) are written once at load and stay on the device instead of being streamed by the loaders (`device_arena.cpp`, `device_arena.h`) | BigMoeOnEdge v0.44.0 to v0.44.1 (commit `c6e4fc43cb11`), unmodified: `patches/0010-arena-non-matrix-weights-resident.patch` | Apache-2.0 (`upstream/LICENSE`) |
| `GGML_HEXAGON_HOSTBUF=0` set in `HexagonRuntimeSetup.prepare`, from `Application.onCreate`, before the native library is loaded | this fork; the value is upstream's (`frontend/backend_env.cpp`) | Apache-2.0 |
| The NPU status text says whether the host buffer is really off, asked of the backend itself | this fork | Apache-2.0 |
| Under every answer: where the prompt was read (NPU or CPU, from the engine's `prefill_device_tokens` / `prefill_device_nodes`), read speed and write speed (`NpuRunNote.kt`, `nativeLastRunNpu`) | this fork | Apache-2.0 |
| The v85 DSP skeleton is built from source when the toolchain can, else it is the v81 one under the v85 name; `assets/hexagon/htp-v85-origin.txt` says which | this fork | Apache-2.0 |
| Own package id, label, version, signing through Actions secrets | this fork | Apache-2.0 |

After the first change, `ggml/src/ggml-hexagon/` in this tree is byte-for-byte the directory of
`Helldez/llama.cpp@09e3dc4ca51e` (checked with `diff -r`).

## Left as it was

- **Expert slots held for the session.** Upstream 0.39 can lend them only during a prefill, but this app's
  session layer does not carry that path (`PrefillPath::place` has no acquire/release here). With the NPU on,
  the expert cache has that much less memory, so WRITING may be slower than with the NPU off even when reading
  is faster. Compare the "cache %" figures of both runs.
- **KV cache f16 with the NPU on**, batch width 512, no check of the NPU's answer against the CPU's at load,
  no prefill fed from the expert cache, no planner. Upstream has all of these from 0.41 to 0.59.
- If the NPU still loses on the phone after this fix, the sound route is upstream BigMoeOnEdge 0.59.0 as the
  engine (it ships the v85 skeleton and a planner that arms the NPU only where it measured faster and equal)
  with this app's server and tools on top, not more patches on the 0.39 core.

## How to measure

Same model file, same prompt text, same settings except the NPU switch (Settings, Performance, "NPU prefill"),
model reloaded after changing it. A long prompt (about 1500 tokens) in a NEW chat each time, so nothing is reused
from memory; answer capped to about 128 tokens. Three runs per mode; note free memory before each load.
Read the line under the answer: `Read: NPU, N of M prompt tokens ...` proves the prompt ran on the NPU;
`Read: CPU ...` says it did not, and why. Logcat tag `OnEdge-JNI` carries the same numbers.
