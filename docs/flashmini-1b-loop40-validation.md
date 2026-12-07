# FlashMini-1B loop40 preallocation validation

This records the checks completed before submitting the loop40 worker to a TPU
queue. The saved XLA result is at
`runs/flashmini/1b_loop40_kaggle/cpu_pjrt_loop40_preflight_v3/result_manifest.json`.

## Architecture and inference checks

- `tests/flashmini/test_loop40.py` exercises the 20-layer schedule: layers 1–8
  once, layers 9–18 three times, and layers 19–20 once. It checks full-prompt,
  chunked-prefill, and tokenwise cached-decode logits at `rtol=2e-4`,
  `atol=2e-5`; KVC remains paired at layers 4 and 8.
- The same test checks gradients on the shared middle weights and both gates,
  HF save/reload and generation, and exact next-update reproduction after a
  fresh-process checkpoint restore.
- The focused validation group passed: 35 tests. The changed worker, controller,
  model, and smoke-probe Python files also passed `py_compile`.

## Packaged worker on pinned XLA 2.8 CPU SPMD

The actual Kaggle worker entry point completed two optimizer updates under
PyTorch `2.8.0+cpu` and PyTorch/XLA `2.8.0`, with SPMD enabled and a validated
single-process CPU topology. Both losses were finite (`10.824622` and
`10.732016`). Its production-data batch came from `common_pile_books` /
`books_reference`, used the frozen tokenizer fingerprint, and contained eight
rows of 16 real tokens. Gate and shared-middle gradient L1 values were nonzero
(`1.841277e-5` and `0.005232`). The worker saved and reloaded step 2; the
checkpoint SHA-256 was
`6f7ab0e3bd64a2fa75acf5ee923c09aeb280779488b88ae30fe3d2ccc4d82711`.

This CPU check validates the packaged code and checkpoint path. TPU topology,
hardware compilation, and a full-model optimizer step still need to be checked
inside the allocated v5e-8 session before relying on it for the long run.

## First TPU allocation: compile failure and mitigation

The first loop40 allocation did confirm a TPU v5e-8 topology with eight SPMD
devices and PyTorch/XLA 2.8.0. However, the worker remained in its first XLA
compile for about 2h16m: the final telemetry still showed compile count 0,
optimizer step 0, and 0 tokens. The persistent compile cache in the Kaggle
working directory reached 4,708,166,923 bytes. Heartbeats then failed with
`ENOSPC`, the kernel ended in `ERROR`, and the remote checkpoint dataset still
had a null `LATEST.json` pointer. No optimizer update or durable checkpoint was
produced.

The worker no longer initializes that persistent cache, and persistent XLA
caching now requires explicit opt-in in `TPUBackendConfig`. This removes the
observed unbounded disk growth. A successful full-model compile and optimizer
step still need to be verified on a later allocation.

After this change, all three `test_tpu_backend.py` checks passed and the root
and packaged worker/backend files passed `py_compile`. The workstation does
not have `torch_xla` or `transformers` installed, so the earlier packaged CPU
SPMD end-to-end check has not been repeated after this cache-policy change.

## Queue and error monitoring

The first 6h10m controller window ended while kernel version 2 was still
queued. The old watcher marked that as a quota pause and stopped polling. The
controller now keeps queued work in `queued`, changes it to `failed` on Kaggle
errors, and saves the error log when that transition occurs. Use its indefinite
`watch` command for an already-submitted kernel; it no longer relies on the
finite submission wait window.

## Desktop player check and GGUF boundary

The Unsloth Desktop backend trained the exact 20-layer tiny loop40 fixture for
two updates (479,952 unique parameters); both losses were finite and its
weights changed. The saved artifact reloaded through the Hugging Face player
in bfloat16. Full-prompt logits matched chunked prefill and tokenwise cached
decode with zero maximum absolute error, within `rtol=2e-2`, `atol=2e-2`.
Greedy generation matched the cached decode path.

The bundled `llama.cpp` converter was also tried on that exact fixture. It
identifies `FlashMiniForCausalLM` and exits with “not supported”; no GGUF file
was produced. A faithful GGUF export/player requires implementation of
FlashMini's custom layers and loop behavior in that runtime. The Hugging Face
checkpoint is the validated interim player artifact, not a GGUF.

## Second TPU allocation: kernel died before training

Kaggle kernel version 2 reached a v5e-8 allocation with PyTorch/XLA 2.8.0, but
its status stayed at `xla_compile`, step 0 and 0 tokens for about 2h13m before
Kaggle reported `Kernel died while waiting for execute reply`. The remote
checkpoint dataset still has a null `LATEST.json`; no training update or
durable checkpoint was created. The persistent-cache mitigation worked: the
output contained no persistent XLA cache directory. Kaggle's log has no worker
exception or root-cause traceback, and the controller monitor process had
stopped before this terminal state was observed on Dec 7, 2026.

The worker now records the active reduced-smoke operation around data loading,
forward/loss synchronization, backward, gradient checks, optimizer updates,
and checkpoint save/load. It also writes periodic Python thread stacks to
`status/worker_stacks.log` in the Kaggle output bundle so a future kernel death
should identify its last blocked call. This is diagnostic instrumentation; the
next TPU compile and first optimizer step remain unverified.
