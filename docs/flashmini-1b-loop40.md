# FlashMini-1B 40-visit variant

The 20-layer baseline remains available as `flashmini_1b_v1.yaml`. The looped
variant is `flashmini_1b_loop40_v1.yaml` and has its own run identity
`flashmini-1b-loop40-v1`.

## Visit schedule and weight sharing

Using one-based layer numbers, execute layers 1–8 once, layers 9–18 three
times, then layers 19–20 once. This is 8 + 30 + 2 = 40 block visits. The same
ten `Block` objects are called on all three middle passes, so there is one set
of learned weights and one optimizer state for each shared parameter. The KVC
source/reuse pair remains layers 4 and 8; both are in the once-only prelude.

## Gated communication

The prelude output is retained as `base`. Middle pass 1 receives `base`. Each
later pass receives `base + sigmoid(gate[p]) * previous_pass_output`, where
`gate[p]` is a learned per-channel vector. This mirrors the learned gated
message path described for Inkling 2 Mini, adapted to this model's fixed
prelude and 10-layer shared middle block.

There are two gate vectors of width 3,072 (the four residual streams), for
exactly 6,144 unique learned gate parameters. Their logits initialize to -8.0,
so each channel initially passes
about 0.000335 of the previous pass message. The small nonzero derivative lets
training open the path. Gate parameters are ordinary model parameters and are
updated once per optimizer step, along with the single shared middle-block
parameter set.

The baseline has 1,001,859,456 unique learned parameters. The looped variant
therefore has 1,001,865,600 unique learned parameters including gates. Repeated
visits add compute, not duplicate learned parameters; the model remains in the
1B-total-parameter class.

## Training and inference identity

The loop schedule is part of the serialized native config and its fingerprint.
Looped checkpoints use the run ID above and cannot be restored as baseline
checkpoints. The 100B token target and 10B preview pause are inherited from the
production trajectory unless a later frozen manifest says otherwise.

## Player and GGUF support

The local Hugging Face/Unsloth path is the supported early player check. A tiny
20-layer loop40 fixture is trained and reloaded in bfloat16; full-prompt logits
are compared with chunked prefill and tokenwise cached decode at `rtol=2e-2`,
`atol=2e-2`, and greedy generation is checked against the cached path.

The bundled Unsloth `llama.cpp` GGUF converter currently rejects the exported
fixture as unsupported `FlashMiniForCausalLM`. A faithful GGUF player needs
llama.cpp support for FlashMini's hyperconnections, PLE, KVC, Gated DeltaNet,
shared loop passes, and learned gates. Renaming the model to a supported
architecture would change its computation, so it is not a valid workaround.
Until that runtime support exists, HF checkpoints are the valid player artifact;
there is no production GGUF export to claim.

## Reference

The gated pass-to-pass message is informed by [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/),
which describes a learned gate on communication between repeated middle-block
passes. The layer schedule and gate implementation above are specific to
FlashMini.
