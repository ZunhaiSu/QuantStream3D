# Profiling

`examples/profile.py` times complete model inference, including aggregator and
prediction heads, after checkpoint loading and image preprocessing. Every
request starts with an empty global cache and upstream inference creates a
fresh camera cache. Inputs, checkpoint, image dimensions, frame count, mode,
backend, warmup and repeats must be kept fixed across comparisons.

The script synchronizes CUDA before and after timing and reports individual
request times, frames/second, median time, peak allocated/reserved bytes, and
peak allocated bytes above the loaded model/input baseline. Peak reserved
memory depends on the allocator history. The baseline is not subtracted from
reserved memory.

Run `native`, `unquantized_h`, and `packed` in separate processes. The optional
Chrome trace is collected in a separate request after the timed runs, so tracing
overhead is excluded from the reported timings. Traces are written to the
requested output path.

The cache audit reports actual global-cache tensor backing bytes, including
codes, scales, zeros, repeat padding and per-frame precision markers, divided by
the logical number of K+V scalars. This is storage-equivalent bit width, not just
the nominal INT2/INT4 code width. The camera-head cache, model weights, outputs,
temporary decoded operands, allocator overhead and Python metadata are outside
that global-cache subtotal, but affect the complete-request peak measurement.

The CUDA history kernel decodes packed history directly into the temporary
concatenated K/V operands consumed by native floating-point SDPA. Persistent
history remains byte-packed throughout inference.
