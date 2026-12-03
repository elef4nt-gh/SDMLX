# Performance on Apple Silicon

## SDXL sampling on M5 Max and M1 Max

| Mac | ComfyUI · PyTorch MPS | SDMLX · MLX | Reduction in sampling time |
| --- | ---: | ---: | ---: |
| M5 Max | 1.48 steps/s | 2.71–2.76 steps/s | 45–46% |
| M1 Max | 0.36 steps/s | 0.46–0.49 steps/s | 22–27% |

Both Macs had 64 GB of unified memory. We used Juggernaut XL Ragnarok at 832 × 1152, with 30 Euler steps, the simple scheduler and CFG 5. We compared the sampling rate reported by ComfyUI with repeated runs of the SDMLX sampler at the same settings. Model loading, prompt encoding and image decoding fall outside these timings.

For a fixed step count, the reduction in sampling time is `1 − (ComfyUI steps/s ÷ SDMLX steps/s)`. On M5 Max, the 30 steps took about 20 seconds in standard ComfyUI and 11 seconds with SDMLX.

Tested November 29, 2026 with PyTorch 2.10 and ComfyUI 0.46.4 on M5 Max and 0.46.1 on M1 Max.

## Qwen Image 2.1 on M5 Max

Keeping the prompt and changing the seed saved 13.5 seconds (24%) with SDMLX on the second image in this test.

| Time from workflow start to saved PNG | ComfyUI · PyTorch MPS | SDMLX · MLX |
| --- | ---: | ---: |
| First image in a fresh ComfyUI process (seed 42) | 74.1 s | 75.8 s |
| Same prompt, next seed (43) | 56.2 s | 42.7 s |

We ran one pair per backend on a 64 GB M5 Max using Qwen Image 2.1 BF16 at 1024 × 1024, with 25 Euler steps, the simple scheduler, CFG 1 and no speed patch. Each backend started in a fresh ComfyUI process before timing began. Both used weights on the internal SSD. The macOS file cache was left as it was between runs, so the first-image times include an unknown amount of disk I/O.

Tested December 1, 2026.
