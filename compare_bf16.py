"""Run one shared workload separately in pinned Diffusers and vLLM-Omni environments."""

import argparse
import json
import statistics
import time
from contextlib import closing, nullcontext
from pathlib import Path

import torch


def compare_images(output_dir):
    import numpy as np
    from PIL import Image

    with Image.open(output_dir / "omni.png") as candidate, Image.open(output_dir / "diffusers.png") as reference:
        if candidate.size != reference.size:
            raise ValueError(f"Different image sizes: {candidate.size} and {reference.size}")
        diff = np.abs(
            np.asarray(candidate.convert("RGB"), dtype=np.float64)
            - np.asarray(reference.convert("RGB"), dtype=np.float64)
        )
    result = {"mean_absolute_pixel_error": float(diff.mean()), "max_absolute_pixel_error": float(diff.max())}
    (output_dir / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("diffusers", "omni", "compare"))
    parser.add_argument("--model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.backend == "compare":
        compare_images(args.output_dir)
        return
    if not args.model or args.repeats < 1:
        parser.error("Generation requires --model and at least one timed repeat.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompt = "A red ceramic teapot on a pale wooden table in soft window light."
    seed = 42
    start = time.perf_counter()

    if args.backend == "diffusers":
        from diffusers import Ideogram46Pipeline

        cleanup = nullcontext()
        pipe = Ideogram46Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")
        pipe.set_progress_bar_config(disable=True)

        def generate():
            image = pipe(
                prompt,
                width=args.width,
                height=args.height,
                num_inference_steps=args.steps,
                generator=torch.Generator("cuda").manual_seed(seed),
                snapback=False,
            ).images[0]
            return image, torch.cuda.max_memory_reserved() / 2**30

    else:
        from vllm_omni.entrypoints.omni import Omni
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams

        omni = Omni(
            model=args.model,
            dtype="bfloat16",
            enforce_eager=True,
            num_gpus=1,
            diffusion_attention_config={"default": {"backend": "TORCH_SDPA"}},
        )
        cleanup = closing(omni)

        def generate():
            params = OmniDiffusionSamplingParams(
                width=args.width,
                height=args.height,
                num_inference_steps=args.steps,
                guidance_scale=1.0,
                seed=seed,
                generator_device="cuda",
            )
            output = omni.generate(prompt, params, use_tqdm=False)[0]
            return output.images[0], output.peak_memory_mb / 1024

    load_seconds = time.perf_counter() - start
    durations = []
    peaks = []
    with cleanup:
        generate()
        for _ in range(args.repeats):
            if args.backend == "diffusers":
                torch.accelerator.synchronize()
                torch.accelerator.reset_peak_memory_stats()
            start = time.perf_counter()
            image, peak = generate()
            if args.backend == "diffusers":
                torch.accelerator.synchronize()
            durations.append(time.perf_counter() - start)
            peaks.append(peak)
    assert image.size == (args.width, args.height), image.size
    image.save(args.output_dir / f"{args.backend}.png")
    result = {
        "backend": args.backend,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "seed": seed,
        "load_seconds": load_seconds,
        "warm_median_seconds": statistics.median(durations),
        "warm_seconds": durations,
        "peak_reserved_gib": max(peaks),
    }
    (args.output_dir / f"{args.backend}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
