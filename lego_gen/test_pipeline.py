"""End-to-end smoke test for the image-to-LEGO pipeline.

Runs `run_pipeline` on one sample image - concepts are auto-detected by RAM++, at
reduced steps/resolution for a fast sanity check before wiring in a real LoRA for
production use. Not a pytest suite (no test-framework dependency needed) - just run
it directly:

    python test_pipeline.py \\
        --image /home/anwar/legoLLM/sam3/assets/images/truck.jpg \\
        --lora /home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors

Defaults to a SAM3 sample image and the user's own trained LoRA, so a bare
`python test_pipeline.py` should work out of the box in this environment.
"""

from __future__ import annotations

import argparse
import logging

from lego_gen.pipeline import run_pipeline

DEFAULT_IMAGE = "/home/anwar/legoLLM/sam3/assets/images/truck.jpg"
DEFAULT_LORA = "/home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Smoke test for lego_gen.pipeline.run_pipeline")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--lora", default=DEFAULT_LORA)
    parser.add_argument("--controlnet", default="depth", choices=["depth", "canny"])
    parser.add_argument("--max-tags", type=int, default=5, help="reduced tag cap for a fast smoke test")
    parser.add_argument("--steps", type=int, default=15, help="reduced step count for a fast smoke test")
    parser.add_argument("--max-dim", type=int, default=512, help="reduced resolution for a fast smoke test")
    parser.add_argument("--out", default="test_output.png")
    args = parser.parse_args()

    image = run_pipeline(
        image_path=args.image,
        lora_path=args.lora,
        controlnet_type=args.controlnet,
        max_tags=args.max_tags,
        max_dim=args.max_dim,
        num_inference_steps=args.steps,
        seed=0,
    )

    assert image is not None, "run_pipeline returned None"
    assert image.width > 0 and image.height > 0, f"unexpected image size: {image.size}"

    image.save(args.out)
    print(f"OK - generated {image.size[0]}x{image.size[1]} image, saved to {args.out}")


if __name__ == "__main__":
    main()
