"""End-to-end smoke test for the image-to-LEGO regional Kontext pipeline.

Mirrors `test_pipeline.py` but for `kontext_pipeline.run_pipeline` (flux1-kontext-dev
instead of flux1-dev+LoRA). Runs at reduced steps/resolution for a fast sanity check.
Not a pytest suite - just run it directly, from `.venv-kontext` (NOT the `sam3` conda
env - see README):

    source .venv-kontext/bin/activate
    python test_kontext_pipeline.py \\
        --image /home/anwar/legoLLM/sam3/assets/images/truck.jpg

Defaults to the same SAM3 sample image `test_pipeline.py` uses, so a bare
`python test_kontext_pipeline.py` should work out of the box in this environment.
"""

from __future__ import annotations

import argparse
import logging

from lego_gen.kontext_pipeline import run_pipeline

DEFAULT_IMAGE = "/home/anwar/legoLLM/sam3/assets/images/truck.jpg"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Smoke test for lego_gen.kontext_pipeline.run_pipeline")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--max-tags", type=int, default=5, help="reduced tag cap for a fast smoke test")
    parser.add_argument("--steps", type=int, default=15, help="reduced step count for a fast smoke test")
    parser.add_argument("--max-dim", type=int, default=512, help="reduced resolution for a fast smoke test")
    parser.add_argument("--out", default="test_kontext_output.png")
    args = parser.parse_args()

    image = run_pipeline(
        image_path=args.image,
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
