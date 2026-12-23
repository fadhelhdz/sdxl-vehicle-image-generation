"""Generate a synthetic vehicle image dataset with Stable Diffusion XL.

--plan   prints the sampled prompts and sizes without loading a model.
--smoke  runs the real pipeline code on CPU with a tiny random-weight SDXL model.
"""

import argparse
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

SDXL_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
SMOKE_MODEL = "hf-internal-testing/tiny-sdxl-pipe"
SMOKE_REVISION = "20594cbc343cfcfe447af5c87cdaf6c436b453f2"

CLASS_NAMES = [
    "Armored_Personnel_Carrier",
    "Bulldozer",
    "Cement_Mixer_Truck",
    "Dump_Truck",
    "Passenger_Airplane",
    "Fighter_Jet",
    "Microcar",
    "Military_Helicopter",
    "Military_Tank",
    "Military_Truck",
    "Motorcycle",
    "Pickup_Truck",
    "Transport_or_Rescue_Helicopter",
    "Sedan_Car",
    "SUV",
    "Sport_Car",
]

# Wording is kept exactly as in the original notebook.
PROMPT_TEMPLATES = [
    "{} seen from distance",
    "{} in mountain terrain",
    "{} in desert terrain",
    "{} on heavy rain or storm",
    "{} in cctv footage from distance",
    "{} on distance",
    "{} on action",
]
NEGATIVE_PROMPT = "Cartoonish, Non realistic, Deformed"

MIN_IMAGES, MAX_IMAGES = 140, 180
MIN_SIDE, MAX_SIDE, SIDE_STEP = 512, 1024, 8


@dataclass
class ImageJob:
    file: str
    class_name: str
    prompt: str
    width: int
    height: int
    seed: int


def build_jobs(class_names, images_per_class=None, seed=0, split="Test"):
    """Sample prompts and sizes. The same arguments always give the same jobs."""
    jobs = []
    for class_name in class_names:
        # One generator per class, so selecting fewer classes changes nothing else.
        rng = random.Random(f"{seed}:{class_name}")
        count = images_per_class
        if count is None:
            count = rng.randint(MIN_IMAGES, MAX_IMAGES)
        for index in range(count):
            jobs.append(
                ImageJob(
                    file=f"{split}/{class_name}/{split}_{class_name}_{index}.png",
                    class_name=class_name,
                    prompt=rng.choice(PROMPT_TEMPLATES).format(class_name.replace("_", " ")),
                    width=rng.randrange(MIN_SIDE, MAX_SIDE + 1, SIDE_STEP),
                    height=rng.randrange(MIN_SIDE, MAX_SIDE + 1, SIDE_STEP),
                    seed=rng.randrange(2**32),
                )
            )
    return jobs


def load_pipeline(smoke, device, dtype, download):
    import torch
    from diffusers import DiffusionPipeline

    if smoke:
        options = {"revision": SMOKE_REVISION}
        model = SMOKE_MODEL
    else:
        options = {
            "revision": SDXL_REVISION,
            "variant": "fp16",
            "local_files_only": not download,
        }
        model = SDXL_MODEL
    pipe = DiffusionPipeline.from_pretrained(
        model, dtype=getattr(torch, dtype), use_safetensors=True, **options
    )
    return pipe.to(device)


def claim_output(output_dir):
    """Create metadata.jsonl, or exit if another run already has.

    Mode "x" is atomic, so only one of several concurrent runs can succeed.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        return open(output_dir / "metadata.jsonl", "x", encoding="utf-8")
    except FileExistsError:
        raise SystemExit(f"{output_dir} already holds a dataset; choose another --output.")


def generate(pipe, jobs, output_dir, steps, metadata):
    """Save each image and append its settings to the open metadata file."""
    import torch

    with metadata:
        for number, job in enumerate(jobs, start=1):
            print(f"[{number}/{len(jobs)}] {job.prompt} ({job.width}x{job.height})")
            image = pipe(
                prompt=job.prompt,
                negative_prompt=NEGATIVE_PROMPT,
                width=job.width,
                height=job.height,
                num_inference_steps=steps,
                generator=torch.Generator("cpu").manual_seed(job.seed),
            ).images[0]
            path = output_dir / job.file
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "xb") as image_file:
                image.save(image_file, format="PNG")
            metadata.write(json.dumps({**asdict(job), "steps": steps}) + "\n")
            metadata.flush()


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def folder_name(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise argparse.ArgumentTypeError("use only letters, digits, '_' and '-'")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="print the jobs as JSON lines and exit")
    mode.add_argument("--smoke", action="store_true", help="two images from a tiny random model on CPU")
    parser.add_argument("--classes", nargs="+", choices=CLASS_NAMES, metavar="CLASS", default=CLASS_NAMES)
    parser.add_argument("--images-per-class", type=positive_int, help="default: random, 140-180")
    parser.add_argument("--split", type=folder_name, default="Test", help="folder and file prefix")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=positive_int, default=50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--download", action="store_true", help="allow the 7 GB SDXL download")
    parser.add_argument("--output", type=Path, help="default: testbed, or testbed/smoke with --smoke")
    args = parser.parse_args(argv)
    if len(set(args.classes)) != len(args.classes):
        parser.error("--classes must not contain duplicates")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        jobs = build_jobs(args.classes[:2], 1, args.seed, args.split)
        for job in jobs:
            job.width, job.height = 64, 64
        args.steps, args.device, args.dtype = 2, "cpu", "float32"
    else:
        jobs = build_jobs(args.classes, args.images_per_class, args.seed, args.split)

    if args.plan:
        for job in jobs:
            print(json.dumps(asdict(job)))
        return

    output_dir = args.output or Path("testbed/smoke" if args.smoke else "testbed")
    if (output_dir / "metadata.jsonl").exists() or (output_dir / args.split).exists():
        raise SystemExit(f"{output_dir} already holds a dataset; choose another --output.")

    try:
        pipe = load_pipeline(args.smoke, args.device, args.dtype, args.download)
    except OSError as error:
        if args.smoke or args.download:
            raise
        raise SystemExit(
            f"Could not load SDXL from the local cache: {error}\n"
            "Pass --download to fetch about 7 GB."
        )
    # Claimed after loading, so a failed load leaves no metadata file behind.
    generate(pipe, jobs, output_dir, args.steps, claim_output(output_dir))
    print(f"Saved {len(jobs)} images to {output_dir}")


if __name__ == "__main__":
    main()
