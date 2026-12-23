# Synthetic Vehicle Image Generation with SDXL

Generates labeled-by-class images of 16 vehicle types with Stable Diffusion XL, for building object detection and scene recognition datasets where real photos are hard to collect. The generated images were then segmented in [Segments.ai](https://segments.ai/) to create ground truth.

![Nine generated armored personnel carrier images with segmentation masks in Segments.ai](sample_dataset_segments.ai.png)

## Architecture

1. **Planning.** Each class gets 140 to 180 images. Every image draws one of seven prompt templates and a random width and height between 512 and 1024 pixels, in steps of 8.
2. **Generation.** [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) runs for 50 steps per image, with the negative prompt `Cartoonish, Non realistic, Deformed`.
3. **Annotation.** Images are uploaded to Segments.ai and segmented there. This step is manual and has no code in this repository.

**Classes:** armored personnel carrier, bulldozer, cement mixer truck, dump truck, passenger airplane, fighter jet, microcar, military helicopter, military tank, military truck, motorcycle, pickup truck, transport or rescue helicopter, sedan car, SUV, sport car.

**Prompt templates**, where `{}` is the class name:

- `{} seen from distance`
- `{} in mountain terrain`
- `{} in desert terrain`
- `{} on heavy rain or storm`
- `{} in cctv footage from distance`
- `{} on distance`
- `{} on action`

## Implementation

| Path | Contents |
| --- | --- |
| [create_image_testbed.ipynb](create_image_testbed.ipynb) | Original 2024 notebook, kept unchanged as a record |
| [generate_images.py](generate_images.py) | Command-line version with the same classes, prompts and size ranges |
| [test_generate_images.py](test_generate_images.py) | Offline tests for planning, argument handling and overwrite protection |
| [requirements.txt](requirements.txt) | Pinned environment for Python 3.12 |

The script differs from the notebook in these ways:

- Prompts, sizes and noise are seeded, and each image's settings are saved to `metadata.jsonl`.
- It refuses to write into an existing dataset, including one started by another run at the same time. The notebook stops with an error if a class folder already exists.
- Class folders are named `SUV` rather than `SUV2`.
- The model revision is pinned, and SDXL is downloaded only when `--download` is given.

## Setup

```powershell
uv venv --python 3.12.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

On Windows this installs the CPU build of PyTorch. For full generation, install a CUDA build of the same version using the [PyTorch selector](https://pytorch.org/get-started/locally/).

SDXL base 1.0 isn't gated, so no Hugging Face account or token is needed.

**Quick checks.** The smoke run downloads an 11 MB test model with random weights, so its two 64×64 images are noise. It confirms only that the pipeline runs.

```powershell
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe generate_images.py --plan --classes SUV --images-per-class 3
.\.venv\Scripts\python.exe generate_images.py --smoke
```

**Generate images** on a CUDA GPU. The first run downloads about 7 GB:

```powershell
.\.venv\Scripts\python.exe generate_images.py --download --dtype float16 --classes SUV --images-per-class 5
```

Omit `--classes` and `--images-per-class` to generate the full set. Images go to `testbed/`, which is Git-ignored. The default `--dtype float32` matches the notebook but needs about twice the GPU memory for weights.

## Results

- The screenshot above shows nine segmented images of armored personnel carriers, with the Segments.ai project at 100% labeled. Their file names start with `C_Train`, so they come from a training split that the committed notebook doesn't generate.
- The saved notebook output shows progress for 23 images, not a full run. A full run would produce 2,240 to 2,880 images.
- The generated images and masks aren't in this repository, and the final dataset size wasn't recorded.
- No detector was trained here, so the effect of this data on model accuracy hasn't been measured.

The script was checked on Windows 11 with the offline tests and repeated smoke runs, which gave identical images.

## Limitations

- The script hasn't been run with the full SDXL model. The smoke run uses random weights, two 64×64 images and two steps on CPU, so it doesn't test image quality, GPU memory use, `float16`, or the full model download.
- The original images can't be reproduced exactly, because the notebook set no random seed.
- Images aren't checked for quality or for matching the prompt. A class folder name is a prompt label, not a verified one.
- Several templates overlap (`seen from distance`, `on distance`), and all wording is generic, which limits variety.
- SDXL is trained for images around 1024×1024, so smaller sizes may look worse.
- Synthetic images can differ from real photos. Test any model trained on them against real data.

## Credits and Licenses

- **Model:** SDXL base 1.0 by Stability AI, used without fine-tuning, under the [CreativeML Open RAIL++-M License](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md). The weights aren't redistributed here.
- **Generated images:** the license claims no rights in the output, but its use restrictions apply to how the output is used. Anyone publishing or reusing the images should follow Attachment A of the license.
- **Libraries:** [Diffusers](https://github.com/huggingface/diffusers) and [Transformers](https://github.com/huggingface/transformers) by Hugging Face, both Apache 2.0.
- **Code:** no license has been chosen for this repository yet.
