"""Train a small pixel-space text-to-image model from scratch, or LoRA-tune Stable Diffusion.

Folder layout: images/ with metadata.jsonl lines {"file_name": "cat.png", "text": "a cat"},
or a .txt caption next to each image, or captions taken from file names.
"""
import sys

from pretrain import finetune_text_to_image, train_text_to_image

folder = sys.argv[1] if len(sys.argv) > 1 else "images"

# 1) From scratch (64px, native text encoder): fits on an 8 GB GPU
model = train_text_to_image(folder, preset="small", max_steps=20000, batch_size=64,
                            precision="auto", output_dir="runs/t2i")
model.generate(["a red flower"], num_inference_steps=50)[0].save("flower.png")

# 2) LoRA on Stable Diffusion 1.5 (downloads ~4 GB)
# finetune_text_to_image("stable-diffusion-v1-5/stable-diffusion-v1-5", folder, method="lora",
#                        max_steps=1500, batch_size=4, gradient_checkpointing=True,
#                        output_dir="runs/sd-lora")
