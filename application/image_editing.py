import argparse
import os
from pathlib import Path
import torch
from accelerate import Accelerator
from datasets import load_dataset
from torch.utils.data import DataLoader
from diffusers import (
    StableDiffusionImg2ImgPipeline, 
    StableDiffusionXLImg2ImgPipeline,
    FluxImg2ImgPipeline,
    DDIMScheduler
)
from SnB import SnB_cond 

def parse_args():
    parser = argparse.ArgumentParser(description="PIE_Bench Conditional Generation Sweep")
    parser.add_argument("--model_id", type=str, required=True, choices=["sd15", "sd21", "sdxl", "flux"])
    parser.add_argument("--start_strength", type=float, default=0.85,
                        help="How much noise to add to the input image initially (e.g. 0.85)")
    parser.add_argument("--swap_strength", type=float, default=0.60,
                        help="The strength at which we drop the source prompt and switch to target prompt")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="./results/image_editing", help="Where to save the generated images")
    return parser.parse_args()

def get_model_path(model_id: str) -> str:
    paths = {
        "sd15": "runwayml/stable-diffusion-v1-5",
        "sd21": "sd2-community/stable-diffusion-2-1",
        "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
        "flux": "black-forest-labs/FLUX.1-dev"
    }
    return paths[model_id]

# Prevents the DataLoader from trying to auto-tensorize differently sized PIL images
def custom_collate_fn(batch):
    return {
        'id': [item['id'] for item in batch],
        'image': [item['image'] for item in batch], 
        'source_prompt': [item['source_prompt'] for item in batch],
        'target_prompt': [item['target_prompt'] for item in batch]
    }

def main():
    args = parse_args()
    
    accelerator = Accelerator()
    device = accelerator.device
    accelerator.print(f"Starting Conditional Sweep for {args.model_id}.")
    accelerator.print(f"Start Strength: {args.start_strength} | Swap Strength: {args.swap_strength}")

    model_path = get_model_path(args.model_id)
    is_flux = args.model_id == "flux"
    dtype = torch.bfloat16 if is_flux else torch.float16

    # Load Img2Img Pipelines!
    if is_flux:
        pipe = FluxImg2ImgPipeline.from_pretrained(model_path, torch_dtype=dtype)
        pipe.vae.enable_slicing()
        pipe._callback_tensor_inputs = ["latents", "prompt_embeds", "pooled_prompt_embeds", "guidance"]
    elif args.model_id == "sdxl":
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(model_path, torch_dtype=dtype, use_safetensors=True)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.upcast_vae()
    else:
        # SD 1.5 and SD 2.1
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_path, torch_dtype=torch.float32, use_safetensors=True)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    
    pipe.safety_checker = None
    pipe = accelerator.prepare(pipe)
    pipe = pipe.to(device)

    subset_names = [
        '0_random_140', '1_change_object_80', '2_add_object_80', 
        '3_delete_object_80', '4_change_attribute_content_40', 
        '5_change_attribute_pose_40', '6_change_attribute_color_40', 
        '7_change_attribute_material_40', '8_change_background_80', 
        '9_change_style_80'
    ]

    # Initialize our new callback handler
    snb_handler = SnB_cond(start_strength=args.start_strength, swap_strength=args.swap_strength)

    for subset in subset_names:
        accelerator.print(f"Processing subset: {subset}")
        dataset = load_dataset("UB-CVML-Group/PIE_Bench_pp", subset, split="V1")
        
        dataloader = DataLoader(
            dataset, 
            batch_size=args.batch_size, 
            shuffle=False, 
            num_workers=4, 
            collate_fn=custom_collate_fn # Use the custom collate!
        )
        dataloader = accelerator.prepare(dataloader)

        subset_out_dir = Path(args.output_dir) / args.model_id / f"SDE_{args.start_strength:.2f}_SnB_{args.swap_strength:.2f}" / subset
        if accelerator.is_main_process:
            (subset_out_dir / "target").mkdir(parents=True, exist_ok=True)
        accelerator.wait_for_everyone()

        for i, batch in enumerate(dataloader):
            image_ids = batch['id']
            input_images = batch['image']
            source_prompts = batch['source_prompt']
            
            target_prompts = [
                prompt.replace('[', '').replace(']', '').strip() 
                for prompt in batch['target_prompt']
            ]

            print(f"Source Prompts: {source_prompts}")
            print(f"Target Prompts: {target_prompts}")
            
            current_bs = len(source_prompts)

            # Update the target prompt dynamically. This also resets _has_swapped!
            snb_handler.target_prompt = target_prompts

            with torch.no_grad():
                if args.start_strength == args.swap_strength:
                    # SDEdit
                    print(f"SDEdit at strength {args.start_strength}")
                    active_prompt = target_prompts
                    active_callback = None
                    active_kwargs = None
                else:
                    # SnB-cond
                    print(f"SnB-cond at strength {args.start_strength} with swap at {args.swap_strength}")
                    active_prompt = source_prompts
                    active_callback = snb_handler.my_callback

                    if isinstance(pipe, StableDiffusionXLImg2ImgPipeline):
                        active_kwargs = ['latents', 'prompt_embeds', 'add_text_embeds']
                    elif isinstance(pipe, StableDiffusionImg2ImgPipeline):
                        active_kwargs = ['latents', 'prompt_embeds']
                    elif isinstance(pipe, FluxImg2ImgPipeline):
                        active_kwargs = ["latents", "prompt_embeds", "pooled_prompt_embeds"]

                images = pipe(
                    prompt=active_prompt,
                    image=input_images,
                    strength=args.start_strength,
                    callback_on_step_end=active_callback,
                    callback_on_step_end_tensor_inputs=active_kwargs
                ).images
            
            for i in range(current_bs):
                sample_id = str(image_ids[i])
                images[i].save(subset_out_dir / "target" / f"{sample_id}.png")

    accelerator.print("Sweep complete!")

if __name__ == "__main__":
    main()