import argparse
from pathlib import Path
import torch
from accelerate import Accelerator
from datasets import load_dataset
from torch.utils.data import DataLoader
from diffusers import (
    DiffusionPipeline, 
    StableDiffusionPipeline, 
    StableDiffusionXLPipeline,
    FluxPipeline,
    DDIMScheduler
)

from SnB import SnB 

def parse_args():
    parser = argparse.ArgumentParser(description="PIE_Bench Co-generation Slurm Sweep")
    parser.add_argument("--model_id", type=str, required=True, 
                        choices=["sd15", "sd21", "sdxl", "flux"],
                        help="Which model architecture to run")
    parser.add_argument("--split_point", type=float, default=0.15,
                        help="Timestep ratio to branch the trajectory (e.g., 0.15). Use -1.0 for completely independent baseline (no shared noise).")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size per GPU")
    parser.add_argument("--output_dir", type=str, default="./results/interleaved_cogen",
                        help="Root directory for saving images")
    return parser.parse_args()

def get_model_path(model_id: str) -> str:
    paths = {
        "sd15": "runwayml/stable-diffusion-v1-5",
        "sd21": "sd2-community/stable-diffusion-2-1",
        "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
        "flux": "black-forest-labs/FLUX.1-dev"
    }
    return paths[model_id]

def main():
    args = parse_args()
    
    accelerator = Accelerator()
    device = accelerator.device
    
    if args.split_point < 0.0:
        accelerator.print(f"Starting INDEPENDENT BASELINE for {args.model_id} (No shared noise)")
    else:
        accelerator.print(f"Starting sweep for {args.model_id} at split {args.split_point}")

    model_path = get_model_path(args.model_id)
    is_flux = args.model_id == "flux"
    dtype = torch.bfloat16 if is_flux else torch.float16

    if is_flux:
        pipe = FluxPipeline.from_pretrained(model_path, torch_dtype=dtype)
        pipe.vae.enable_slicing()
        pipe._callback_tensor_inputs = ["latents", "prompt_embeds", "pooled_prompt_embeds", "text_ids", "latent_image_ids", "guidance"]
    elif "sd" in args.model_id:
        if args.model_id == "sdxl":
            pipe = StableDiffusionXLPipeline.from_pretrained(model_path, torch_dtype=dtype, use_safetensors=True)
        else:
            dtype = torch.float32
            pipe = DiffusionPipeline.from_pretrained(model_path, torch_dtype=dtype, use_safetensors=True)
    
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

    # Only initialize the SnB callback if we aren't running the independent baseline
    if args.split_point >= 0.0:
        SnB_prompt_change = SnB(split_point=args.split_point)

    for subset in subset_names:
        accelerator.print(f"Processing subset: {subset}")
        dataset = load_dataset("UB-CVML-Group/PIE_Bench_pp", subset, split="V1")
        
        dataset.set_format(type='torch', columns=['id', 'source_prompt', 'target_prompt'])
        
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        dataloader = accelerator.prepare(dataloader)

        dir_split_name = "independent" if args.split_point < 0.0 else f"split_{args.split_point}"
        subset_out_dir = Path(args.output_dir) / args.model_id / dir_split_name / subset
        
        if accelerator.is_main_process:
            (subset_out_dir / "source").mkdir(parents=True, exist_ok=True)
            (subset_out_dir / "target").mkdir(parents=True, exist_ok=True)
        accelerator.wait_for_everyone()

        for batch in dataloader:
            image_ids = batch['id']
            source_prompts = batch['source_prompt']
            target_prompts = batch['target_prompt']
            target_prompts = [
                        prompt.replace('[', '').replace(']', '').strip() 
                        for prompt in target_prompts
                    ]
            
            print(f"Source Prompts: {source_prompts}")
            print(f"Target Prompts: {target_prompts}")
            current_bs = len(source_prompts)

            with torch.no_grad():
                if args.split_point < 0.0:
                    # BASELINE: Completely Independent Noise
                    combined_prompts = source_prompts + target_prompts
                    images = pipe(combined_prompts).images
                
                else:
                    # SnB: Shared Noise & Split Trajectory
                    SnB_prompt_change.split_prompt = target_prompts

                    if isinstance(pipe, StableDiffusionXLPipeline):
                        images = pipe(source_prompts,
                                    callback_on_step_end=SnB_prompt_change.my_callback,
                                    callback_on_step_end_tensor_inputs=['latents', 'prompt_embeds', 'add_text_embeds', 'add_time_ids']).images 
                    
                    
                    elif isinstance(pipe, StableDiffusionPipeline):
                        images = pipe(source_prompts,
                                    callback_on_step_end=SnB_prompt_change.my_callback,
                                    callback_on_step_end_tensor_inputs=['latents', 'prompt_embeds', 'negative_prompt_embeds']).images 
                    
                    elif isinstance(pipe, FluxPipeline):
                        images = pipe(source_prompts,
                                    callback_on_step_end=SnB_prompt_change.my_callback,
                                    callback_on_step_end_tensor_inputs=["latents", "prompt_embeds", "pooled_prompt_embeds", "guidance"]).images 
                
                    SnB_prompt_change._has_swapped = False
            
            orig_images = images[:current_bs]
            mod_images = images[current_bs:]

            for i in range(current_bs):
                sample_id = str(image_ids[i].item() if torch.is_tensor(image_ids[i]) else image_ids[i])
                
                orig_images[i].save(subset_out_dir / "source" / f"{sample_id}.png")
                mod_images[i].save(subset_out_dir / "target" / f"{sample_id}.png")

    accelerator.print("Sweep complete!")

if __name__ == "__main__":
    main()