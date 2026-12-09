import argparse
import os
from pathlib import Path
from typing import List, Optional
import torch
from accelerate import Accelerator
from datasets import load_dataset
from torch.utils.data import DataLoader
from diffusers import FluxPipeline, FluxImg2ImgPipeline
from SnB import SnB_couple

def parse_args():
    parser = argparse.ArgumentParser(description="PIE-Bench++ Multi-LoRA Trajectory Coupling & Decoupling")
    
    # Standard Generation Args
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--output_dir", type=str, default="./results/style_coupling_qualitative")
    
    # Dynamic LoRA Loading
    parser.add_argument("--lora_paths", nargs='+', type=str, required=True, help="HF Hub paths or local paths to LoRAs")
    parser.add_argument("--all_adapters", nargs='+', type=str, required=True, help="Names to assign to the loaded LoRAs")
    
    # Dynamic SnB Schedule
    parser.add_argument("--split_points", nargs='+', type=float, required=True, help="Ratios at which to switch LoRAs")
    parser.add_argument("--target_adapters", nargs='+', type=str, required=True, help="Adapter to activate at each split point")
    
    # Prompting
    parser.add_argument("--trigger_words", type=str, default="", help="Global trigger words to append")
    
    return parser.parse_args()


def main():
    args = parse_args()
    accelerator = Accelerator()
    device = accelerator.device
    
    if len(args.split_points) != len(args.target_adapters):
        raise ValueError("Number of split points must match number of target adapters.")
    if len(args.lora_paths) != len(args.all_adapters):
        raise ValueError("Number of LoRA paths must match number of adapter names.")

    schedule_str = "_".join([f"{s}-{a}" for s, a in zip(args.split_points, args.target_adapters)])
    accelerator.print(f"Starting PIE-Bench++ Style Sweep | Schedule: {schedule_str}")

    base_path = "black-forest-labs/FLUX.1-dev"
    accelerator.print("Loading Base FLUX Model...")
    
    # Standard Text-to-Image Pipeline
    pipe_t2i = FluxPipeline.from_pretrained(base_path, torch_dtype=torch.bfloat16)
    pipe_t2i.vae.enable_slicing()
    
    pipe_i2i = FluxImg2ImgPipeline(
        transformer=pipe_t2i.transformer,
        scheduler=pipe_t2i.scheduler,
        vae=pipe_t2i.vae,
        text_encoder=pipe_t2i.text_encoder,
        text_encoder_2=pipe_t2i.text_encoder_2,
        tokenizer=pipe_t2i.tokenizer,
        tokenizer_2=pipe_t2i.tokenizer_2,
    )

    accelerator.print("Loading LoRA adapters...")
    for path, name in zip(args.lora_paths, args.all_adapters):
        pipe_t2i.load_lora_weights(path, adapter_name=name)
    
    pipe_t2i.safety_checker = None
    pipe_i2i.safety_checker = None
    
    pipe_t2i = accelerator.prepare(pipe_t2i)
    pipe_t2i = pipe_t2i.to(device)
    pipe_i2i = pipe_i2i.to(device)

    snb_handler = SnB_couple(
        split_points=args.split_points, 
        target_adapters=args.target_adapters,
        all_adapters=args.all_adapters
    )

    subset_name = '9_change_style_80'
    dataset = load_dataset("UB-CVML-Group/PIE_Bench_pp", subset_name, split="V1")
    dataset.set_format(type='torch', columns=['id', 'source_prompt'])
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    dataloader = accelerator.prepare(dataloader)

    subset_out_dir = Path(args.output_dir) / f"schedule_{schedule_str}" / subset_name
    if accelerator.is_main_process:
        subset_out_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    for batch in dataloader:
        image_ids = batch['id']
        raw_prompts = batch['source_prompt']
        
        if args.trigger_words:
            generation_prompts = [f"{p}, {args.trigger_words}" for p in raw_prompts]
        else:
            generation_prompts = raw_prompts

        for adapter_name in args.all_adapters:
            # Activate only the target adapter
            weights = [1.0 if a == adapter_name else 0.0 for a in args.all_adapters]
            pipe_t2i.set_adapters(args.all_adapters, adapter_weights=weights)
            
            with torch.no_grad():
                pure_images = pipe_t2i(
                    prompt=generation_prompts,
                    num_inference_steps=args.num_inference_steps,
                ).images
                
            for i, img in enumerate(pure_images):
                sample_id = str(image_ids[i].item() if torch.is_tensor(image_ids[i]) else image_ids[i])
                img.save(subset_out_dir / f"{sample_id}_pure_{adapter_name}.png")

        pipe_t2i.set_adapters(args.all_adapters, adapter_weights=[0.0] * len(args.all_adapters))
        snb_handler.reset_stage()

        with torch.no_grad():
            coupled_images = pipe_t2i(
                prompt=generation_prompts,
                num_inference_steps=args.num_inference_steps,
                callback_on_step_end=snb_handler.my_callback,
                callback_on_step_end_tensor_inputs=["latents"]
            ).images

        for i, img in enumerate(coupled_images):
            sample_id = str(image_ids[i].item() if torch.is_tensor(image_ids[i]) else image_ids[i])
            img.save(subset_out_dir / f"{sample_id}_coupled_AB.png")

        first_split = args.split_points[0]
        decouple_strength = 1.0 - first_split 

        for adapter_name in args.all_adapters:
            weights = [1.0 if a == adapter_name else 0.0 for a in args.all_adapters]
            pipe_i2i.set_adapters(args.all_adapters, adapter_weights=weights)
            
            with torch.no_grad():
                decoupled_images = pipe_i2i(
                    prompt=generation_prompts,
                    image=coupled_images, # Feed the A+B generated images back in!
                    strength=decouple_strength,
                    num_inference_steps=args.num_inference_steps,
                ).images

            for i, img in enumerate(decoupled_images):
                sample_id = str(image_ids[i].item() if torch.is_tensor(image_ids[i]) else image_ids[i])
                img.save(subset_out_dir / f"{sample_id}_decoupled_{adapter_name}.png")

    accelerator.print("Sweep Complete.")

if __name__ == "__main__":
    main()