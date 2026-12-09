import argparse
import os
import json
import re
from pathlib import Path
import torch
from accelerate import Accelerator
from diffusers import DiffusionPipeline, DDIMScheduler

from SnB import SnB_Medical 

def parse_args():
    parser = argparse.ArgumentParser(description="Medical SnB Co-generation Sweep")
    parser.add_argument("--split_point", type=float, default=0.05,
                        help="Timestep ratio to branch the trajectory (e.g., 0.4)")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Source batch size (Note: VRAM usage multiplies at split point)")
    parser.add_argument("--registry", type=str, default="data/roco_filtered/metadata_processed.json",
                        help="Path to the processed JSON registry")
    parser.add_argument("--output_dir", type=str, default="./results/medical_snb",
                        help="Root directory for saving images")
    return parser.parse_args()

def chunked_iterable(iterable, size):
    """Simple batch generator for our JSON list"""
    for i in range(0, len(iterable), size):
        yield iterable[i:i + size]

def extract_modality(prompt):
    """
    Scans the prompt and extracts the core MRI modality.
    Returns the uppercase string (e.g., 'T1') or None if not found.
    """
    modalities = ["T1", "T2", "FLAIR", "DWI", "PD"]
    for mod in modalities:
        if re.search(r'\b' + mod + r'\b', prompt, re.IGNORECASE):
            return mod.upper()
    return None

def main():
    args = parse_args()
    
    accelerator = Accelerator()
    device = accelerator.device
    accelerator.print(f"Starting Medical SnB Sweep at split {args.split_point}")

    # Load the Medical Model
    dtype = torch.float32
    pipe = DiffusionPipeline.from_pretrained("Nihirc/Prompt2MedImage", torch_dtype=dtype, use_safetensors=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    
    pipe.safety_checker = None
    pipe = accelerator.prepare(pipe)
    pipe = pipe.to(device)

    with open(args.registry, "r", encoding="utf-8") as f:
        registry = json.load(f)

    # Group items by their clinical category
    categories = {}
    for item in registry:
        cat = item["category"]
        if "modified_captions" in item: 
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(item)

    SnB_handler = SnB_Medical(split_point=args.split_point)

    for cat_name, items in categories.items():
        accelerator.print(f"\nProcessing category: {cat_name} ({len(items)} samples)")
        
        cat_out_dir = Path(args.output_dir) / f"split_{args.split_point}" / cat_name
        if accelerator.is_main_process:
            cat_out_dir.mkdir(parents=True, exist_ok=True)
        accelerator.wait_for_everyone()

        for batch_idx, batch in enumerate(chunked_iterable(items, args.batch_size)):
            roco_ids = [item["filename"].replace(".png", "") for item in batch]
            
            emphasized_target_prompts = []
            for item in batch:
                emp_list = []
                for p in item["modified_captions"]:
                    mod = extract_modality(p)
                    if mod:
                        emp_list.append(f"{mod} {mod} {mod} {p}")
                    else:
                        emp_list.append(p)
                emphasized_target_prompts.append(emp_list)
            
            source_prompts = [emp_list[0] for emp_list in emphasized_target_prompts]
            
            SnB_handler.target_prompts = emphasized_target_prompts
            n_trajectories = len(emphasized_target_prompts[0])

            accelerator.print(f"  -> Batch {batch_idx+1}: Generating {len(source_prompts)} base images branching into {n_trajectories} each...")

            with torch.no_grad():
                if args.split_point < 0.0:
                    # baseline: Completely Independent Noise
                    flat_prompts = []
                    for emp_list in emphasized_target_prompts:
                        flat_prompts.extend(emp_list)
                        
                    images = pipe(
                        prompt=flat_prompts,
                        num_inference_steps=50
                    ).images
                else:
                    # SnB: Shared Noise & Split Trajectory
                    images = pipe(
                        prompt=source_prompts,
                        num_inference_steps=50,
                        callback_on_step_end=SnB_handler.my_callback,
                        callback_on_step_end_tensor_inputs=['latents', 'prompt_embeds']
                    ).images 
                    
                    SnB_handler._has_swapped = False

            for i, roco_id in enumerate(roco_ids):
                case_dir = cat_out_dir / roco_id
                case_dir.mkdir(exist_ok=True)
                
                start_idx = i * n_trajectories
                case_images = images[start_idx : start_idx + n_trajectories]
                
                for mod_idx, img in enumerate(case_images):
                    current_prompt = emphasized_target_prompts[i][mod_idx]
                    modality = extract_modality(current_prompt)
                    
                    filename = f"{modality}.png" if modality else f"mod_{mod_idx}.png"
                    
                    img.save(case_dir / filename)
                    
                with open(case_dir / "prompts.txt", "w", encoding="utf-8") as f:
                    for mod_idx, p in enumerate(emphasized_target_prompts[i]):
                        modality = extract_modality(p)
                        label = modality if modality else f"mod_{mod_idx}"
                        f.write(f"{label}: {p}\n")

    accelerator.print("\nMedical Sweep Complete!")

if __name__ == "__main__":
    main()