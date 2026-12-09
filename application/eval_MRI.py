import argparse
import os
import json
from pathlib import Path
from itertools import combinations
import torch
from torchvision import transforms
from PIL import Image
from tqdm.auto import tqdm
from collections import defaultdict

# TorchMetrics
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics import MeanSquaredError

# HuggingFace
from transformers import CLIPProcessor, CLIPModel

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Medical SnB Results")
    parser.add_argument("--results_dir", type=str, default="./results/medical_snb", 
                        help="Path to generated results")
    parser.add_argument("--real_dir", type=str, default="./data/roco_filtered", 
                        help="Path to real original images for FID distribution")
    parser.add_argument("--batch_size", type=int, default=32, 
                        help="Batch size for faster GPU inference")
    return parser.parse_args()

def chunked_iterable(iterable, size):
    for i in range(0, len(iterable), size):
        yield iterable[i:i + size]

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.enabled = False
    
    results_root = Path(args.results_dir)
    if not results_root.exists():
        print(f"Error: Could not find {results_root}")
        return
    
    print("Loading Models to VRAM...")
    clip_processor = CLIPProcessor.from_pretrained("flaviagiammarino/pubmed-clip-vit-base-patch32")
    clip_model = CLIPModel.from_pretrained("flaviagiammarino/pubmed-clip-vit-base-patch32").to(device)

    print(f"Indexing ground truth images from {args.real_dir}...")
    real_img_paths = {}
    real_root = Path(args.real_dir)
    if real_root.exists():
        for p in real_root.rglob("*.*"):
            if p.suffix.lower() in ['.jpg', '.png', '.jpeg']:
                real_img_paths[p.stem] = p

    master_results = {}

    for split_dir in sorted(results_root.iterdir()):
        if not split_dir.is_dir() or not split_dir.name.startswith("split_"):
            continue
            
        split_name = split_dir.name
        master_results[split_name] = {}
        print(f"\nEvaluating {split_name}...")
        
        for cat_dir in sorted(split_dir.iterdir()):
            if not cat_dir.is_dir():
                continue
                
            cat_name = cat_dir.name
            cat_metrics = defaultdict(float)
            cat_counts = defaultdict(int)
            
            fid_calculators = {}
            real_images_added = defaultdict(bool)
            
            cons_mse = MeanSquaredError().to(device)
            cons_psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
            cons_lpips = LearnedPerceptualImagePatchSimilarity(net_type='vgg').to(device)
            
            sample_dirs = [d for d in cat_dir.iterdir() if d.is_dir()]
            
            for batch_dirs in tqdm(list(chunked_iterable(sample_dirs, args.batch_size)), desc=cat_name, leave=False):
                batch_clip_prompts, batch_clip_imgs, batch_clip_mods = [], [], []
                batch_fid_fakes, batch_fid_reals = defaultdict(list), defaultdict(list)
                batch_cons_img1, batch_cons_img2 = [], []

                for sample_dir in batch_dirs:
                    roco_id = sample_dir.name
                    prompts_file = sample_dir / "prompts.txt"
                    if not prompts_file.exists():
                        print(f"Warning: didn't find prompts.txt in {prompts_file} skipping")
                        continue
                        
                    # Parse prompts mapping
                    prompts = {}
                    with open(prompts_file, "r", encoding="utf-8") as f:
                        for line in f:
                            if ":" in line:
                                mod, pr = line.split(":", 1)
                                prompts[mod.strip()] = pr.strip()
                                
                    # Load generated images
                    gen_tensors = {}
                    for mod, prompt in prompts.items():
                        img_path = sample_dir / f"{mod}.png"
                        if img_path.exists():
                            try:
                                pil_img = Image.open(img_path).convert("RGB")
                                tensor_img = transforms.ToTensor()(pil_img).unsqueeze(0)
                                gen_tensors[mod] = tensor_img
                                
                                batch_clip_prompts.append(prompt)
                                batch_clip_imgs.append(pil_img)
                                batch_clip_mods.append(mod)
                                
                                batch_fid_fakes[mod].append((tensor_img * 255).clamp(0, 255).to(torch.uint8))
                            except Exception:
                                pass
                                
                    # Load ground truth for FID mapping
                    real_img_path = real_img_paths.get(roco_id)
                    if real_img_path:
                        try:
                            real_pil = Image.open(real_img_path).convert("RGB").resize((512, 512), Image.LANCZOS)
                            real_uint8 = (transforms.ToTensor()(real_pil).unsqueeze(0) * 255).clamp(0, 255).to(torch.uint8)
                            for mod in gen_tensors.keys():
                                batch_fid_reals[mod].append(real_uint8)
                        except Exception:
                            pass
                            
                    # Prepare pairwise combinations for consistency (Single number per metric)
                    mods = list(gen_tensors.keys())
                    for m1, m2 in combinations(mods, 2):
                        batch_cons_img1.append(gen_tensors[m1])
                        batch_cons_img2.append(gen_tensors[m2])

                # --- Execute Batched Inference ---
                
                # 1. PubMed-CLIP
                if batch_clip_imgs:
                    inputs = clip_processor(
                        text=batch_clip_prompts, images=batch_clip_imgs, 
                        return_tensors="pt", padding=True, truncation=True, max_length=77
                    ).to(device)
                    
                    with torch.no_grad():
                        scores = clip_model(**inputs).logits_per_image.diag()
                        
                    for mod, score in zip(batch_clip_mods, scores):
                        cat_metrics[f"{mod}_PubMedCLIP"] += score.item()
                        cat_counts[f"{mod}_PubMedCLIP"] += 1

                # 2. FID 
                for mod, fakes in batch_fid_fakes.items():
                    if mod not in fid_calculators:
                        fid_calculators[mod] = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
                    fid_calculators[mod].update(torch.cat(fakes, dim=0).to(device), real=False)
                    
                for mod, reals in batch_fid_reals.items():
                    fid_calculators[mod].update(torch.cat(reals, dim=0).to(device), real=True)
                    real_images_added[mod] = True

                # 3. Pairwise Consistency
                if batch_cons_img1:
                    t1 = torch.cat(batch_cons_img1, dim=0).to(device)
                    t2 = torch.cat(batch_cons_img2, dim=0).to(device)
                    
                    with torch.no_grad():
                        cons_mse.update(t1, t2)
                        cons_psnr.update(t1, t2)
                        cons_lpips.update(t1 * 2.0 - 1.0, t2 * 2.0 - 1.0)
                        cat_counts["CONS"] += t1.shape[0]

            # --- Aggregate & Save Results ---
            cat_result = {}
            for key, total in cat_metrics.items():
                if cat_counts[key] > 0:
                    cat_result[key] = total / cat_counts[key]
            
            if cat_counts["CONS"] > 0:
                cat_result["CONS_MSE"] = cons_mse.compute().item()
                cat_result["CONS_PSNR"] = cons_psnr.compute().item()
                cat_result["CONS_LPIPS"] = cons_lpips.compute().item()
                    
            for mod, fid_calc in fid_calculators.items():
                if real_images_added.get(mod, False):
                    try:
                        cat_result[f"{mod}_FID"] = fid_calc.compute().item()
                    except Exception:
                        cat_result[f"{mod}_FID"] = -1.0
                else:
                    cat_result[f"{mod}_FID"] = -1.0 
                    
            master_results[split_name][cat_name] = cat_result

        out_path = results_root / "medical_evaluation_metrics.json"
        with open(out_path, "w") as f:
            json.dump(master_results, f, indent=4)
            
    print(f"\nDone. JSON dumped to {out_path}")

if __name__ == "__main__":
    main()