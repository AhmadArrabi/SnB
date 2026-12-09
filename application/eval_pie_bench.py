import argparse
import json
from pathlib import Path
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from PIL import Image
from tqdm.auto import tqdm

# TorchMetrics
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics import MeanSquaredError

# HuggingFace
from transformers import CLIPProcessor, CLIPModel

class PIEComprehensiveDataset(Dataset):
    def __init__(self, hf_dataset, exp_dir, subset):
        self.hf_dataset = hf_dataset
        self.subset_dir = Path(exp_dir) / subset
        
        self.is_interleaved = (self.subset_dir / "source").exists()
        
        self.transform = transforms.Compose([
            transforms.Resize((512, 512), antialias=True),
            transforms.ToTensor() # Scales to [0, 1]
        ])

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        sample_id = str(item['id'])
        
        real_img = self.transform(item['image'].convert('RGB'))
        src_prompt = item['source_prompt']
        tgt_prompt = item['target_prompt'].replace('[', '').replace(']', '').strip()
        
        data = {
            'sample_id': sample_id,
            'real_img': real_img,
            'src_prompt': src_prompt,
            'tgt_prompt': tgt_prompt,
            'is_interleaved': self.is_interleaved
        }
        
        gen_tgt_path = self.subset_dir / "target" / f"{sample_id}.png"
        data['gen_tgt_img'] = self.transform(Image.open(gen_tgt_path).convert('RGB')) if gen_tgt_path.exists() else torch.zeros_like(real_img)
        
        if self.is_interleaved:
            gen_src_path = self.subset_dir / "source" / f"{sample_id}.png"
            data['gen_src_img'] = self.transform(Image.open(gen_src_path).convert('RGB')) if gen_src_path.exists() else torch.zeros_like(real_img)
            
        return data
    
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", type=str, required=True, help="Path to the specific experiment folder")
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.backends.cudnn.enabled = False
    exp_dir = Path(args.exp_dir)
    
    print(f"Starting Evaluation for: {exp_dir}")

    global_fid_tgt = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    global_fid_src = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    
    global_fid_cons = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    
    lpips = LearnedPerceptualImagePatchSimilarity(net_type='vgg').to(device)
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    mse = MeanSquaredError().to(device)
    
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device)
    
    clip_normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
    clip_resize = transforms.Resize((224, 224), antialias=True)

    global_batches = 0
    g_metrics = {
        "TGT_PSNR": 0.0, "TGT_MSE": 0.0, "TGT_LPIPS": 0.0, "TGT_CLIP": 0.0, "TGT_IQA_TGT_over_SRC": 0.0,
        "SRC_PSNR": 0.0, "SRC_MSE": 0.0, "SRC_LPIPS": 0.0, "SRC_CLIP": 0.0, "SRC_IQA_SRC_over_TGT": 0.0,
        # NEW: Consistency accumulators
        "CONS_PSNR": 0.0, "CONS_MSE": 0.0, "CONS_LPIPS": 0.0
    }
    has_interleaved = False

    subset_names = [
        '0_random_140', '1_change_object_80', '2_add_object_80', 
        '3_delete_object_80', '4_change_attribute_content_40', 
        '5_change_attribute_pose_40', '6_change_attribute_color_40', 
        '7_change_attribute_material_40', '8_change_background_80', 
        '9_change_style_80'
    ]

    results_dict = {}

    for subset in subset_names:
        subset_gen_dir = exp_dir / subset
        if not subset_gen_dir.exists():
            continue
            
        print(f"Evaluating Subset: {subset}")
        hf_data = load_dataset("UB-CVML-Group/PIE_Bench_pp", subset, split="V1")
        dataset = PIEComprehensiveDataset(hf_data, exp_dir, subset)
        
        # Reduced num_workers to 2 to prevent shared memory Bus Errors
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

        subset_fid_tgt = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
        subset_fid_src = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
        # NEW: Subset Consistency FID
        subset_fid_cons = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
        
        subset_metrics = {
            "TGT_CLIP": 0.0, "TGT_IQA": 0.0,
            "SRC_CLIP": 0.0, "SRC_IQA": 0.0
        }
        subset_batches = 0

        for batch in tqdm(dataloader, leave=False):
            real_img = batch['real_img'].to(device)
            gen_tgt = batch['gen_tgt_img'].to(device)
            is_interleaved = batch['is_interleaved'][0].item()
            if is_interleaved:
                has_interleaved = True
                
            src_prompts = batch['src_prompt']
            tgt_prompts = batch['tgt_prompt']
            
            real_uint8 = (real_img * 255).clamp(0, 255).to(torch.uint8)
            real_lpips = real_img * 2.0 - 1.0
            gen_tgt_uint8 = (gen_tgt * 255).clamp(0, 255).to(torch.uint8)

            with torch.no_grad():
                # --- Pixel & Perceptual ---
                g_metrics["TGT_PSNR"] += psnr(gen_tgt, real_img).item()
                g_metrics["TGT_MSE"] += mse(gen_tgt, real_img).item()
                g_metrics["TGT_LPIPS"] += lpips(gen_tgt * 2.0 - 1.0, real_lpips).item()
                
                # --- FID ---
                subset_fid_tgt.update(real_uint8, real=True)
                subset_fid_tgt.update(gen_tgt_uint8, real=False)
                global_fid_tgt.update(real_uint8, real=True)
                global_fid_tgt.update(gen_tgt_uint8, real=False)
                
                pixel_values_tgt = clip_normalize(clip_resize(gen_tgt))
                
                text_inputs_tgt = clip_processor(text=tgt_prompts, return_tensors="pt", padding=True).to(device)
                text_inputs_src = clip_processor(text=src_prompts, return_tensors="pt", padding=True).to(device)
                
                out_tgt_vs_tgt = clip_model(pixel_values=pixel_values_tgt, **text_inputs_tgt)
                out_tgt_vs_src = clip_model(pixel_values=pixel_values_tgt, **text_inputs_src)
                
                logits_tgt_vs_tgt = out_tgt_vs_tgt.logits_per_image.diag()
                logits_tgt_vs_src = out_tgt_vs_src.logits_per_image.diag()
                
                b_clip_tgt = torch.clamp(logits_tgt_vs_tgt, min=0.0).mean().item()
                
                logits_stacked_tgt = torch.stack([logits_tgt_vs_tgt, logits_tgt_vs_src], dim=1)
                probs_tgt = logits_stacked_tgt.softmax(dim=1)
                b_iqa_tgt = probs_tgt[:, 0].mean().item()
                
                subset_metrics["TGT_CLIP"] += b_clip_tgt
                g_metrics["TGT_CLIP"] += b_clip_tgt
                subset_metrics["TGT_IQA"] += b_iqa_tgt
                g_metrics["TGT_IQA_TGT_over_SRC"] += b_iqa_tgt

                if is_interleaved:
                    gen_src = batch['gen_src_img'].to(device)
                    gen_src_uint8 = (gen_src * 255).clamp(0, 255).to(torch.uint8)
                    gen_src_lpips = gen_src * 2.0 - 1.0
                    
                    g_metrics["SRC_PSNR"] += psnr(gen_src, real_img).item()
                    g_metrics["SRC_MSE"] += mse(gen_src, real_img).item()
                    g_metrics["SRC_LPIPS"] += lpips(gen_src_lpips, real_lpips).item()
                    
                    subset_fid_src.update(real_uint8, real=True)
                    subset_fid_src.update(gen_src_uint8, real=False)
                    global_fid_src.update(real_uint8, real=True)
                    global_fid_src.update(gen_src_uint8, real=False)
                    
                    g_metrics["CONS_PSNR"] += psnr(gen_tgt, gen_src).item()
                    g_metrics["CONS_MSE"] += mse(gen_tgt, gen_src).item()
                    g_metrics["CONS_LPIPS"] += lpips(gen_tgt * 2.0 - 1.0, gen_src_lpips).item()
                    
                    subset_fid_cons.update(gen_src_uint8, real=True)
                    subset_fid_cons.update(gen_tgt_uint8, real=False)
                    global_fid_cons.update(gen_src_uint8, real=True)
                    global_fid_cons.update(gen_tgt_uint8, real=False)
                
                    pixel_values_src = clip_normalize(clip_resize(gen_src))
                    
                    out_src_vs_src = clip_model(pixel_values=pixel_values_src, **text_inputs_src)
                    out_src_vs_tgt = clip_model(pixel_values=pixel_values_src, **text_inputs_tgt)
                    
                    logits_src_vs_src = out_src_vs_src.logits_per_image.diag()
                    logits_src_vs_tgt = out_src_vs_tgt.logits_per_image.diag()
                    
                    b_clip_src = torch.clamp(logits_src_vs_src, min=0.0).mean().item()
                    
                    logits_stacked_src = torch.stack([logits_src_vs_src, logits_src_vs_tgt], dim=1)
                    probs_src = logits_stacked_src.softmax(dim=1)
                    b_iqa_src = probs_src[:, 0].mean().item()
                    
                    subset_metrics["SRC_CLIP"] += b_clip_src
                    g_metrics["SRC_CLIP"] += b_clip_src
                    subset_metrics["SRC_IQA"] += b_iqa_src
                    g_metrics["SRC_IQA_SRC_over_TGT"] += b_iqa_src

            subset_batches += 1
            global_batches += 1

        if subset_batches > 0:
            results_dict[subset] = {
                "TGT_FID": subset_fid_tgt.compute().item(),
                "TGT_CLIP": subset_metrics["TGT_CLIP"] / subset_batches,
                "TGT_IQA_TGT_over_SRC": subset_metrics["TGT_IQA"] / subset_batches
            }
            if has_interleaved:
                results_dict[subset].update({
                    "SRC_FID": subset_fid_src.compute().item(),
                    "SRC_CLIP": subset_metrics["SRC_CLIP"] / subset_batches,
                    "SRC_IQA_SRC_over_TGT": subset_metrics["SRC_IQA"] / subset_batches,
                    # NEW: Save Subset Consistency FID
                    "CONS_FID": subset_fid_cons.compute().item()
                })

    if global_batches > 0:
        results_dict["GLOBAL_DATASET"] = {
            "TGT_FID": global_fid_tgt.compute().item(),
            "TGT_LPIPS": g_metrics["TGT_LPIPS"] / global_batches,
            "TGT_PSNR": g_metrics["TGT_PSNR"] / global_batches,
            "TGT_MSE": g_metrics["TGT_MSE"] / global_batches,
            "TGT_CLIP": g_metrics["TGT_CLIP"] / global_batches,
            "TGT_IQA_TGT_over_SRC": g_metrics["TGT_IQA_TGT_over_SRC"] / global_batches
        }
        
        if has_interleaved:
            results_dict["GLOBAL_DATASET"].update({
                "SRC_FID": global_fid_src.compute().item(),
                "SRC_LPIPS": g_metrics["SRC_LPIPS"] / global_batches,
                "SRC_PSNR": g_metrics["SRC_PSNR"] / global_batches,
                "SRC_MSE": g_metrics["SRC_MSE"] / global_batches,
                "SRC_CLIP": g_metrics["SRC_CLIP"] / global_batches,
                "SRC_IQA_SRC_over_TGT": g_metrics["SRC_IQA_SRC_over_TGT"] / global_batches,
                # NEW: Save Global Consistency Metrics
                "CONS_FID": global_fid_cons.compute().item(),
                "CONS_LPIPS": g_metrics["CONS_LPIPS"] / global_batches,
                "CONS_PSNR": g_metrics["CONS_PSNR"] / global_batches,
                "CONS_MSE": g_metrics["CONS_MSE"] / global_batches
            })

    out_file = exp_dir / "evaluation_metrics.json"
    with open(out_file, "w") as f:
        json.dump(results_dict, f, indent=4)
        
    print(f"Saved metrics to {out_file}")

if __name__ == "__main__":
    main()