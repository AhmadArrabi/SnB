import os
import argparse
import random
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from diffusers import UNet2DModel, DDIMScheduler
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from pathlib import Path
from my_datasets import PolyMNIST
from models import ClfImg

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="./checkpoints/PolyMNIST/models")
    parser.add_argument("--classifier_dir", type=str, default="./checkpoints/PolyMNIST/clf")
    parser.add_argument("--fid_stats_path", type=str, default="./checkpoints/PolyMNIST/polymnist_real_fid_states.pt")
    parser.add_argument("--split_point", type=float, default=0.85, help="Strength of noise to add (0.0 to 1.0)")
    parser.add_argument("--anchor_modality", type=str, default="0")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="./results/PolyMNIST/conditional_eval")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible evaluation runs")
    parser.add_argument("--stats_dir", type=str, default="./results/PolyMNIST/stat_runs", help="Directory to save per-run JSON result files")
    return parser.parse_args()

def set_global_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def split_to_tag(split_point: float) -> str:
    return f"{split_point:.1f}".replace('.', 'p')

def ensure_classifiers_downloaded(classifier_dir):
    expected_files = [os.path.join(classifier_dir, f"pretrained_img_to_digit_clf_m{i}") for i in range(5)]
    if not all(os.path.exists(fp) for fp in expected_files):
        print(f"\nPretrained classifiers missing. Triggering MultiVae download...")
        try:
            from multivae.data.datasets.mmnist import MMNISTDataset
            data_path = str(Path(classifier_dir).parent)
            _ = MMNISTDataset(data_path=data_path, download=True, split="test")
        except ImportError: pass

@torch.no_grad()
def generate_conditional_snb_batch(unets, scheduler, split_point, clean_images, device):
    """
    Takes a batch of clean images, adds noise up to split_point, and denoises across all 5 modalities.
    """
    if not scheduler.timesteps.numel():
        scheduler.set_timesteps(50)
    
    split_index = int(len(scheduler.timesteps) * split_point)
    
    safe_index = min(split_index, len(scheduler.timesteps) - 1)
    init_timestep = scheduler.timesteps[safe_index]
    
    noise = torch.randn_like(clean_images)
    noisy_images = scheduler.add_noise(clean_images, noise, init_timestep)
    
    modality_latents = [noisy_images.clone() for _ in range(5)]
    
    for i in range(split_index, len(scheduler.timesteps)):
        t = scheduler.timesteps[i]
        for m in range(5):
            noise_pred = unets[m](modality_latents[m], t).sample
            modality_latents[m] = scheduler.step(noise_pred, t, modality_latents[m]).prev_sample
            
    return modality_latents

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_global_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.stats_dir, exist_ok=True)
    
    print(f"Loading 5 PolyMNIST UNets to {device}...")
    unet_paths = [
            os.path.join(args.model_dir, f"modality_0", "checkpoint_last", "unet"),
            os.path.join(args.model_dir, f"modality_1", "checkpoint_last", "unet"),
            os.path.join(args.model_dir, f"modality_2", "checkpoint_last", "unet"),
            os.path.join(args.model_dir, f"modality_3", "checkpoint_last", "unet"),
            os.path.join(args.model_dir, f"modality_4", "checkpoint_last", "unet")
        ]
    unets = [UNet2DModel.from_pretrained(p).to(device).eval() for p in unet_paths]
    scheduler = DDIMScheduler.from_pretrained(os.path.join(args.model_dir, "modality_0", "checkpoint_last", "scheduler"))
    scheduler.set_timesteps(50)
    
    ensure_classifiers_downloaded(args.classifier_dir)
    classifiers = []
    for i in range(5):
        clf = ClfImg().to(device).eval()
        clf.load_state_dict(torch.load(os.path.join(args.classifier_dir, f"pretrained_img_to_digit_clf_m{i}"), map_location=device))
        classifiers.append(clf)
    
    if not os.path.exists(args.fid_stats_path):
        raise FileNotFoundError(f"Missing precomputed FID stats at {args.fid_stats_path}. Run your precompute script first!")
    
    print(f"Loading precomputed real FID objects from {args.fid_stats_path}...")
    if not os.path.exists(args.fid_stats_path):
        raise FileNotFoundError(f"Missing precomputed FID stats at {args.fid_stats_path}.")
        
    fid_metrics = torch.load(args.fid_stats_path, map_location=device, weights_only=False)

    preprocess = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    
    test_loaders = []
    for m in range(5):
        dataset = PolyMNIST(mode='test', modality=m, channel_first=True, preprocess=preprocess, return_label=True)
        test_loaders.append(DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True))
    
    loaders_iter = [iter(dl) for dl in test_loaders]
    
    total_batches = args.num_samples // args.batch_size
    total_joint_coherent = 0
    total_absolute_accurate = 0
    
    print(f"\nStarting CONDITIONAL Generation & Evaluation: {args.num_samples} samples...")
    for batch_idx in tqdm(range(total_batches), desc="Evaluating Batches"):
        
        if args.anchor_modality.lower() == "random":
            anchor = random.choice(range(5))
        else:
            anchor = int(args.anchor_modality)
            
        try:
            clean_images, labels = next(loaders_iter[anchor])
        except StopIteration:
            # Refresh iterator if we run out of images in the test set
            loaders_iter[anchor] = iter(test_loaders[anchor])
            clean_images, labels = next(loaders_iter[anchor])
            
        clean_images = clean_images.to(device)
        labels = labels.to(device)

        generated_modalities = generate_conditional_snb_batch(
            unets, scheduler, args.split_point, clean_images, device
        )
        
        preds = []
        for m in range(5):
            gen_m_32x32 = generated_modalities[m]
            
            fake_uint8 = ((gen_m_32x32 + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
            fid_metrics[m].update(fake_uint8, real=False)
            
            gen_m_01 = (gen_m_32x32 + 1.0) / 2.0
            gen_m_28x28 = F.interpolate(gen_m_01, size=(28, 28), mode='bilinear', align_corners=False)
            
            logits = classifiers[m](gen_m_28x28)
            preds.append(torch.argmax(logits, dim=1))
        
        stacked_preds = torch.stack(preds)      #(5, B)
        
        matches_internal = (stacked_preds == stacked_preds[0]).all(dim=0)
        total_joint_coherent += matches_internal.sum().item()
        
        matches_truth = (stacked_preds == labels).all(dim=0)
        total_absolute_accurate += matches_truth.sum().item()
        
        #if batch_idx < 2:
        #    vis_list = [clean_images] + generated_modalities
        #    stacked_latents = torch.stack(vis_list) 
        #    grouped_latents = stacked_latents.permute(1, 0, 2, 3, 4).reshape(-1, 3, 32, 32)    
        #    save_path = os.path.join(args.output_dir, f"cond_vis_batch_{batch_idx}_split_{args.split_point}_anchor_{args.anchor_modality}.png")
        #    save_image(grouped_latents, save_path, nrow=6, normalize=True, value_range=(-1, 1))

    coherence_accuracy = total_joint_coherent / (total_batches * args.batch_size)
    absolute_accuracy = total_absolute_accurate / (total_batches * args.batch_size)
    
    print(f"\n{'='*50}")
    print(f"CONDITIONAL RESULTS | SPLIT {args.split_point} | ANCHOR {args.anchor_modality}")
    print(f"{'='*50}")
    print(f"Joint Coherence (All Match Each Other): {coherence_accuracy * 100:.2f}%")
    print(f"Absolute Accuracy (All Match True Label): {absolute_accuracy * 100:.2f}%")
    print(f"{'-'*50}")
    
    avg_fid = 0
    modality_fids = []
    for m in range(5):
        fid_score = fid_metrics[m].compute().item()
        avg_fid += fid_score
        modality_fids.append(fid_score)
        print(f"Modality {m} FID: {fid_score:.2f}")

    avg_fid_score = avg_fid / 5
    print(f"Average FID: {avg_fid_score:.2f}")
    print(f"{'='*50}")

    result = {
        "mode": "conditional",
        "split_point": float(args.split_point),
        "anchor_modality": str(args.anchor_modality),
        "seed": int(args.seed),
        "num_samples": int(args.num_samples),
        "batch_size": int(args.batch_size),
        "joint_coherence": float(coherence_accuracy),
        "absolute_accuracy": float(absolute_accuracy),
        "average_fid": float(avg_fid_score),
        "modality_fids": modality_fids,
    }

    result_filename = (
        f"cond_anchor_{args.anchor_modality}_split_{split_to_tag(args.split_point)}_seed_{args.seed}.json"
    )
    result_path = os.path.join(args.stats_dir, result_filename)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved run statistics to: {result_path}")

if __name__ == "__main__":
    main()