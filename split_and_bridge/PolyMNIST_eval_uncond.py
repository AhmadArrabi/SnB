import os
import argparse
import random
import json
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from diffusers import UNet2DModel, DDIMScheduler
from tqdm.auto import tqdm
from pathlib import Path
from models import ClfImg

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="./checkpoints/PolyMNIST/models")
    parser.add_argument("--classifier_dir", type=str, required=False, default="./checkpoints/PolyMNIST/clf", help="Path to the MultiVae 'clf' directory")
    parser.add_argument("--fid_stats_path", type=str, default="./checkpoints/PolyMNIST/polymnist_real_fid_states.pt", help="Path to precomputed real FID stats")
    parser.add_argument("--split_point", type=float, default=0.85)
    parser.add_argument("--anchor_modality", type=str, default="3")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="./results/PolyMNIST/unconditional_eval")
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

@torch.no_grad()
def generate_snb_batch(unets, scheduler, split_point, anchor_modality, batch_size, device):
    """Generates a perfectly correlated batch across all 5 modalities."""
    num_steps = scheduler.config.num_train_timesteps if not hasattr(scheduler, 'num_inference_steps') else scheduler.num_inference_steps
    if not scheduler.timesteps.numel():
        scheduler.set_timesteps(50)
    
    split_index = int(len(scheduler.timesteps) * split_point)
    latents = torch.randn((batch_size, 3, 32, 32), device=device)
    
    # Resolve Random Anchor per batch if specified
    if anchor_modality.lower() == "random":
        actual_anchor = random.choice(range(5))
    else:
        actual_anchor = int(anchor_modality)
        
    for i in range(split_index):
        t = scheduler.timesteps[i]
        noise_pred = unets[actual_anchor](latents, t).sample
        latents = scheduler.step(noise_pred, t, latents).prev_sample
        
    modality_latents = [latents.clone() for _ in range(5)]
    for i in range(split_index, len(scheduler.timesteps)):
        t = scheduler.timesteps[i]
        for m in range(5):
            noise_pred = unets[m](modality_latents[m], t).sample
            modality_latents[m] = scheduler.step(noise_pred, t, modality_latents[m]).prev_sample
            
    return modality_latents

def ensure_classifiers_downloaded(classifier_dir):
    """Uses MultiVae's built-in dataset class to download the classifiers if missing."""
    expected_files = [os.path.join(classifier_dir, f"pretrained_img_to_digit_clf_m{i}") for i in range(5)]
    
    # Check if all 5 classifier files already exist
    if not all(os.path.exists(fp) for fp in expected_files):
        print(f"\nPretrained classifiers missing in {classifier_dir}. Triggering MultiVae download...")
        try:
            from multivae.data.datasets.mmnist import MMNISTDataset
            
            data_path = str(Path(classifier_dir).parent)
            _ = MMNISTDataset(data_path=data_path, download=True, split="test")
            print("Download successful!\n")
            
        except ImportError:
            raise ImportError(
                "The 'multivae' library is required to auto-download the classifiers. "
                "Please install it using: pip install multivae"
            )
    else:
        print(f"Pretrained classifiers found in {classifier_dir}. Skipping auto-download.")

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
    
    unets = [UNet2DModel.from_pretrained(path).to(device).eval() for path in unet_paths]
    
    # Load scheduler from modality 0 as default
    scheduler = DDIMScheduler.from_pretrained(os.path.join(args.model_dir, f"modality_0", "checkpoint_last", "scheduler"))
    scheduler.set_timesteps(50)
    
    ensure_classifiers_downloaded(args.classifier_dir)
    classifiers = []
    
    for i in range(5):
        clf = ClfImg().to(device).eval()
        fp = os.path.join(args.classifier_dir, f"pretrained_img_to_digit_clf_m{i}")
        if os.path.exists(fp):
            clf.load_state_dict(torch.load(fp, map_location=device))
        else:
            raise FileNotFoundError(f"Could not find MultiVae classifier at {fp}")
        classifiers.append(clf)
        
    if not os.path.exists(args.fid_stats_path):
        raise FileNotFoundError(f"Missing precomputed FID stats at {args.fid_stats_path}. Run your precompute script first!")
    
    print(f"Loading precomputed real FID objects from {args.fid_stats_path}...")
    if not os.path.exists(args.fid_stats_path):
        raise FileNotFoundError(f"Missing precomputed FID stats at {args.fid_stats_path}.")
        
    fid_metrics = torch.load(args.fid_stats_path, map_location=device, weights_only=False)

    # generate
    total_batches = args.num_samples // args.batch_size
    total_coherent = 0
    
    print(f"\nStarting Generation & Evaluation: {args.num_samples} samples...")
    for batch_idx in tqdm(range(total_batches), desc="Evaluating Batches"):
        
        generated_modalities = generate_snb_batch(
            unets, scheduler, args.split_point, args.anchor_modality, args.batch_size, device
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
        
        # Compute Coherence: I(y_0 == y_1 == ... == y_4)
        stacked_preds = torch.stack(preds)
        matches = (stacked_preds == stacked_preds[0]).all(dim=0)
        total_coherent += matches.sum().item()
        
        # D. Save Visualizations (First 2 batches only)
        #if batch_idx < 4:
        #    stacked_latents = torch.stack(generated_modalities) 
        #    grouped_latents = stacked_latents.permute(1, 0, 2, 3, 4).reshape(-1, 3, 32, 32)
        #    save_path = os.path.join(args.output_dir, f"split_{args.split_point}_anchor_{args.anchor_modality}_vis_batch_{batch_idx}.png")
        #    save_image(grouped_latents, save_path, nrow=5, normalize=True, value_range=(-1, 1))

    coherence_accuracy = total_coherent / args.num_samples
    print(f"\n{'='*40}")
    print(f"RESULTS FOR SPLIT POINT {args.split_point} | ANCHOR {args.anchor_modality}")
    print(f"{'='*40}")
    print(f"Joint Coherence Accuracy: {coherence_accuracy * 100:.2f}%")
    
    avg_fid = 0
    modality_fids = []
    for m in range(5):
        fid_score = fid_metrics[m].compute().item()
        avg_fid += fid_score
        modality_fids.append(fid_score)
        print(f"Modality {m} FID: {fid_score:.2f}")

    avg_fid_score = avg_fid / 5
    print(f"Average FID: {avg_fid_score:.2f}")
    print(f"{'='*40}")

    result = {
        "mode": "unconditional",
        "split_point": float(args.split_point),
        "anchor_modality": str(args.anchor_modality),
        "seed": int(args.seed),
        "num_samples": int(args.num_samples),
        "batch_size": int(args.batch_size),
        "joint_coherence": float(coherence_accuracy),
        "average_fid": float(avg_fid_score),
        "modality_fids": modality_fids,
    }

    result_filename = (
        f"uncond_anchor_{args.anchor_modality}_split_{split_to_tag(args.split_point)}_seed_{args.seed}.json"
    )
    result_path = os.path.join(args.stats_dir, result_filename)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved run statistics to: {result_path}")

if __name__ == "__main__":
    main()