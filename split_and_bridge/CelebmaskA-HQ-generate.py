import os
import argparse
import types
from typing import List, Optional, Union

import torch
import torch.nn as nn
from torchvision.utils import save_image
from torch.utils.data import DataLoader

import numpy as np

from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import DDPMPipeline, StableDiffusionPipeline

from models import UNet_with_encoder, UNet_with_decoder
from pipelines import SnB_Celeb_Pipeline
from my_datasets import CelebAmaskHQ

def parse_args():
    parser = argparse.ArgumentParser(description="Generation script for CelebmaskA-HQ")
    parser.add_argument(
        "--pretrained_face_model",
        type=str,
        default="./checkpoints/CelebmaskA-HQ/face_model/checkpoint-5500/unet_5500.pt",
        help="Path to pretrained face model checkpoint or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--pretrained_mask_model",
        type=str,
        default="./checkpoints/CelebmaskA-HQ/mask_model",
        help="Path to pretrained mask model checkpoint",
        )
    parser.add_argument(
        "--bridge_checkpoint",
        type=str,
        default="./checkpoints/CelebmaskA-HQ/bridge/med/face_to_mask/latest.pt",
        help="load bridge checkpoint",
    )
    parser.add_argument("--seed", type=int, default=1337, help="A seed for reproducible training.")
    parser.add_argument(
        "--split_point",
        type=float,
        default=0.5,
        help="where you want to train the split point [0,1], provide None if you want to train on all point"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Bridge length"
    )
    parser.add_argument(
        "--bridge_type",
        type=str,
        default="supervised",
        help=(
            "Choose [supervised or none]"
        ),
    )
    parser.add_argument(
        "--bridge_path",
        type=str,
        default="face_mask",
        help="choose ['face_mask', 'mask_face']"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="generated_images",
        help="The output directory where the generated images will be written.",
    )
    parser.add_argument(
        "--generation_type",
        type=str,
        default="unconditional",
        help="choose ['conditional', 'unconditional']"
    )
    parser.add_argument(
        "--noise_reinjection",
        action="store_true",
        help="whether to use noise reinjection in the bridge model"
    )
    parser.add_argument(
        "--bridge_base_channels",
        type=int,
        default=32,
        help="Base channels for bridge UNets used at checkpoint load time.",
    )
    parser.add_argument(
        "--bridge_depth",
        type=int,
        default=4,
        help="Depth (number of down/up stages) for bridge UNets used at checkpoint load time.",
    )
    parser.add_argument(
        "--bridge_time_dim",
        type=int,
        default=16,
        help="Time embedding width used by bridge UNets.",
    )

    args = parser.parse_args()
    
    return args

def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        new_k = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[new_k] = v
    return new_state_dict

def set_timesteps_hotfix(
        self,
        num_inference_steps: Optional[int] = None,
        device: Union[str, torch.device] = None,
        timesteps: Optional[List[int]] = None,
    ):
        if num_inference_steps is not None and timesteps is not None:
            raise ValueError("Can only pass one of `num_inference_steps` or `custom_timesteps`.")

        if timesteps is not None:
            for i in range(1, len(timesteps)):
                if timesteps[i] > timesteps[i - 1]:
                    raise ValueError("`custom_timesteps` must be in descending order.")

            if timesteps[0] >= self.config.num_train_timesteps:
                raise ValueError(
                    f"`timesteps` must start before `self.config.train_timesteps`: {self.config.num_train_timesteps}."
                )

            timesteps = np.array(timesteps, dtype=np.int64)
            self.custom_timesteps = True
        else:
            if num_inference_steps > self.config.num_train_timesteps:
                raise ValueError(
                    f"`num_inference_steps`: {num_inference_steps} cannot be larger than `self.config.train_timesteps`:"
                    f" {self.config.num_train_timesteps} as the unet model trained with this scheduler can only handle"
                    f" maximal {self.config.num_train_timesteps} timesteps."
                )

            self.num_inference_steps = num_inference_steps
            self.custom_timesteps = False

            # "linspace", "leading", "trailing" corresponds to annotation of Table 2. of https://huggingface.co/papers/2305.08891
            if self.config.timestep_spacing == "linspace":
                timesteps = (
                    np.linspace(0, self.config.num_train_timesteps - 1, num_inference_steps)
                    .round()[::-1]
                    .copy()
                    .astype(np.int64)
                )
            elif self.config.timestep_spacing == "leading":
                step_ratio = self.config.num_train_timesteps // self.num_inference_steps
                # creates integer timesteps by multiplying by ratio
                # casting to int to avoid issues when num_inference_step is power of 3
                timesteps = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
                timesteps += self.config.steps_offset
            elif self.config.timestep_spacing == "trailing":
                step_ratio = self.config.num_train_timesteps / self.num_inference_steps
                # creates integer timesteps by multiplying by ratio
                # casting to int to avoid issues when num_inference_step is power of 3
                timesteps = np.round(np.arange(self.config.num_train_timesteps, 0, -step_ratio)).astype(np.int64)
                timesteps -= 1
            else:
                raise ValueError(
                    f"{self.config.timestep_spacing} is not supported. Please make sure to choose one of 'linspace', 'leading' or 'trailing'."
                )

        self.timesteps = torch.from_numpy(timesteps).to(device)

def evaluate_unconditional(args, pipeline, data_size=2824):
    test_dir = os.path.join(args.output_dir, f"split_{args.split_point}", f"{args.generation_type}")
    os.makedirs(f"{test_dir}/mask", exist_ok=True)
    os.makedirs(f"{test_dir}/face", exist_ok=True)
    if args.bridge_path == 'mask_face':
        modality_list = ['mask', 'face']
    elif args.bridge_path == 'face_mask':
        modality_list = ['face', 'mask']

    generated_images = 0
    while generated_images < data_size:
        current_batch_size = min(args.batch_size, data_size - generated_images)
        images = pipeline(
            prompt=["face"] * current_batch_size
        )

        if len(images) == 2: #generate two modalities
            # Save each modality image with the same global sample id so face/mask pairs match.
            for sample_idx in range(current_batch_size):
                sample_name = f"{generated_images + sample_idx:06d}.png"
                for modality_idx, modality_images in enumerate(images):
                    save_image(
                        modality_images[sample_idx],
                        f"{test_dir}/{modality_list[modality_idx]}/{sample_name}",
                    )
            generated_images += current_batch_size

def evaluate_conditional(args, pipeline):
    test_dir = os.path.join(args.output_dir, f"split_{args.split_point}", f"{args.generation_type}")
    condition_type = args.bridge_path.split('_')[0]
    os.makedirs(f"{test_dir}/{condition_type}", exist_ok=True)

    dataset = CelebAmaskHQ(augmentation=False, modality=['image', 'mask_color'], face_size=[512,512], mask_size=[128, 128], channel_first=True, mode="test")
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=1)
    
    with torch.no_grad():  
        for step, batch in enumerate(dataloader):
            file_names = batch[1]
            batch = batch[0]
            face, face_mask =batch[0].to("cuda", memory_format=torch.contiguous_format), batch[1].to("cuda", memory_format=torch.contiguous_format)
            batch_size = face.shape[0]
            
            if condition_type == 'face':
                condition = face
                gt = face_mask
            elif condition_type == 'mask':
                condition = face_mask
                gt = face

            images = pipeline.conditional_generation(condition, condition_type, prompt = ["face"] * batch_size)
            for i in range(batch_size):
                save_image(images[i], f"{test_dir}/{condition_type}/{file_names[i]}.png")
            
def main():
    args = parse_args()
    print(args)
    print('-'*50)

    if args.seed is not None:
        set_seed(args.seed)
    
    with torch.no_grad():
        weight_type = torch.float
        
        DDPM_pipeline = DDPMPipeline.from_pretrained(f"{args.pretrained_mask_model}", torch_dtype=weight_type)
        SD_pipeline = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=weight_type)
        
        unet_SD = torch.load(f"{args.pretrained_face_model}", weights_only=False).to(weight_type)
        unet_DDPM = DDPM_pipeline.unet.to(weight_type)

        scheduler_SD = SD_pipeline.scheduler
        scheduler_DDPM = DDPM_pipeline.scheduler

        scheduler_DDPM.set_timesteps = types.MethodType(set_timesteps_hotfix, scheduler_DDPM)
        scheduler_SD.set_timesteps(num_inference_steps=49)
        scheduler_DDPM.set_timesteps(timesteps=scheduler_SD.timesteps, num_inference_steps=None)
        
        if args.bridge_path == "face_mask":
            unets = [unet_SD, unet_DDPM]
            schedulers = [scheduler_SD, scheduler_DDPM]
            start_with_SD = True
        elif args.bridge_path == "mask_face":
            unets = [unet_DDPM, unet_SD]
            schedulers = [scheduler_DDPM, scheduler_SD]
            start_with_SD = False

        if args.bridge_type == "none":
            bridge_model = None
        
        elif args.bridge_type == "supervised":
            if args.bridge_path == "mask_face":
                bridge_model = UNet_with_encoder(
                    in_channels=3,
                    out_channels=SD_pipeline.vae.config.latent_channels,
                    base_channels=args.bridge_base_channels,
                    depth=args.bridge_depth,
                    big_time_dim=args.bridge_time_dim,
                    batch_norm=False,
                    activation=nn.SiLU,
                )
            elif args.bridge_path == "face_mask":
                bridge_model = UNet_with_decoder(
                    in_channels=SD_pipeline.vae.config.latent_channels,
                    out_channels=3,
                    base_channels=args.bridge_base_channels,
                    depth=args.bridge_depth,
                    big_time_dim=args.bridge_time_dim,
                    batch_norm=False,
                    activation=nn.SiLU,
                )
            
            checkpoint = torch.load(f"{args.bridge_checkpoint}")
            try:
                bridge_model.load_state_dict(checkpoint['model_state_dict'])
            except:
                checkpoint = remove_module_prefix(checkpoint['model_state_dict'])
                bridge_model.load_state_dict(checkpoint)

        pipeline = SnB_Celeb_Pipeline(unet=unets, scheduler=schedulers, bridge_model=bridge_model, SD_pipeline=SD_pipeline, start_with_SD=start_with_SD, split_point=args.split_point, num_inference_steps=50, noise_reinjection=args.noise_reinjection)

        accelerator = Accelerator()
        pipeline, bridge_model = accelerator.prepare(pipeline, bridge_model)

        pipeline.to(accelerator.device)
        SD_pipeline.to(accelerator.device)
        DDPM_pipeline.to(accelerator.device)

        try:
            bridge_model.to(accelerator.device, dtype=weight_type)
        except:
            pass

        print(f"Accelerator device: {accelerator.device}")
        
        if args.generation_type == "unconditional":
            evaluate_unconditional(args, pipeline)
        elif args.generation_type == "conditional":
            evaluate_conditional(args, pipeline)

if __name__=="__main__":
    main()


    
    