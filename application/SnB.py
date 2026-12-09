from typing import List, Optional, Union
import torch
from diffusers import (
    FluxPipeline,  
    StableDiffusionPipeline,  
    StableDiffusionXLPipeline, 
    FluxImg2ImgPipeline,
    StableDiffusionImg2ImgPipeline, 
    StableDiffusionXLImg2ImgPipeline,
)
from accelerate import Accelerator
from datasets import load_dataset
from torch.utils.data import DataLoader

class SnB():
    """
    SnB implemntation for prompt change at split point
    """
    def __init__(self, 
                 split_point: float = 0.5,
                 split_prompt: Optional[Union[str, List[str]]] = None):
        
        self.split_point = split_point
        self.split_prompt = split_prompt
        self._has_swapped = False 

    def my_callback(self, pipe, step_index, timestep, callback_kwargs):
        # SDXL ##############################################
        if isinstance(pipe, StableDiffusionXLPipeline):
            num_steps = pipe.scheduler.num_inference_steps
        
            # The logic is a bit stupid compared to the strength_level in the conditional generation
            if step_index >= int(num_steps * self.split_point) and not self._has_swapped:
                print(f"Reached split point at step {step_index}! Swapping SDXL prompts...")

                latents = callback_kwargs["latents"]
                batch_size = latents.shape[0] 
                new_latents = torch.cat([latents, latents], dim=0)

                if isinstance(self.split_prompt, str):
                    prompts_to_encode = [self.split_prompt] * batch_size
                elif isinstance(self.split_prompt, list) and len(self.split_prompt) == 1:
                    prompts_to_encode = self.split_prompt * batch_size
                else:
                    prompts_to_encode = self.split_prompt

                (
                    new_prompt_embeds, 
                    new_negative_prompt_embeds, 
                    new_pooled_prompt_embeds, 
                    new_negative_pooled_prompt_embeds
                ) = pipe.encode_prompt(
                    prompt=prompts_to_encode,
                    prompt_2=None, # Uses same prompt for both encoders if None
                    device=pipe.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=pipe.do_classifier_free_guidance,
                    negative_prompt=None, 
                )

                orig_p_embeds = callback_kwargs["prompt_embeds"]
                orig_add_text = callback_kwargs["add_text_embeds"]
                orig_add_time = callback_kwargs["add_time_ids"]

                if pipe.do_classifier_free_guidance:
                    neg_orig_p, pos_orig_p = orig_p_embeds.chunk(2)
                    neg_orig_pooled, pos_orig_pooled = orig_add_text.chunk(2)
                    neg_orig_time, pos_orig_time = orig_add_time.chunk(2)
                    
                    combined_p_embeds = torch.cat([neg_orig_p, new_negative_prompt_embeds, pos_orig_p, new_prompt_embeds], dim=0)
                    combined_add_text = torch.cat([neg_orig_pooled, new_negative_pooled_prompt_embeds, pos_orig_pooled, new_pooled_prompt_embeds], dim=0)
                    
                    combined_add_time = torch.cat([neg_orig_time, neg_orig_time, pos_orig_time, pos_orig_time], dim=0)
                else:
                    combined_p_embeds = torch.cat([orig_p_embeds, new_prompt_embeds], dim=0)
                    combined_add_text = torch.cat([orig_add_text, new_pooled_prompt_embeds], dim=0)
                    combined_add_time = torch.cat([orig_add_time, orig_add_time], dim=0)

                callback_kwargs["latents"] = new_latents
                callback_kwargs["prompt_embeds"] = combined_p_embeds
                callback_kwargs["add_text_embeds"] = combined_add_text
                callback_kwargs["add_time_ids"] = combined_add_time
                
                self._has_swapped = True
            
            return callback_kwargs

        # SD1.5 and SD2.1 ##############################################
        elif isinstance(pipe, StableDiffusionPipeline):
            num_steps = pipe.scheduler.num_inference_steps
            
            if step_index >= int(num_steps * self.split_point) and not self._has_swapped:
                print(f"Reached split point at step {step_index}! Swapping prompt...")

                latents = callback_kwargs["latents"]
                batch_size = latents.shape[0]  # Dynamically get the current batch size
                
                new_latents = torch.cat([latents, latents], dim=0)

                lora_scale = (
                    pipe.cross_attention_kwargs.get("scale", None) 
                    if pipe.cross_attention_kwargs is not None else None
                )

                if isinstance(self.split_prompt, str):
                    prompts_to_encode = [self.split_prompt] * batch_size
                elif isinstance(self.split_prompt, list) and len(self.split_prompt) == 1:
                    prompts_to_encode = self.split_prompt * batch_size
                else:
                    prompts_to_encode = self.split_prompt

                new_prompt_embeds, new_negative_prompt_embeds = pipe.encode_prompt(
                    prompt=prompts_to_encode,
                    device=pipe.device,
                    num_images_per_prompt=1, # Now 1 per prompt in our sized list
                    do_classifier_free_guidance=pipe.do_classifier_free_guidance,
                    negative_prompt=None, 
                    lora_scale=lora_scale,
                )

                orig_p_embeds = callback_kwargs["prompt_embeds"]

                if pipe.do_classifier_free_guidance:
                    # orig_p_embeds contains both negative and positive sequentially: [neg_orig, pos_orig]
                    neg_orig, pos_orig = orig_p_embeds.chunk(2)
                    
                    # [neg_orig, neg_new, pos_orig, pos_new]
                    combined_p_embeds = torch.cat([
                        neg_orig, new_negative_prompt_embeds, 
                        pos_orig, new_prompt_embeds
                    ], dim=0)
                else:
                    combined_p_embeds = torch.cat([orig_p_embeds, new_prompt_embeds], dim=0)

                callback_kwargs["prompt_embeds"] = combined_p_embeds
                callback_kwargs["latents"] = new_latents

                if "negative_prompt_embeds" in callback_kwargs and callback_kwargs["negative_prompt_embeds"] is not None:
                    orig_n_embeds = callback_kwargs["negative_prompt_embeds"]
                    combined_n_embeds = torch.cat([orig_n_embeds, new_negative_prompt_embeds], dim=0)
                    callback_kwargs["negative_prompt_embeds"] = combined_n_embeds
                
                self._has_swapped = True
            
            return callback_kwargs
        
        # FLUX ##############################################
        elif isinstance(pipe, FluxPipeline):
            num_steps = pipe.scheduler.num_inference_steps
            
            if step_index >= int(num_steps * self.split_point) and not self._has_swapped:
                print(f"Reached split point at step {step_index}! Swapping FLUX prompts via in-place mutation...")

                latents = callback_kwargs["latents"]
                batch_size = latents.shape[0] 
                
                if isinstance(self.split_prompt, str):
                    prompts_to_encode = [self.split_prompt] * batch_size
                elif isinstance(self.split_prompt, list) and len(self.split_prompt) == 1:
                    prompts_to_encode = self.split_prompt * batch_size
                else:
                    prompts_to_encode = self.split_prompt

                lora_scale = (
                    pipe.joint_attention_kwargs.get("scale", None) 
                    if getattr(pipe, "joint_attention_kwargs", None) is not None else None
                )

                (
                    new_prompt_embeds, 
                    new_pooled_prompt_embeds, 
                    _ 
                ) = pipe.encode_prompt(
                    prompt=prompts_to_encode,
                    prompt_2=None, 
                    prompt_embeds=None,
                    pooled_prompt_embeds=None,
                    device=pipe.device,
                    num_images_per_prompt=1,
                    max_sequence_length=512,
                    lora_scale=lora_scale,
                )

                orig_p_embeds = callback_kwargs["prompt_embeds"]
                callback_kwargs["prompt_embeds"] = torch.cat([orig_p_embeds, new_prompt_embeds], dim=0)

                callback_kwargs["latents"] = torch.cat([latents, latents], dim=0)

                if "pooled_prompt_embeds" in callback_kwargs:
                    orig_pooled = callback_kwargs["pooled_prompt_embeds"]
                    orig_pooled.data = torch.cat([orig_pooled, new_pooled_prompt_embeds], dim=0)

                if "guidance" in callback_kwargs and callback_kwargs["guidance"] is not None:
                    orig_guidance = callback_kwargs["guidance"]
                    orig_guidance.data = torch.cat([orig_guidance, orig_guidance], dim=0)

                for neg_key in ["negative_prompt_embeds", "negative_pooled_prompt_embeds"]:
                    if neg_key in callback_kwargs and callback_kwargs[neg_key] is not None:
                        orig_neg = callback_kwargs[neg_key]
                        orig_neg.data = torch.cat([orig_neg, orig_neg], dim=0)

                self._has_swapped = True
            
            return callback_kwargs
        else:
            raise ValueError(f"Callback received an unexpected pipeline type. expected [StableDiffusionPipeline, StableDiffusionXLPipeline], got {type(pipe)}")


class SnB_cond():
    """
    SnB implementation of conditional generation
    """
    def __init__(self, 
                 start_strength: float = 0.85,
                 swap_strength: float = 0.75,
                 target_prompt: Optional[Union[str, List[str]]] = None):
        
        self.start_strength = start_strength
        self.swap_strength = swap_strength
        
        self._target_prompt = target_prompt
        self._has_swapped = False 

    @property
    def target_prompt(self):
        return self._target_prompt

    @target_prompt.setter
    def target_prompt(self, new_prompt: Union[str, List[str]]):
        self._target_prompt = new_prompt
        self._has_swapped = False 

    def my_callback(self, pipe, step_index, timestep, callback_kwargs):
        num_steps = pipe.scheduler.num_inference_steps
        start_step = int(num_steps * self.start_strength)
        swap_step = int(num_steps * self.swap_strength)
        
        steps_before_swap = start_step - swap_step

        if step_index >= steps_before_swap and not self._has_swapped:
            print(f"Reached swap point at step {step_index}! Injecting Target Prompt...")

            batch_size = callback_kwargs["latents"].shape[0]

            if isinstance(self.target_prompt, str):
                prompts_to_encode = [self.target_prompt] * batch_size
            elif isinstance(self.target_prompt, list) and len(self.target_prompt) == 1:
                prompts_to_encode = self.target_prompt * batch_size
            else:
                prompts_to_encode = self.target_prompt

            # SDXL ###############################################
            if isinstance(pipe, StableDiffusionXLImg2ImgPipeline):
                (
                    new_prompt_embeds, 
                    new_negative_prompt_embeds, 
                    new_pooled, 
                    new_negative_pooled
                ) = pipe.encode_prompt(
                    prompt=prompts_to_encode,
                    prompt_2=None,
                    device=pipe.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=pipe.do_classifier_free_guidance,
                    negative_prompt=None, 
                )

                if pipe.do_classifier_free_guidance:
                    combined_p_embeds = torch.cat([new_negative_prompt_embeds, new_prompt_embeds], dim=0)
                    combined_add_text = torch.cat([new_negative_pooled, new_pooled], dim=0)
                else:
                    combined_p_embeds = new_prompt_embeds
                    combined_add_text = new_pooled

                callback_kwargs["prompt_embeds"] = combined_p_embeds
                callback_kwargs["add_text_embeds"] = combined_add_text

            # SD 1.5 & SD 2.1 ###############################################
            elif isinstance(pipe, StableDiffusionImg2ImgPipeline):
                lora_scale = pipe.cross_attention_kwargs.get("scale", None) if pipe.cross_attention_kwargs else None

                new_prompt_embeds, new_negative_prompt_embeds = pipe.encode_prompt(
                    prompt=prompts_to_encode,
                    device=pipe.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=pipe.do_classifier_free_guidance,
                    negative_prompt=None, 
                    lora_scale=lora_scale,
                )

                if pipe.do_classifier_free_guidance:
                    combined_p_embeds = torch.cat([new_negative_prompt_embeds, new_prompt_embeds], dim=0)
                else:
                    combined_p_embeds = new_prompt_embeds

                callback_kwargs["prompt_embeds"] = combined_p_embeds

            # FLUX ###############################################
            elif isinstance(pipe, FluxImg2ImgPipeline):
                lora_scale = pipe.joint_attention_kwargs.get("scale", None) if getattr(pipe, "joint_attention_kwargs", None) else None

                (
                    new_prompt_embeds, 
                    new_pooled_prompt_embeds, 
                    _ 
                ) = pipe.encode_prompt(
                    prompt=prompts_to_encode,
                    prompt_2=None, 
                    prompt_embeds=None,
                    pooled_prompt_embeds=None,
                    device=pipe.device,
                    num_images_per_prompt=1,
                    max_sequence_length=512,
                    lora_scale=lora_scale,
                )

                callback_kwargs["prompt_embeds"].data = new_prompt_embeds
                
                if "pooled_prompt_embeds" in callback_kwargs:
                    callback_kwargs["pooled_prompt_embeds"].data = new_pooled_prompt_embeds
            
            else:
                raise ValueError(f"Unsupported pipeline type: {type(pipe)}")

            self._has_swapped = True
        
        return callback_kwargs
    
class SnB_couple():
    """
    SnB Implementation for style change and diffusion model coupling.
    """
    def __init__(self, 
                 split_points: List[float], 
                 target_adapters: List[Optional[str]],
                 all_adapters: List[str]):
        
        if len(split_points) != len(target_adapters):
            raise ValueError("Provide exactly one adapter name for each split point.")
        
        self.split_points = sorted(split_points)
        self.target_adapters = target_adapters
        self.all_adapters = all_adapters
        self._current_stage = 0 

    def reset_stage(self):
        self._current_stage = 0

    def my_callback(self, pipe, step_index, timestep, callback_kwargs):
        num_steps = pipe.scheduler.num_inference_steps
        
        if self._current_stage < len(self.split_points):
            next_split_step = int(num_steps * self.split_points[self._current_stage])
            
            if step_index >= next_split_step:
                target = self.target_adapters[self._current_stage]
                
                # Build the weight matrix
                weights = []
                for adapter_name in self.all_adapters:
                    if target is not None and adapter_name == target:
                        weights.append(1.0)
                    else:
                        weights.append(0.0) 
                
                pipe.set_adapters(self.all_adapters, adapter_weights=weights)
                self._current_stage += 1
                
        return callback_kwargs

    
class SnB_Medical():
    """
    SnB implementation for medical MRI generation task
    """
    def __init__(self, split_point: float = 0.5):
        self.split_point = split_point
        self.target_prompts: List[List[str]] = [] # e.g., [['orig1', 'T1', 'T2', 'FLAIR'], ['orig2', 'T1', 'T2', 'FLAIR']]
        self._has_swapped = False 

    def my_callback(self, pipe, step_index, timestep, callback_kwargs):
        # Prompt2MedImage is based on StableDiffusionPipeline (SD 1.5)
        if isinstance(pipe, StableDiffusionPipeline):
            num_steps = pipe.scheduler.num_inference_steps
            
            if step_index >= int(num_steps * self.split_point) and not self._has_swapped:
                print(f"Reached split point at step {step_index}! Branching trajectories...")

                latents = callback_kwargs["latents"]
                
                flat_prompts = [p for sublist in self.target_prompts for p in sublist]
                
                n_trajectories = len(self.target_prompts[0]) if self.target_prompts else 1
                
                new_latents = latents.repeat_interleave(n_trajectories, dim=0) # [A, B] -> [A, A, A, A, B, B, B, B]

                lora_scale = (
                    pipe.cross_attention_kwargs.get("scale", None) 
                    if pipe.cross_attention_kwargs is not None else None
                )

                # Encode the new N-sized batch of prompts
                new_prompt_embeds, new_negative_prompt_embeds = pipe.encode_prompt(
                    prompt=flat_prompts,
                    device=pipe.device,
                    num_images_per_prompt=1, 
                    do_classifier_free_guidance=pipe.do_classifier_free_guidance,
                    negative_prompt=None, 
                    lora_scale=lora_scale,
                )

                orig_p_embeds = callback_kwargs["prompt_embeds"]

                if pipe.do_classifier_free_guidance:
                    neg_orig, _ = orig_p_embeds.chunk(2)
                    
                    # Duplicate the original negative embeddings to match the new size
                    neg_new = neg_orig.repeat_interleave(n_trajectories, dim=0)
                    
                    # Reconstruct the required [neg, pos] tensor sequence
                    combined_p_embeds = torch.cat([neg_new, new_prompt_embeds], dim=0)
                else:
                    combined_p_embeds = new_prompt_embeds

                callback_kwargs["prompt_embeds"] = combined_p_embeds
                callback_kwargs["latents"] = new_latents
                
                self._has_swapped = True
            
            return callback_kwargs
        else:
            raise ValueError(f"Expected StableDiffusionPipeline, got {type(pipe)}")


    
    