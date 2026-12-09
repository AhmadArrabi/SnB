import torch

from typing import List, Optional, Tuple, Union

from diffusers import DiffusionPipeline

from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from utils import rescale_noise_cfg, supervised_solver

class SnB_Celeb_Pipeline(DiffusionPipeline):
    r"""
    Pipeline for image generation.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods
    implemented for all pipelines (downloading, saving, running on a particular device, etc.).

    Parameters:
        unet ([`UNet2DModel`, `UNet2DModel`]):
            A list of `UNet2DModel` to denoise the encoded image latents.
        scheduler ([`SchedulerMixin`, `SchedulerMixin`]):
            A list of schedulers to be used in combination with `unet`s to denoise the encoded image. Can be one of
            [`DDPMScheduler`], or [`DDIMScheduler`].
    """

    model_cpu_offload_seq = "unet"

    def __init__(self, unet, scheduler, bridge_model=None, SD_pipeline=None, start_with_SD=False, split_point=0.5, num_inference_steps=1000, bridge_type='supervised', noise_reinjection=True):
        super().__init__()
        self.unet_list = unet
        self.split_point = split_point
        self.scheduler_list = scheduler
        self.num_inference_steps = num_inference_steps
        self.bridge_model = bridge_model
        self.SD_pipeline = SD_pipeline
        self.start_with_SD = start_with_SD
        self.bridge_type = bridge_type
        self.register_modules(unet=unet[0], scheduler=scheduler[0])
        self.noise_reinjection = noise_reinjection
        print("Noise reinjection: ", self.noise_reinjection)

    @torch.no_grad()
    def __call__(
        self,
        prompt=None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None
    ) -> Union[ImagePipelineOutput, Tuple]:
        
        batch_size = len(prompt)
        self.SD_pipeline._guidance_scale = 7.5
        self.SD_pipeline._guidance_rescale = 0.0
        self.SD_pipeline._clip_skip = None
        self.SD_pipeline._cross_attention_kwargs = None
        self.SD_pipeline._interrupt = False

        lora_scale = (self.SD_pipeline.cross_attention_kwargs.get("scale", None) if self.SD_pipeline.cross_attention_kwargs is not None else None)

        prompt_embeds = negative_prompt_embeds = None

        prompt_embeds, negative_prompt_embeds = self.SD_pipeline.encode_prompt(
            prompt,
            self.device,
            1,
            self.SD_pipeline.do_classifier_free_guidance,
            negative_prompt=None,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            lora_scale=lora_scale,
            clip_skip=self.SD_pipeline.clip_skip,
        )
        
        if self.SD_pipeline.do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        
        extra_step_kwargs = self.SD_pipeline.prepare_extra_step_kwargs(generator, eta=0.0)
        added_cond_kwargs = None
    
        if self.start_with_SD:
            num_channels_latents = self.unet_list[0].config.in_channels
            height = (
                self.unet_list[0].config.sample_size
                if self.SD_pipeline._is_unet_config_sample_size_int
                else self.unet_list[0].config.sample_size[0]
            )
            width = (
                self.unet_list[0].config.sample_size
                if self.SD_pipeline._is_unet_config_sample_size_int
                else self.unet_list[0].config.sample_size[1]
            )
            height, width = height * self.SD_pipeline.vae_scale_factor, width * self.SD_pipeline.vae_scale_factor

            image = self.SD_pipeline.prepare_latents(
                batch_size * 1,
                num_channels_latents,
                height,
                width,
                prompt_embeds.dtype,
                self.device,
                generator,
                latents=None
            )
            
            timestep_cond = None
            if self.unet_list[0].config.time_cond_proj_dim is not None:
                guidance_scale_tensor = torch.tensor(self.SD_pipeline.guidance_scale - 1).repeat(batch_size * 1)
                timestep_cond = self.SD_pipeline.get_guidance_scale_embedding(
                    guidance_scale_tensor, embedding_dim=self.unet_list[0].config.time_cond_proj_dim
                ).to(device=self.device, dtype=image.dtype)

        else:
            if isinstance(self.unet_list[0].config.sample_size, int):
                image_shape = (
                    batch_size,
                    self.unet_list[0].config.in_channels,
                    self.unet_list[0].config.sample_size,
                    self.unet_list[0].config.sample_size,
                )
            else:
                image_shape = (batch_size, self.unet_list[0].config.in_channels, *self.unet_list[0].config.sample_size)
            
            if self.device.type == "mps":
                # randn does not work reproducibly on mps
                image = randn_tensor(image_shape, generator=generator, dtype=self.unet_list[0].dtype)
                image = image.to(self.device)
            else:
                image = randn_tensor(image_shape, generator=generator, device=self.device, dtype=self.unet_list[0].dtype)
        
        t_split = self.scheduler_list[0].timesteps[int(self.num_inference_steps*self.split_point)]
        int_bridge_split_point = int((1 - self.split_point) * self.scheduler_list[0].config.num_train_timesteps)

        for t in self.progress_bar(self.scheduler_list[0].timesteps):
            if t > t_split:
                if self.start_with_SD:
                    # SD step
                    image = self.SD_step(image, 0, t, prompt_embeds, timestep_cond, added_cond_kwargs, extra_step_kwargs)
                else:
                    # DDPM step
                    model_output = self.unet_list[0](image, t).sample
                    image = self.scheduler_list[0].step(model_output, t, image, generator=generator).prev_sample
                    

            elif t == t_split:
                print('split happened')
                alpha = int(int_bridge_split_point*0.3)
                beta = int(int_bridge_split_point*0.6)
                gamma = int(int_bridge_split_point*0.1)
                # step
                if self.start_with_SD:
                    image = self.SD_step(image, 0, t, prompt_embeds, timestep_cond, added_cond_kwargs, extra_step_kwargs)
                else:
                    model_output = self.unet_list[0](image, t).sample
                    image = self.scheduler_list[0].step(model_output, t, image, generator=generator).prev_sample
                
                # bridge
                if self.bridge_model is not None:
                    T = torch.ones(batch_size, 1, device=self.device, dtype=image.dtype)*int_bridge_split_point
                    
                    if self.bridge_type == "supervised":
                        image = [image, image]

                        if self.start_with_SD:
                            # face to mask
                            image[1] = supervised_solver(model=self.bridge_model, x_0=image[1], split_point=T)
                            if self.noise_reinjection:
                                image[1] = self.scheduler_list[1].add_noise(image[1], 
                                                                            torch.randn_like(image[1]), 
                                                                            torch.clip(torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*alpha, 0, self.scheduler_list[0].config.num_train_timesteps-1))
                            
                        else:
                            #mask to face
                            image[1] = supervised_solver(model=self.bridge_model, x_0=image[1], split_point=T)
                            if self.noise_reinjection:
                                image[1] = self.scheduler_list[1].add_noise(image[1], 
                                                                            torch.randn_like(image[1]), 
                                                                            torch.clip(torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*(int_bridge_split_point+alpha), 0,  self.scheduler_list[0].config.num_train_timesteps-1))
                                for q in self.scheduler_list[1].timesteps:
                                    if q == t: break
                                    # continue denoising the other modality
                                    image[1] = self.SD_step(image[1], 1, q, prompt_embeds, None, added_cond_kwargs, extra_step_kwargs)
                            
                            timestep_cond = None
                            if self.unet_list[1].config.time_cond_proj_dim is not None:
                                guidance_scale_tensor = torch.tensor(self.SD_pipeline.guidance_scale - 1).repeat(batch_size * 1)
                                timestep_cond = self.SD_pipeline.get_guidance_scale_embedding(guidance_scale_tensor, embedding_dim=self.unet_list[1].config.time_cond_proj_dim).to(device=self.device, dtype=image.dtype)    
                            
                else:
                    print("No learnable bridge implemented, only identity bridge is used")
                    image = [image, image]
                    if self.start_with_SD:
                        #face to mask
                        image[1] = self.SD_pipeline.vae.decode(image[1] / self.SD_pipeline.vae.config.scaling_factor, return_dict=False, generator=generator)[0]
                        image[1] = torch.nn.functional.interpolate(image[1], size=(128, 128), mode="bilinear", align_corners=False)
                        
                        if self.noise_reinjection:
                            image[1] = self.scheduler_list[1].add_noise(image[1], 
                                                                        torch.randn_like(image[1]), 
                                                                        torch.clip(torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*gamma, 0, self.scheduler_list[0].config.num_train_timesteps-1))
                            for q in self.scheduler_list[1].timesteps:
                                if q == t: break
                                model_output = self.unet_list[1](image[1], q).sample
                                image[1] = self.scheduler_list[1].step(model_output, q, image[1], generator=generator).prev_sample

                    else:
                        image[1] = torch.nn.functional.interpolate(image[1], size=(512, 512), mode="bilinear", align_corners=False)
                        image[1] = self.SD_pipeline.vae.encode(image[1]).latent_dist.sample() * self.SD_pipeline.vae.config.scaling_factor
                        timestep_cond = None
                        if self.unet_list[1].config.time_cond_proj_dim is not None:
                            guidance_scale_tensor = torch.tensor(self.SD_pipeline.guidance_scale - 1).repeat(batch_size * 1)
                            timestep_cond = self.SD_pipeline.get_guidance_scale_embedding(guidance_scale_tensor, embedding_dim=self.unet_list[1].config.time_cond_proj_dim).to(device=self.device, dtype=image.dtype)    
                            
                        if self.noise_reinjection:
                            image[1] = self.scheduler_list[1].add_noise(image[1], 
                                                                        torch.randn_like(image[1]), 
                                                                        torch.clip(torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*(int_bridge_split_point+beta), 0, self.scheduler_list[0].config.num_train_timesteps-1))
                            for q in self.scheduler_list[1].timesteps:
                                if q == t: break
                                timestep_cond=None
                                image[1] = self.SD_step(image[1], 1, q, prompt_embeds, timestep_cond, added_cond_kwargs, extra_step_kwargs)
                                
            else:
                #original path
                if self.start_with_SD:
                    image[0] = self.SD_step(image[0], 0, t, prompt_embeds, timestep_cond, added_cond_kwargs, extra_step_kwargs)
                else:
                    model_output = self.unet_list[0](image[0], t).sample
                    image[0] = self.scheduler_list[0].step(model_output, t, image[0], generator=generator).prev_sample

                #new drift path
                if self.start_with_SD:
                    model_output = self.unet_list[1](image[1], t).sample 
                    image[1] = self.scheduler_list[1].step(model_output, t, image[1], generator=generator).prev_sample            
                    
                else:
                    image[1] = self.SD_step(image[1], 1, t, prompt_embeds, timestep_cond, added_cond_kwargs, extra_step_kwargs)
                
        if self.start_with_SD:
            # image[0] is latent vairable | image[1] is an image
            image[1] = torch.nn.functional.interpolate(image[1], size=(512, 512), mode="bilinear", align_corners=False)
            image[1] = (image[1] / 2 + 0.5).clamp(0, 1)
            image[1] = image[1]#.cpu()

            image[0] = self.SD_pipeline.vae.decode(image[0] / self.SD_pipeline.vae.config.scaling_factor , return_dict=False, generator=generator)[0] / 2 + 0.5
            
            return image
        else:
            # image[0] is image | image[1] is latent
            image[0] = torch.nn.functional.interpolate(image[0], size=(512, 512), mode="bilinear", align_corners=False)
            image[0] = (image[0] / 2 + 0.5).clamp(0, 1)
            image[0] = image[0]#.cpu()
            
            image[1] = self.SD_pipeline.vae.decode(image[1] / self.SD_pipeline.vae.config.scaling_factor , return_dict=False, generator=generator)[0] / 2 + 0.5
            return image

    @torch.no_grad()
    def conditional_generation(
        self,
        condition,
        condition_type="mask",
        prompt=None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None
    ) -> Union[ImagePipelineOutput, Tuple]:
        
        batch_size = condition.shape[0]
        t_split = self.scheduler_list[0].timesteps[int(self.num_inference_steps*self.split_point)]
        int_bridge_split_point = int((1 - self.split_point) * self.scheduler_list[0].config.num_train_timesteps)

        self.SD_pipeline._guidance_scale = 7.5
        self.SD_pipeline._guidance_rescale = 0.0
        self.SD_pipeline._clip_skip = None
        self.SD_pipeline._cross_attention_kwargs = None
        self.SD_pipeline._interrupt = False

        alpha = int(int_bridge_split_point*0.3)
        beta = int(int_bridge_split_point*0.6)
        gamma = int(int_bridge_split_point*0.1)

        lora_scale = (self.SD_pipeline.cross_attention_kwargs.get("scale", None) if self.SD_pipeline.cross_attention_kwargs is not None else None)

        prompt_embeds = negative_prompt_embeds = None

        prompt_embeds, negative_prompt_embeds = self.SD_pipeline.encode_prompt(
            prompt,
            self.device,
            1,
            self.SD_pipeline.do_classifier_free_guidance,
            negative_prompt=None,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            lora_scale=lora_scale,
            clip_skip=self.SD_pipeline.clip_skip,
        )
        
        if self.SD_pipeline.do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        
        extra_step_kwargs = self.SD_pipeline.prepare_extra_step_kwargs(generator, eta=0.0)
        added_cond_kwargs = None

        # Step 1: process the condition
        if condition_type == "mask":
            if self.bridge_model is not None:
                # add noise to mask
                condition_noisy = self.scheduler_list[0].add_noise(condition,
                                                                   torch.randn_like(condition), 
                                                                   torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*int_bridge_split_point)
                T = torch.ones(batch_size, 1, device=self.device, dtype=condition_noisy.dtype)*int_bridge_split_point
                
                image = supervised_solver(model=self.bridge_model, x_0=condition_noisy, split_point=T) #3,128,128 -> 4,64,64
                    
                if self.noise_reinjection:
                    image = self.scheduler_list[1].add_noise(image,
                                                             torch.randn_like(image), 
                                                             torch.clip(torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*(int_bridge_split_point+alpha), 0,  self.scheduler_list[0].config.num_train_timesteps-1))
                    for q in self.scheduler_list[1].timesteps:
                        if q < t_split: break
                        image = self.SD_step(image, 1, q, prompt_embeds, None, added_cond_kwargs, extra_step_kwargs)
                    
                timestep_cond = None
                if self.unet_list[1].config.time_cond_proj_dim is not None:
                    guidance_scale_tensor = torch.tensor(self.SD_pipeline.guidance_scale - 1).repeat(batch_size * 1)
                    timestep_cond = self.SD_pipeline.get_guidance_scale_embedding(guidance_scale_tensor, embedding_dim=self.unet_list[1].config.time_cond_proj_dim).to(device=self.device, dtype=image.dtype)    
                
            else:
                print("No learnable bridge")
                condition = self.scheduler_list[0].add_noise(condition,
                                                         torch.randn_like(condition), 
                                                         torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*(int_bridge_split_point))
                condition = torch.nn.functional.interpolate(condition, size=(512, 512), mode="bilinear", align_corners=False)
                image = self.SD_pipeline.vae.encode(condition).latent_dist.sample() * self.SD_pipeline.vae.config.scaling_factor
                timestep_cond = None
                if self.unet_list[1].config.time_cond_proj_dim is not None:
                    guidance_scale_tensor = torch.tensor(self.SD_pipeline.guidance_scale - 1).repeat(batch_size * 1)
                    timestep_cond = self.SD_pipeline.get_guidance_scale_embedding(guidance_scale_tensor, embedding_dim=self.unet_list[1].config.time_cond_proj_dim).to(device=self.device, dtype=image.dtype)    
                
                if self.noise_reinjection:
                    image = self.scheduler_list[1].add_noise(image,
                                                             torch.randn_like(image), 
                                                             torch.clip(torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*(int_bridge_split_point+beta), 0, self.scheduler_list[0].config.num_train_timesteps-1))

                    for q in self.scheduler_list[1].timesteps:
                        if q < t_split: break
                        timestep_cond=None
                        image = self.SD_step(image, 1, q, prompt_embeds, timestep_cond, added_cond_kwargs, extra_step_kwargs)
                    
        elif condition_type == "face":
            if self.bridge_model is not None:
                image = self.SD_pipeline.vae.encode(condition).latent_dist.sample() * self.SD_pipeline.vae.config.scaling_factor
                image = self.scheduler_list[0].add_noise(image, 
                                                        torch.randn_like(image), 
                                                        torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*int_bridge_split_point)
                T = torch.ones(batch_size, 1, device=self.device, dtype=image.dtype)*int_bridge_split_point
                image = supervised_solver(model=self.bridge_model, x_0=image, split_point=T) #4,64,64 -> 3,128,128
                
                if self.noise_reinjection:
                    image = self.scheduler_list[1].add_noise(image, 
                                                            torch.randn_like(image), 
                                                            torch.clip(torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*alpha, 0, self.scheduler_list[0].config.num_train_timesteps-1))
                    
            else:
                print("No learnable bridge implemented, only identity bridge is used")
                image = torch.nn.functional.interpolate(condition, size=(128, 128), mode="bilinear", align_corners=False)
                image = self.scheduler_list[1].add_noise(image, 
                                                        torch.randn_like(image), 
                                                        torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*int_bridge_split_point) #was gamma
                
                if self.noise_reinjection:
                    image = self.scheduler_list[1].add_noise(image, 
                                                            torch.randn_like(image), 
                                                            torch.clip(torch.ones(batch_size, 1, device=self.device, dtype=torch.int)*gamma, 0, self.scheduler_list[0].config.num_train_timesteps-1))
                    
                    for q in self.scheduler_list[1].timesteps:
                        if q < t_split: break
                        model_output = self.unet_list[1](image, q).sample
                        image = self.scheduler_list[1].step(model_output, q, image, generator=generator).prev_sample

        # step 2: denoising the processed condition  
        for t in self.progress_bar(self.scheduler_list[0].timesteps):
            if t > t_split:
                continue

            else:
                if condition_type == "mask":
                    image = self.SD_step(image, 1, t, prompt_embeds, None, added_cond_kwargs, extra_step_kwargs)
                        
                elif condition_type == "face":
                    model_output = self.unet_list[1](image, t).sample
                    image = self.scheduler_list[1].step(model_output, t, image, generator=generator).prev_sample                

        if condition_type == "mask":
            image = self.SD_pipeline.vae.decode(image / self.SD_pipeline.vae.config.scaling_factor , return_dict=False, generator=generator)[0] / 2 + 0.5
            return image
        
        elif condition_type == "face":
            image = torch.nn.functional.interpolate(image, size=(512, 512), mode="bilinear", align_corners=False)
            image = (image / 2 + 0.5).clamp(0, 1)
            return image        
    
    def langevin_corrector(self, x, model_out, alpha_cumprod, eta, steps):
        score = (-1 / ((1-alpha_cumprod) ** 0.5)) * ((x - (alpha_cumprod**0.5 * model_out)) / (1-alpha_cumprod)**0.5)
        for i in range(steps):
            x = x + eta*score
        return x
    
    def SD_step(self, image, i, t, prompt_embeds, timestep_cond, added_cond_kwargs, extra_step_kwargs):
        # expand the latents if we are doing classifier free guidance
        latent_model_input = torch.cat([image] * 2) if self.SD_pipeline.do_classifier_free_guidance else image
        
        latent_model_input = self.scheduler_list[i].scale_model_input(latent_model_input, t)
        
        # predict the noise residual
        noise_pred = self.unet_list[i](
            latent_model_input,
            t,
            encoder_hidden_states=prompt_embeds,
            timestep_cond=timestep_cond,
            cross_attention_kwargs=self.SD_pipeline.cross_attention_kwargs,
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False,
        )[0]

        # perform guidance
        if self.SD_pipeline.do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.SD_pipeline.guidance_scale * (noise_pred_text - noise_pred_uncond)

        if self.SD_pipeline.do_classifier_free_guidance and self.SD_pipeline.guidance_rescale > 0.0:
            # Based on 3.4. in https://huggingface.co/papers/2305.08891
            noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=self.SD_pipeline.guidance_rescale)

        # compute the previous noisy sample x_t -> x_t-1
        image = self.scheduler_list[i].step(noise_pred, t, image, **extra_step_kwargs, return_dict=False)[0]
        return image