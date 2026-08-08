# Copyright 2024 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RegionalFluxKontextPipeline: regional-prompted image editing on FLUX.1 Kontext [dev].

Unlike the other three files in this directory, this file is NOT vendored from
instantX-research/Regional-Prompting-FLUX (see NOTICE.md) - it's original code
written for this project that applies the *same regional-attention technique* to
`diffusers`' `FluxKontextPipeline` (added in `diffusers==0.35`, well after the
`diffusers==0.31.0` this directory's other three files target - see
`requirements-kontext.txt` / README for why Kontext needs its own, newer, isolated
env). It reuses `transformer_flux.py` from this same directory completely
unmodified: that patched `FluxTransformer2DModel.forward()` already accepts
`regional_attention_mask` / `base_ratio` / `encoder_hidden_states_base` via
`joint_attention_kwargs` and simply no-ops any ControlNet-only inputs it never
receives (`controlnet_block_samples=None`), so it works for Kontext with zero
changes - only the *pipeline* driving it needs to be new.

Key difference from `pipeline_flux_controlnet_regional.RegionalFluxControlNetPipeline`:
there is no ControlNet and no img2img `strength` blend here. Kontext's own native
editing mechanism is to VAE-encode the *unnoised* source image and concatenate its
tokens onto the noise-latent sequence at every denoising step (see
`FluxKontextPipeline.prepare_latents` / `__call__` in the installed `diffusers`
package) - the transformer attends across [text, noise-latent, context-image] all
at once. That context-image conditioning is what keeps structure/identity anchored
to the input; it replaces both ControlNet (structure) and img2img strength
(appearance) from the flux1-dev pipeline in one mechanism, so this pipeline needs
neither - "this model does not have a LoRA so that will not be needed" applies
equally to ControlNet/strength here, since Kontext's context-image conditioning
already subsumes what they were standing in for.

Regional masks are reused identically for *both* halves of the concatenated
sequence (noise-latent tokens and context-image tokens): the source image is
resized to *exactly* the generation `(height, width)` instead of snapped to
Kontext's own preferred-resolution buckets (`_auto_resize=True` upstream, disabled
here), specifically so the two halves share one spatial grid and one region-mask
tensor lines up with both. This gives each region's LEGO-ified text prompt direct
attention access to that same region's own *unedited* source pixels, not just the
whole photo undifferentiated - a tighter version of the source-grounding that
ControlNet+img2img provided in the other pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

from diffusers.image_processor import PipelineImageInput
from diffusers.pipelines.flux.pipeline_flux_kontext import (
    FluxKontextPipeline,
    calculate_shift,
    retrieve_timesteps,
)
from diffusers.pipelines.flux.pipeline_output import FluxPipelineOutput


class RegionalFluxKontextPipeline(FluxKontextPipeline):
    """`FluxKontextPipeline` + the regional-prompting technique from
    `pipeline_flux_controlnet_regional.RegionalFluxControlNetPipeline`'s
    `RegionalFluxAttnProcessor2_0` (via the shared, unmodified `transformer_flux.py`),
    minus ControlNet/img2img - Kontext's own image-context conditioning (see module
    docstring) replaces what those provided.
    """

    @torch.no_grad()
    def __call__(
        self,
        image: PipelineImageInput,
        prompt: Union[str, List[str]] = None,
        prompt_2: Optional[Union[str, List[str]]] = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 28,
        guidance_scale: float = 3.5,
        mask_inject_steps: int = 10,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        max_sequence_length: int = 512,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
    ):
        """Runs one regional-prompted Kontext editing pass.

        `joint_attention_kwargs` must contain `regional_prompts` / `regional_masks`
        (parallel lists - the last entry is conventionally the background prompt/mask,
        matching `regional_generate.generate`'s convention) and `base_ratio`, and may
        contain `double_inject_blocks_interval` / `single_inject_blocks_interval`.
        `regional_masks` entries are 2D tensors already resized to the packed latent
        grid (`height // 16, width // 16` - see `kontext_regional_generate.generate`
        and `mask_utils.to_latent_tensor(..., vae_scale_factor=16)`).

        `prompt` is the whole-image base/global prompt: it's what every step uses once
        `mask_inject_steps` is reached (regional masking turns off, generation
        continues resolving into one coherent image), and what blends against the
        regional prompts before that via `base_ratio`, exactly like the flux1-dev
        pipeline's `base_prompt`.
        """
        device = self.transformer.device
        batch_size = 1

        # Force the source image onto the *exact* generation grid instead of
        # Kontext's own preferred-resolution snapping - see module docstring for why
        # this alignment matters for reusing one region-mask tensor across both
        # halves of the concatenated sequence.
        image = self.image_processor.resize(image, height, width)
        image = self.image_processor.preprocess(image, height, width).to(device=device, dtype=self.vae.dtype)

        prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            device=device,
            num_images_per_prompt=1,
            max_sequence_length=max_sequence_length,
        )

        regional_prompts = joint_attention_kwargs["regional_prompts"]
        regional_masks = joint_attention_kwargs["regional_masks"]
        base_ratio = joint_attention_kwargs["base_ratio"]

        # grid_h/grid_w matches FluxKontextPipeline.prepare_latents' packed sequence
        # grid exactly (`2 * (height // (vae_scale_factor * 2))`, then packed 2x2 ->
        # halved again = height // 16), NOT the flux1-dev regional pipeline's own
        # `height // vae_scale_factor` (8) convention - that pipeline's mask grid and
        # this one's are not interchangeable, see `kontext_pipeline.py`.
        grid_h, grid_w = height // 16, width // 16
        noise_seq_len = grid_h * grid_w

        conds = []
        masks = []
        for regional_prompt, regional_mask in zip(regional_prompts, regional_masks):
            regional_prompt_embeds, _, _ = self.encode_prompt(
                prompt=regional_prompt,
                prompt_2=regional_prompt,
                device=device,
                num_images_per_prompt=1,
                max_sequence_length=max_sequence_length,
            )
            conds.append(regional_prompt_embeds)

            if regional_mask is not None:
                resized = torch.nn.functional.interpolate(
                    regional_mask[None, None, :, :], (grid_h, grid_w), mode="nearest-exact"
                ).flatten()
            else:
                resized = torch.ones(noise_seq_len, device=device)
            # Same spatial mask for the noise-latent half AND the context-image half
            # of the concatenated sequence (see module docstring) - order matches
            # `torch.cat([latents, image_latents], dim=1)` below (noise first).
            doubled = resized.repeat(2)
            masks.append(doubled.unsqueeze(1).repeat(1, regional_prompt_embeds.size(1)))

        regional_embeds = torch.cat(conds, dim=1)
        encoder_seq_len = regional_embeds.shape[1]
        hidden_seq_len = noise_seq_len * 2  # noise-latent tokens + context-image tokens

        # Build the joint [text; image] boolean attention mask - identical
        # construction to `RegionalFluxControlNetPipeline.__call__`, just sized for
        # the doubled (noise + context) hidden sequence.
        regional_attention_mask = torch.zeros(
            (encoder_seq_len + hidden_seq_len, encoder_seq_len + hidden_seq_len),
            device=device,
            dtype=torch.bool,
        )
        num_regions = len(masks)
        each_prompt_seq_len = encoder_seq_len // num_regions
        self_attend_masks = torch.zeros((hidden_seq_len, hidden_seq_len), device=device, dtype=torch.bool)
        union_masks = torch.zeros((hidden_seq_len, hidden_seq_len), device=device, dtype=torch.bool)

        for i in range(num_regions):
            regional_attention_mask[
                i * each_prompt_seq_len : (i + 1) * each_prompt_seq_len,
                i * each_prompt_seq_len : (i + 1) * each_prompt_seq_len,
            ] = True
            regional_attention_mask[
                i * each_prompt_seq_len : (i + 1) * each_prompt_seq_len, encoder_seq_len:
            ] = masks[i].transpose(-1, -2)
            regional_attention_mask[
                encoder_seq_len:, i * each_prompt_seq_len : (i + 1) * each_prompt_seq_len
            ] = masks[i]

            img_size_masks = masks[i][:, :1].repeat(1, hidden_seq_len)
            img_size_masks_t = img_size_masks.transpose(-1, -2)
            self_attend_masks = torch.logical_or(self_attend_masks, torch.logical_and(img_size_masks, img_size_masks_t))
            union_masks = torch.logical_or(union_masks, torch.logical_or(img_size_masks, img_size_masks_t))

        background_masks = torch.logical_not(union_masks)
        regional_attention_mask[encoder_seq_len:, encoder_seq_len:] = torch.logical_or(
            background_masks, self_attend_masks
        )

        num_channels_latents = self.transformer.config.in_channels // 4
        latents, image_latents, latent_ids, image_ids = self.prepare_latents(
            image,
            batch_size,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents=None,
        )
        latent_ids_full = torch.cat([latent_ids, image_ids], dim=0) if image_ids is not None else latent_ids

        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        image_seq_len = latents.shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        self.scheduler.set_begin_index(0)
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)

        # As in the flux1-dev regional pipeline: if too few steps remain for
        # mask_inject_steps to leave a coherence pass, clamp it so at least one
        # global-prompt step always runs at the end.
        mask_inject_steps = max(1, min(mask_inject_steps, num_inference_steps - 1))

        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        else:
            guidance = None

        double_interval = joint_attention_kwargs.get(
            "double_inject_blocks_interval", len(self.transformer.transformer_blocks)
        )
        single_interval = joint_attention_kwargs.get(
            "single_inject_blocks_interval", len(self.transformer.single_transformer_blocks)
        )

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                regional_step = i < mask_inject_steps
                chosen_prompt_embeds = regional_embeds if regional_step else prompt_embeds
                step_base_ratio = base_ratio if regional_step else None

                latent_model_input = (
                    torch.cat([latents, image_latents], dim=1) if image_latents is not None else latents
                )
                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                noise_pred = self.transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep / 1000,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=chosen_prompt_embeds,
                    encoder_hidden_states_base=prompt_embeds,
                    base_ratio=step_base_ratio,
                    txt_ids=text_ids,
                    img_ids=latent_ids_full,
                    joint_attention_kwargs={
                        "single_inject_blocks_interval": single_interval,
                        "double_inject_blocks_interval": double_interval,
                        "regional_attention_mask": regional_attention_mask if regional_step else None,
                    },
                    return_dict=False,
                )[0]
                # Drop the context-image-token predictions - only the noise-latent
                # portion feeds the scheduler (matches upstream FluxKontextPipeline).
                noise_pred = noise_pred[:, : latents.size(1)]

                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                if latents.dtype != latents_dtype and torch.backends.mps.is_available():
                    latents = latents.to(latents_dtype)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

        if output_type == "latent":
            image_out = latents
        else:
            latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
            latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
            image_out = self.vae.decode(latents, return_dict=False)[0]
            image_out = self.image_processor.postprocess(image_out, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image_out,)
        return FluxPipelineOutput(images=image_out)
