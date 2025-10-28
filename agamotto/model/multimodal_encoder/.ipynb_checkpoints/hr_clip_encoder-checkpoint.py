import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig

import math
import torch
import torch.nn.functional as F
from typing import List, Optional


def forward_embeddings(self, pixel_values: torch.FloatTensor) -> torch.Tensor:
    batch_size = pixel_values.shape[0]
    target_dtype = self.patch_embedding.weight.dtype
    patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))  # shape = [*, width, grid, grid]
    patch_embeds = patch_embeds.flatten(2).transpose(1, 2)

    class_embeds = self.class_embedding.expand(batch_size, 1, -1)
    embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
    position_embeddings = self.position_embedding(self.position_ids)

    if position_embeddings.shape[1]!=embeddings.shape[1]:
        position_embeddings=resample_pos_embed(position_embeddings,embeddings.shape[1])

    embeddings = embeddings + position_embeddings
    return embeddings


def resample_pos_embed(
        posemb,
        new_size: int,
        num_prefix_tokens: int = 1,
        interpolation: str = 'bicubic',
        antialias: bool = True,
        verbose: bool = False,
):
    new_size=[int(math.sqrt(new_size-num_prefix_tokens)),int(math.sqrt(new_size-num_prefix_tokens))]
    num_pos_tokens = posemb.shape[1] - num_prefix_tokens
    old_size = int(math.sqrt(num_pos_tokens))
    bs=posemb.shape[0]

    if num_prefix_tokens:
        posemb_prefix, posemb = posemb[:,:num_prefix_tokens], posemb[:,num_prefix_tokens:]
    else:
        posemb_prefix, posemb = None, posemb

    # do the interpolation
    embed_dim = posemb.shape[-1]
    orig_dtype = posemb.dtype
    posemb = posemb.float()  # interpolate needs float32
    posemb = posemb.reshape(bs, old_size, old_size, -1).permute(0, 3, 1, 2)
    posemb = F.interpolate(posemb, size=new_size, mode=interpolation, antialias=antialias)
    posemb = posemb.permute(0, 2, 3, 1).reshape(bs, -1, embed_dim)
    posemb = posemb.to(dtype=orig_dtype)

    # add back extra (class, etc) prefix tokens
    if posemb_prefix is not None:
        posemb = torch.cat([posemb_prefix, posemb],1)

    if not torch.jit.is_scripting() and verbose:
        print(f'Resized position embedding: {old_size} to {new_size}.')

    return posemb

class HRCLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False
        self.freeze_vision=args.freeze_vision
        self.input_image_size=args.input_image_size
        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')

        # self.freeze_vision = False
        # self.input_image_size = 448
        # self.vision_tower_name = vision_tower
        # self.select_layer = -2
        # self.select_feature = 'patch'

        if not delay_load:
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)


    def load_model(self):
        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name)
        # checkpointing for clip
        self.vision_tower.vision_model.encoder.gradient_checkpointing =True

        if self.freeze_vision:
            self.vision_tower.requires_grad_(False)

        cls_=self.vision_tower.vision_model.embeddings
        bound_method = forward_embeddings.__get__(cls_, cls_.__class__)
        setattr(cls_, 'forward', bound_method)

        if self.input_image_size is not None:
            self.image_processor.size=self.input_image_size
            self.image_processor.crop_size={
                'height':self.input_image_size,
                'width': self.input_image_size
            }

        self.is_loaded = True
        
    def forward(self, images):
        # 448 image input
        # FIXME: remove the hardcode
        if type(images) is list:
            image_features_1 = []
            image_features_2 = []
            image_features_3 = []
            
            for image in images:
                # Process embeddings
                x = self.vision_tower.vision_model.embeddings(image)
                x = self.vision_tower.vision_model.pre_layrnorm(x[:, 1:])
                hidden_states = []  # Collect intermediate hidden states

                # Forward pass through encoder layers
                for blk in self.vision_tower.vision_model.encoder.layers:
                    if self.training:
                        x = checkpoint(blk.__call__, x, None, None)[0]
                    else:
                        x = blk(x, None, None)[0]
                    hidden_states.append(x)

                # Extract features from selected layers
                image_features_1.append(hidden_states[7][:, :].to(image.dtype))                # [[1,1024,1024],[1,1024,1024]]
                image_features_2.append(hidden_states[15][:, :].to(image.dtype))
                image_features_3.append(hidden_states[self.select_layer][:, :].to(image.dtype))
            
            return image_features_1, image_features_2, image_features_3  #([[1,1024,1024],[1,1024,1024]], [[1,1024,1024],[1,1024,1024]] ,[[1,1024,1024],[1,1024,1024]])
        else:
            # Process embeddings
            x = self.vision_tower.vision_model.embeddings(images)
            x = self.vision_tower.vision_model.pre_layrnorm(x[:, 1:])
            hidden_states = []  # Collect intermediate hidden states

            # Forward pass through encoder layers
            for blk in self.vision_tower.vision_model.encoder.layers:
                if self.training:
                    x = checkpoint(blk.__call__, x, None, None)[0]
                else:
                    x = blk(x, None, None)[0]
                hidden_states.append(x)

            # Extract features from selected layers
            image_features_1 = hidden_states[7][:, :].to(images.dtype)
            image_features_2 = hidden_states[15][:, :].to(images.dtype)
            image_features_3 = hidden_states[self.select_layer][:, :].to(images.dtype)

            return image_features_1, image_features_2, image_features_3

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device


    @property
    def num_attention_heads(self):
        return self.config.num_attention_heads
    @property
    def num_layers(self):
        return self.config.num_hidden_layers
    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2

# if __name__ == '__main__':
#     vision_tower = HRCLIPVisionTower('openai/clip-vit-large-patch14', None)
#     from PIL import Image
#     import pdb

#     # vision_tower.load_model()
#     processor = vision_tower.image_processor

#     def expand2square(pil_img, background_color):
#         width, height = pil_img.size
#         if width == height:
#             return pil_img
#         elif width > height:
#             result = Image.new(pil_img.mode, (width, width), background_color)
#             result.paste(pil_img, (0, (width - height) // 2))
#             return result
#         else:
#             result = Image.new(pil_img.mode, (height, height), background_color)
#             result.paste(pil_img, ((height - width) // 2, 0))
#             return result
#     image = Image.open('assets/llava_v1_5_radar.jpg').convert('RGB')
    
#     image = expand2square(image, tuple(int(x*255) for x in processor.image_mean))
#     image = processor.preprocess(image, return_tensors='pt')['pixel_values'] # (1, 3, 336, 336)

#     features = vision_tower(image)
#     print(features)
    