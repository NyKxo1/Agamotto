# This file is modified from https://github.com/haotian-liu/LLaVA/
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from transformers import SiglipVisionModel, SiglipVisionConfig, SiglipImageProcessor
import os
import seaborn as sns
import os


class SigLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        # self.vision_tower_name = vision_tower
        # self.select_layer = args.mm_vision_select_layer
        # self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')
        # self.freeze_vision = False
        # self.input_image_size = 224
        # self.vision_tower_name = vision_tower
        # self.select_layer = -2
        # self.select_feature = 'patch'
        self.is_loaded = False
        self.freeze_vision=args.freeze_vision
        self.input_image_size=args.input_image_size
        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')

        if not delay_load:
            self.load_model()
        elif getattr(args, 'unfreeze_mm_vision_tower', False):
            self.load_model()
        else:
            self.cfg_only = SiglipVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = SiglipImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = SiglipVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        # self.vision_tower.requires_grad_(False)
        if self.freeze_vision:
            self.vision_tower.requires_grad_(False)

        self.is_loaded = True

    # @torch.no_grad()
    def forward(self, images):
        # if type(images) is list:
        #     image_features_1 = []
        #     image_features_2 = []
        #     image_features_3 = []
        #     for image in images:
        #         image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0), output_hidden_states=True)
        #         image_features_1.append(image_forward_out.hidden_states[7][:, 1:].to(images.dtype))
        #         image_features_2.append(image_forward_out.hidden_states[15][:, 1:].to(images.dtype))
        #         image_features_3.append(image_forward_out.hidden_states[self.select_layer][:, 1:].to(images.dtype))
        # else:
        image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
        image_features_1 = image_forward_outs.hidden_states[8][:, :].to(images.dtype)
        image_features_2 = image_forward_outs.hidden_states[17][:, :].to(images.dtype)
        image_features_3 = image_forward_outs.hidden_states[self.select_layer][:, :].to(images.dtype)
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
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches_per_side(self):
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2
