# This file is modified from https://github.com/haotian-liu/LLaVA/
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig
from PIL import Image
import seaborn as sns
import os


class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        # self.freeze_vision = False
        # self.input_image_size = 336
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
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        # self.vision_tower.requires_grad_(False)
        if self.freeze_vision:
            self.vision_tower.requires_grad_(False)

        self.is_loaded = True
    @torch.no_grad()
    def forward(self, images):
        image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
        
        # 低层特征：第2~8层 => hidden_states[1] ~ hidden_states[7]
        # print(len(image_forward_outs.hidden_states))
        layer1 = image_forward_outs.hidden_states[0][:, 1:].to(images.dtype)
        layer2 = image_forward_outs.hidden_states[1][:, 1:].to(images.dtype)
        layer3 = image_forward_outs.hidden_states[2][:, 1:].to(images.dtype)
        layer4 = image_forward_outs.hidden_states[3][:, 1:].to(images.dtype)
        layer5 = image_forward_outs.hidden_states[4][:, 1:].to(images.dtype)
        layer6 = image_forward_outs.hidden_states[5][:, 1:].to(images.dtype)
        layer7 = image_forward_outs.hidden_states[6][:, 1:].to(images.dtype)
        layer8 = image_forward_outs.hidden_states[7][:, 1:].to(images.dtype)
        layer9  = image_forward_outs.hidden_states[8][:, 1:].to(images.dtype)
        layer10 = image_forward_outs.hidden_states[9][:, 1:].to(images.dtype)
        layer11 = image_forward_outs.hidden_states[10][:, 1:].to(images.dtype)
        layer12 = image_forward_outs.hidden_states[11][:, 1:].to(images.dtype)
        image_features_1 = (layer1 + layer2 + layer3 + layer4 + layer5 + layer6 + layer7 + layer8 + layer9 + layer10 + layer11 + layer12) / 12
        
        layer13 = image_forward_outs.hidden_states[12][:, 1:].to(images.dtype)
        layer14 = image_forward_outs.hidden_states[13][:, 1:].to(images.dtype)
        layer15 = image_forward_outs.hidden_states[14][:, 1:].to(images.dtype)
        layer16 = image_forward_outs.hidden_states[15][:, 1:].to(images.dtype)
        layer17 = image_forward_outs.hidden_states[16][:, 1:].to(images.dtype)
        layer18 = image_forward_outs.hidden_states[17][:, 1:].to(images.dtype)
        layer19 = image_forward_outs.hidden_states[18][:, 1:].to(images.dtype)
        layer20 = image_forward_outs.hidden_states[19][:, 1:].to(images.dtype)
        layer21 = image_forward_outs.hidden_states[20][:, 1:].to(images.dtype)
        layer22 = image_forward_outs.hidden_states[21][:, 1:].to(images.dtype)
        layer23 = image_forward_outs.hidden_states[22][:, 1:].to(images.dtype)
        layer24 = image_forward_outs.hidden_states[23][:, 1:].to(images.dtype)
        image_features_2 = (layer13 + layer14 + layer15 + layer16 + layer17 + layer18 + layer19 + layer20 + layer21 + layer22 + layer23 + layer24) / 12

        return image_features_1, image_features_2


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

