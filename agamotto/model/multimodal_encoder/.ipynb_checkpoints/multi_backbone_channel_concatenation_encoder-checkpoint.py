import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from copy import deepcopy
import random
import math
import matplotlib.pyplot as plt
import seaborn as sns
import os
from PIL import Image


from agamotto.model.multimodal_encoder.hr_clip_encoder import HRCLIPVisionTower
from agamotto.model.multimodal_encoder.hr_siglip_encoder import HRSigLIPVisionTower
from agamotto.model.multimodal_encoder.siglip_encoder import SigLIPVisionTower

from agamotto.model.multimodal_encoder.clip_encoder import CLIPVisionTower
from agamotto.model.multimodal_encoder.DinoV2 import Dinov2VisionTower
from agamotto.model.multimodal_encoder.convnext_encoder import ConvNextVisionTower

from transformers import SiglipImageProcessor

class MultiBackboneChannelConcatenationVisionTower(nn.Module):
    def __init__(self,
                 vision_tower,
                 args,
                 grid_size=16):
        
        super().__init__()

        self.is_loaded = False
        self.grid_size = grid_size
        self.num_tokens = self.grid_size ** 2
        
        vision_tower_name_list = vision_tower.split(";")
        self.input_image_size = 224 # hardcode
        self.load_vision_towers(vision_tower_name_list, args)
      
    def load_vision_towers(self, vision_tower_name_list, args):
        self.vision_towers = nn.ModuleList()
        for name in vision_tower_name_list:
            if name == 'siglip':
                siglip_args = deepcopy(args)
                siglip_args.input_image_size = 384 
                siglip_args.freeze_vision = False
                siglip_vision_tower = SigLIPVisionTower('google/siglip-so400m-patch14-384', siglip_args)     
                siglip_vision_tower.load_model()
                self.vision_towers.append(siglip_vision_tower)

            elif name == 'clip':
                clip_args = deepcopy(args)
                clip_args.input_image_size = 224 
                clip_args.freeze_vision = False
                clip_vision_tower = CLIPVisionTower("openai/clip-vit-large-patch14", clip_args)     
                clip_vision_tower.load_model()
                self.vision_towers.append(clip_vision_tower)
            
            elif name == 'clip-336':
                clip_args = deepcopy(args)
                clip_args.input_image_size = 336 
                clip_args.freeze_vision = False
                clip_vision_tower = CLIPVisionTower("openai/clip-vit-large-patch14-336", clip_args)     
                clip_vision_tower.load_model()
                self.vision_towers.append(clip_vision_tower)
            
            elif name == 'DinoV2':
                dino_args = deepcopy(args)
                dino_args.input_image_size = 224
                dino_args.freeze_vision = False
                dino_vision_tower = Dinov2VisionTower('facebook/dinov2-large', dino_args)
                dino_vision_tower.load_model()
                self.vision_towers.append(dino_vision_tower)
            
        
        self.image_processor = clip_vision_tower.image_processor
        self.is_loaded = True

    def load_model(self):
        assert self.is_loaded, "All the vision encoders should be loaded during initialization!"


    def forward(self, x):
        # Handle both single image and list of images input
        features_1, features_2 = [], []
        for vision_tower in self.vision_towers:
            image_features_1, image_features_2 = vision_tower(x)
            features_1.append(image_features_1) 
            features_2.append(image_features_2)
        return features_1, features_2
    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return next(self.clip_vision_tower.parameters()).dtype

    @property
    def device(self):
        return next(self.clip_vision_tower.parameters()).device

    @property
    def config(self):
        assert NotImplementedError
        pass

    @property
    def hidden_size(self):
        return 1024

    @property
    def num_patches(self):
        return self.num_tokens

