import logging
from transformers import ViTModel
from torch import nn
import torch
import timm

def load_uni2h_model():
    # pretrained=True needed to load UNI2-h weights (and download weights for the first time)
    from .hf_login import login_to_hf
    login_to_hf()
    timm_kwargs = {
                'img_size': 224, 
                'patch_size': 14, 
                'depth': 24,
                'num_heads': 24,
                'init_values': 1e-5, 
                'embed_dim': 1536,
                'mlp_ratio': 2.66667*2,
                'num_classes': 0, 
                'no_embed_class': True,
                'mlp_layer': timm.layers.SwiGLUPacked, 
                'act_layer': torch.nn.SiLU, 
                'reg_tokens': 8, 
                'dynamic_img_size': True
            }
    model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **timm_kwargs)
    # transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    return model


class HfVisionModel(nn.Module):
    def __init__(self, 
                 hf_model_name_or_path: str,
                 virchow2_special_configs=False,
                 uni2h_special_configs=False
                 ) -> None:
        super().__init__()
        if virchow2_special_configs:
            from timm.layers import SwiGLUPacked
            visual = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
            self.trunk = visual
            self.is_virchow2 = True
            self.is_uni2h = False
        elif uni2h_special_configs:
            self.trunk = load_uni2h_model()
            self.is_uni2h = True
            self.is_virchow2 = False
        else:
            self.trunk = ViTModel.from_pretrained(hf_model_name_or_path)
            self.is_virchow2 = False
            self.is_uni2h = False

    def forward(self, x):
        out = self.trunk(x)
        # print(out.last_hidden_state.shape)
        # print(out.pooler_output.shape)
        # exit()
        # return out.pooler_output
        if self.is_virchow2:
            return out[:, 0]
        elif self.is_uni2h:
            return out
        else:
            return out.pooler_output
        
    def lock(self, unlocked_groups=0, freeze_bn_stats=False):
        # like the timm.lock function
        # self.trunk.lock(unlocked_groups=unlocked_groups, freeze_bn_stats=freeze_bn_stats)
        # the parameters is meanless, just for compatibility. it freezes all parameters with disabling requires_grad
        for _, param in self.trunk.named_parameters():
            param.requires_grad = False
