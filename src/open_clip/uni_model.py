import timm
import torch


def create_empty_uni():
    model = timm.create_model(
        "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True
    )
    return model


def load_uni(checkpoint: str):
    model = timm.create_model(
        "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    # vtransform = transforms.Compose(
    #     [
    #         transforms.Resize(224),
    #         transforms.ToTensor(),
    #         transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    #     ]
    # )
    # model.eval()
    return model