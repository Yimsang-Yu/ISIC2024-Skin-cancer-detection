"""Data augmentation transforms."""

import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_transforms(img_size=224, center_crop_prob=0.5):
    """Get data augmentation transforms."""    
    data_transforms = {
        "train": A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.OneOf([
                A.CenterCrop(height=int(img_size * 0.85), width=int(img_size * 0.85)),
                A.RandomResizedCrop(size=(img_size, img_size), scale=(0.7, 1.0), ratio=(0.8, 1.2)),
            ], p=center_crop_prob),
            A.Resize(height=img_size, width=img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.1, rotate_limit=30,
                border_mode=cv2.BORDER_CONSTANT, value=0, p=0.5
            ),
            A.OneOf([
                A.CoarseDropout(
                    num_holes_range=(5, 8), hole_height_range=(16, 32),
                    hole_width_range=(16, 32), fill_value=0, p=1.0
                ),
                A.GaussNoise(std_range=(0.02, 0.1), p=1.0),
            ], p=0.3),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ]),
        
        "valid": A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])
    }
    
    return data_transforms
