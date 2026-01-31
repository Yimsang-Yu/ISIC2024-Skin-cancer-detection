# ISIC 2024 - Skin Cancer Detection with 3D-Total-body photography

![Grad-CAM Example](assets/output.png)
![Grad-CAM Example](assets/sample.png)

##  Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    ISIC 2024                                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────┐      ┌─────────────────────────────┐   │
│  │  Image Model    │      │      Tabular Model          │   │
│  │                 │      │                             │   │
│  │ EfficientNet-B0 │      │  Feature Engineering        │   │
│  │ + GeM Pooling   │      │  (70+ engineered features)  │   │
│  │ + Focal Loss    │      │                             │   │
│  └────────┬────────┘      └──────────────┬──────────────┘   │
│           │                              │                  │
│           │      Image_pred              │                  │
│           └──────────────┬───────────────┘                  │
│                          ▼                                  │
│              ┌───────────────────────┐                      │
│              │        LightGBM       │                      │
│              │                       │                      │
│              └───────────┬───────────┘                      │
│                          ▼                                  │
│                  Final Prediction                           │
└─────────────────────────────────────────────────────────────┘

```
**Evaluation Metric:** Partial AUC (pAUC) at 80% True Positive Rate

### Key Components
- **Data Processing:** Downsampling + WeightedRandomSampler + StratifiedGroupKFold
- **Augmentations:** CutMix, CenterCrop, ColorJitter, CoarseDropout
- **Image Model:** EfficientNet-B0 with GeM Pooling + Focal Loss
- **Visualization:** Grad-CAM
- **Tabular Model:** LightGBM ensemble

## Project Structure

```
ISIC-2024-Skin-Cancer-Detection/
│
├── assets/                  
│   ├── output.png
│   └── sample.png
│
├── configs/                 
│   └── config.yaml          
│
├── src/                     
│   ├── __init__.py
│   ├── config.py            
│   ├── dataset.py           
│   ├── transforms.py        
│   ├── models.py            
│   ├── losses.py            
│   ├── trainer.py           
│   ├── feature_engineering.py  
│   ├── inference.py         
│   └── utils.py             
│
├── scripts/                 
│   └── train.py             
│
├── notebooks/               
│   └── ISIC2024 skin cancer prediction.ipynb
│
├── checkpoints/             
├── outputs/                 
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

### Data Preparation

Download the data from [Kaggle](https://www.kaggle.com/competitions/isic-2024-challenge/data) and place it in `kaggle/input/isic-2024-challenge/` like this:

```
kaggle/input/isic-2024-challenge/
├── train-metadata.csv
├── test-metadata.csv
├── sample_submission.csv
├── train-image/
│   └── image/
└── test-image.hdf5
```

### Training

```bash
# Run training script
python scripts/train.py

# Or 
jupyter notebook notebooks/isic-training-baseline.ipynb
```

### Configuration
Edit `configs/config.yaml` or `src/config.py` to modify training parameters:

## Feature Engineering
Thanks to the Kaggle community for the insights and part of the codes
Engineered features from clinical metadata:
- **Geometry:** lesion_size_ratio, lesion_shape_index, border_complexity
- **Color:** hue_contrast, luminance_contrast, color_uniformity
- **3D Position:** position_distance_3d, lesion_orientation_3d
- **Patient-level:** normalized features, count statistics
