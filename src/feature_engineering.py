"""Feature engineering for clinical metadata."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

ERR = 1e-8

NUM_COLS = [
    'age_approx', 'clin_size_long_diam_mm',
    'tbp_lv_A', 'tbp_lv_Aext', 'tbp_lv_B', 'tbp_lv_Bext',
    'tbp_lv_C', 'tbp_lv_Cext', 'tbp_lv_H', 'tbp_lv_Hext',
    'tbp_lv_L', 'tbp_lv_Lext', 'tbp_lv_areaMM2', 'tbp_lv_area_perim_ratio',
    'tbp_lv_color_std_mean', 'tbp_lv_deltaA', 'tbp_lv_deltaB', 'tbp_lv_deltaL',
    'tbp_lv_deltaLB', 'tbp_lv_deltaLBnorm', 'tbp_lv_eccentricity', 'tbp_lv_minorAxisMM',
    'tbp_lv_nevi_confidence', 'tbp_lv_norm_border', 'tbp_lv_norm_color', 'tbp_lv_perimeterMM',
    'tbp_lv_radial_color_std_max', 'tbp_lv_stdL', 'tbp_lv_stdLExt', 'tbp_lv_symm_2axis',
    'tbp_lv_symm_2axis_angle', 'tbp_lv_x', 'tbp_lv_y', 'tbp_lv_z',
]

CAT_COLS = [
    'sex', 'anatom_site_general', 'tbp_tile_type', 
    'tbp_lv_location', 'tbp_lv_location_simple', 'attribution'
]

NEW_NUM_COLS = [
    'lesion_size_ratio', 'lesion_shape_index', 'hue_contrast', 'luminance_contrast',
    'lesion_color_difference', 'border_complexity', 'color_uniformity', 'position_distance_3d',
    'perimeter_to_area_ratio', 'area_to_perimeter_ratio', 'lesion_visibility_score',
    'symmetry_border_consistency', 'consistency_symmetry_border', 'color_consistency',
    'consistency_color', 'size_age_interaction', 'hue_color_std_interaction',
    'lesion_severity_index', 'shape_complexity_index', 'color_contrast_index',
    'log_lesion_area', 'normalized_lesion_size', 'mean_hue_difference', 'std_dev_contrast',
    'color_shape_composite_index', 'lesion_orientation_3d', 'overall_color_difference',
    'symmetry_perimeter_interaction', 'comprehensive_lesion_index', 'color_variance_ratio',
    'border_color_interaction', 'border_color_interaction_2', 'size_color_contrast_ratio',
    'age_normalized_nevi_confidence', 'age_normalized_nevi_confidence_2', 'color_asymmetry_index',
    'volume_approximation_3d', 'color_range', 'shape_color_consistency', 'border_length_ratio',
    'age_size_symmetry_index', 'index_age_size_symmetry',
]


def create_features(df_input):
    """Create feature engineering for clinical metadata."""
    df = df_input.copy()
    
    # Fill missing values
    df['age_approx'] = pd.to_numeric(df['age_approx'], errors='coerce')
    df['age_approx'] = df['age_approx'].fillna(df['age_approx'].median())
    
    for col in NUM_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    
    # Basic ratios
    df['lesion_size_ratio'] = df['tbp_lv_minorAxisMM'] / (df['clin_size_long_diam_mm'] + ERR)
    df['lesion_shape_index'] = df['tbp_lv_areaMM2'] / (df['tbp_lv_perimeterMM'] ** 2 + ERR)
    
    # Contrast features
    df['hue_contrast'] = (df['tbp_lv_H'] - df['tbp_lv_Hext']).abs()
    df['luminance_contrast'] = (df['tbp_lv_L'] - df['tbp_lv_Lext']).abs()
    df['lesion_color_difference'] = np.sqrt(
        df['tbp_lv_deltaA']**2 + df['tbp_lv_deltaB']**2 + df['tbp_lv_deltaL']**2
    )
    
    # Border and color
    df['border_complexity'] = df['tbp_lv_norm_border'] + df['tbp_lv_symm_2axis']
    df['color_uniformity'] = df['tbp_lv_color_std_mean'] / (df['tbp_lv_radial_color_std_max'] + ERR)
    
    # 3D position
    df['position_distance_3d'] = np.sqrt(
        df['tbp_lv_x']**2 + df['tbp_lv_y']**2 + df['tbp_lv_z']**2
    )
    
    # Area-perimeter
    df['perimeter_to_area_ratio'] = df['tbp_lv_perimeterMM'] / (df['tbp_lv_areaMM2'] + ERR)
    df['area_to_perimeter_ratio'] = df['tbp_lv_areaMM2'] / (df['tbp_lv_perimeterMM'] + ERR)
    
    # Visibility and symmetry
    df['lesion_visibility_score'] = df['tbp_lv_deltaLBnorm'] + df['tbp_lv_norm_color']
    df['symmetry_border_consistency'] = df['tbp_lv_symm_2axis'] * df['tbp_lv_norm_border']
    df['consistency_symmetry_border'] = (
        df['tbp_lv_symm_2axis'] * df['tbp_lv_norm_border'] / 
        (df['tbp_lv_symm_2axis'] + df['tbp_lv_norm_border'] + ERR)
    )
    
    # Color consistency
    df['color_consistency'] = df['tbp_lv_stdL'] / (df['tbp_lv_Lext'] + ERR)
    df['consistency_color'] = (
        df['tbp_lv_stdL'] * df['tbp_lv_Lext'] / 
        (df['tbp_lv_stdL'] + df['tbp_lv_Lext'] + ERR)
    )
    
    # Interactions
    df['size_age_interaction'] = df['clin_size_long_diam_mm'] * df['age_approx']
    df['hue_color_std_interaction'] = df['tbp_lv_H'] * df['tbp_lv_color_std_mean']
    
    # Composite indices
    df['lesion_severity_index'] = (
        df['tbp_lv_norm_border'] + df['tbp_lv_norm_color'] + df['tbp_lv_eccentricity']
    ) / 3
    df['shape_complexity_index'] = df['border_complexity'] + df['lesion_shape_index']
    df['color_contrast_index'] = (
        df['tbp_lv_deltaA'] + df['tbp_lv_deltaB'] + 
        df['tbp_lv_deltaL'] + df['tbp_lv_deltaLBnorm']
    )
    
    # Log and normalized
    df['log_lesion_area'] = np.log(df['tbp_lv_areaMM2'] + 1)
    df['normalized_lesion_size'] = df['clin_size_long_diam_mm'] / (df['age_approx'] + ERR)
    
    # Hue features
    df['mean_hue_difference'] = (df['tbp_lv_H'] + df['tbp_lv_Hext']) / 2
    df['std_dev_contrast'] = np.sqrt(
        (df['tbp_lv_deltaA']**2 + df['tbp_lv_deltaB']**2 + df['tbp_lv_deltaL']**2) / 3
    )
    
    # Composite
    df['color_shape_composite_index'] = (
        df['tbp_lv_color_std_mean'] + df['tbp_lv_area_perim_ratio'] + df['tbp_lv_symm_2axis']
    ) / 3
    df['lesion_orientation_3d'] = np.arctan2(df['tbp_lv_y'], df['tbp_lv_x'] + ERR)
    df['overall_color_difference'] = (
        df['tbp_lv_deltaA'] + df['tbp_lv_deltaB'] + df['tbp_lv_deltaL']
    ) / 3
    
    # Symmetry-perimeter
    df['symmetry_perimeter_interaction'] = df['tbp_lv_symm_2axis'] * df['tbp_lv_perimeterMM']
    df['comprehensive_lesion_index'] = (
        df['tbp_lv_area_perim_ratio'] + df['tbp_lv_eccentricity'] + 
        df['tbp_lv_norm_color'] + df['tbp_lv_symm_2axis']
    ) / 4
    
    # Color variance
    df['color_variance_ratio'] = df['tbp_lv_color_std_mean'] / (df['tbp_lv_stdLExt'] + ERR)
    df['border_color_interaction'] = df['tbp_lv_norm_border'] * df['tbp_lv_norm_color']
    df['border_color_interaction_2'] = (
        df['tbp_lv_norm_border'] * df['tbp_lv_norm_color'] / 
        (df['tbp_lv_norm_border'] + df['tbp_lv_norm_color'] + ERR)
    )
    
    # Size-contrast
    df['size_color_contrast_ratio'] = df['clin_size_long_diam_mm'] / (df['tbp_lv_deltaLBnorm'] + ERR)
    df['age_normalized_nevi_confidence'] = df['tbp_lv_nevi_confidence'] / (df['age_approx'] + ERR)
    df['age_normalized_nevi_confidence_2'] = np.sqrt(
        df['clin_size_long_diam_mm']**2 + df['age_approx']**2
    )
    
    # Asymmetry
    df['color_asymmetry_index'] = df['tbp_lv_radial_color_std_max'] * df['tbp_lv_symm_2axis']
    
    # Volume and range
    df['volume_approximation_3d'] = df['tbp_lv_areaMM2'] * np.sqrt(
        df['tbp_lv_x']**2 + df['tbp_lv_y']**2 + df['tbp_lv_z']**2
    )
    df['color_range'] = (
        (df['tbp_lv_L'] - df['tbp_lv_Lext']).abs() + 
        (df['tbp_lv_A'] - df['tbp_lv_Aext']).abs() + 
        (df['tbp_lv_B'] - df['tbp_lv_Bext']).abs()
    )
    
    # Shape-color
    df['shape_color_consistency'] = df['tbp_lv_eccentricity'] * df['tbp_lv_color_std_mean']
    df['border_length_ratio'] = df['tbp_lv_perimeterMM'] / (
        2 * np.pi * np.sqrt(df['tbp_lv_areaMM2'] / np.pi + ERR)
    )
    
    # Age-size-symmetry
    df['age_size_symmetry_index'] = (
        df['age_approx'] * df['clin_size_long_diam_mm'] * df['tbp_lv_symm_2axis']
    )
    df['index_age_size_symmetry'] = (
        df['age_approx'] * df['tbp_lv_areaMM2'] * df['tbp_lv_symm_2axis']
    )
    
    return df


def add_patient_level_features(df_input):
    """Add patient-level normalized features."""
    df = df_input.copy()
    all_num_cols = [col for col in NUM_COLS + NEW_NUM_COLS if col in df.columns]
    
    for col in all_num_cols:
        patient_mean = df.groupby('patient_id')[col].transform('mean')
        patient_std = df.groupby('patient_id')[col].transform('std').fillna(1)
        df[f'{col}_patient_norm'] = (df[col] - patient_mean) / (patient_std + ERR)
    
    df['count_per_patient'] = df.groupby('patient_id')['isic_id'].transform('count')
    
    for col in CAT_COLS:
        if col in df.columns:
            df[f'{col}_count'] = df.groupby(['patient_id', col])['isic_id'].transform('count')
    
    return df


def get_feature_columns():
    """Get list of all feature columns."""
    norm_cols = [f'{col}_patient_norm' for col in NUM_COLS + NEW_NUM_COLS]
    count_cols = ['count_per_patient'] + [f'{col}_count' for col in CAT_COLS]
    return NUM_COLS + NEW_NUM_COLS + CAT_COLS + norm_cols + count_cols


def read_and_process_data(path, id_col='isic_id'):
    """Read and preprocess clinical metadata."""
    df = pd.read_csv(path)
    df = create_features(df)
    df = add_patient_level_features(df)
    df = df.set_index(id_col)
    return df


def encode_categorical(df_train, df_test=None, cat_cols=None):
    """Apply One-Hot encoding to categorical columns."""
    if cat_cols is None:
        cat_cols = CAT_COLS
        
    cols_to_encode = [col for col in cat_cols if col in df_train.columns]
    encoder = OneHotEncoder(sparse_output=False, dtype=np.int32, handle_unknown='ignore')
    encoder.fit(df_train[cols_to_encode])
    
    new_cat_cols = [f'onehot_{i}' for i in range(len(encoder.get_feature_names_out()))]
    
    df_train[new_cat_cols] = encoder.transform(df_train[cols_to_encode])
    df_train[new_cat_cols] = df_train[new_cat_cols].astype('category')
    
    if df_test is not None:
        df_test[new_cat_cols] = encoder.transform(df_test[cols_to_encode])
        df_test[new_cat_cols] = df_test[new_cat_cols].astype('category')
        return df_train, df_test, new_cat_cols, encoder
    
    return df_train, new_cat_cols, encoder
