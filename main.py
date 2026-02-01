import cv2
import numpy as np
import os
from sklearn.cluster import KMeans
import pandas as pd

def extract_advanced_color_features(image_path):
    """Extract comprehensive color features from mineral images"""
    # Load image and convert to appropriate color spaces
    img_data = cv2.imread(image_path)
    if img_data is None:
        return None
        
    img = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    
    # Extract features from different color spaces
    features = {}
    
    # ======== RGB Space Features ========
    for i, ch in enumerate(['R', 'G', 'B']):
        channel = img[:, :, i]
        features.update({
            f'rgb_{ch}_mean': np.mean(channel),
            f'rgb_{ch}_std': np.std(channel),
            f'rgb_{ch}_skew': np.mean((channel - np.mean(channel))**3) / (np.std(channel)**3 + 1e-6),
        })
    
    # ======== HSV Space Features ========
    hue = hsv[:, :, 0].flatten() * 2  # Convert to 0-360 degree range
    features.update({
        'hue_circular_mean': np.arctan2(np.mean(np.sin(np.radians(hue))), 
                                         np.mean(np.cos(np.radians(hue)))),
        'hue_circular_var': 1 - np.sqrt(np.mean(np.sin(np.radians(hue)))**2 + 
                                       np.mean(np.cos(np.radians(hue)))**2),
        'sat_mean': np.mean(hsv[:, :, 1]),
        'val_mean': np.mean(hsv[:, :, 2]),
    })
    
    # ======== CIELAB Space Features ========
    features.update({
        'lab_L_mean': np.mean(lab[:, :, 0]),
        'lab_a_mean': np.mean(lab[:, :, 1]),
        'lab_b_mean': np.mean(lab[:, :, 2]),
        'lab_chroma': np.mean(np.sqrt(lab[:, :, 1]**2 + lab[:, :, 2]**2)),
    })
    
    # ======== Advanced Color Metrics ========
    rg = img[:, :, 0].astype(np.float32) - img[:, :, 1].astype(np.float32)
    yb = 0.5 * (img[:, :, 0].astype(np.float32) + img[:, :, 1].astype(np.float32)) - img[:, :, 2].astype(np.float32)
    features['colorfulness'] = np.sqrt(np.std(rg)**2 + np.std(yb)**2) + 0.3 * np.sqrt(np.mean(rg)**2 + np.mean(yb)**2)
    
    # Dominant color analysis
    pixels = img.reshape(-1, 3)
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    kmeans.fit(pixels)
    
    dominant_colors = kmeans.cluster_centers_
    for i, color in enumerate(dominant_colors):
        features.update({f'dom_color_{i}_R': color[0], 
                         f'dom_color_{i}_G': color[1], 
                         f'dom_color_{i}_B': color[2]})
    
    proportions = np.bincount(kmeans.labels_) / len(kmeans.labels_)
    for i, prop in enumerate(proportions):
        features[f'dom_prop_{i}'] = prop
    
    return features

def extract_dataset_features(dataset_path):
    """Process entire mineral dataset and extract features"""
    features_list = []
    
    for mineral_class in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, mineral_class)
        if not os.path.isdir(class_path):
            continue
            
        print(f"Processing {mineral_class}...")
        for img_file in os.listdir(class_path):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_path, img_file)
                try:
                    features = extract_advanced_color_features(img_path)
                    if features:
                        features['class'] = mineral_class
                        features_list.append(features)
                except Exception as e:
                    print(f"Error processing {img_path}: {str(e)}")
    
    # Create DataFrame and save features
    feature_df = pd.DataFrame(features_list)
    feature_df.to_csv('mineral_color_features.csv', index=False)
    print(f"\nExtraction complete. Saved {len(feature_df)} samples to 'mineral_color_features.csv'")
    return feature_df

# Main execution
if __name__ == "__main__":
    dataset_path = r"C:\Users\achin\Documents\Project-Btech\GAN\data"
    extract_dataset_features(dataset_path)