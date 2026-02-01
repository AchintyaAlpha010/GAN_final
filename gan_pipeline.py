import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tqdm import tqdm
import shutil

# ==============================================================================
# CONFIGURATION
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR_ORIGINAL = os.path.join(BASE_DIR, "data")
DATA_DIR_BALANCED = os.path.join(BASE_DIR, "data_balanced")

# GAN Settings
IMG_SIZE = 128      # Final Output Size (Project Standard)
GAN_IMG_SIZE = 64   # Training Size (Smaller = Faster Training)
LATENT_DIM = 100
BATCH_SIZE = 32
EPOCHS = 300        # Adjust based on your time constraints (300-500 is standard for simple tasks)

# ==============================================================================
# 1. GAN ARCHITECTURE (DCGAN)
# ==============================================================================
def build_generator():
    model = models.Sequential()
    n_nodes = 128 * 8 * 8
    model.add(layers.Dense(n_nodes, input_dim=LATENT_DIM))
    model.add(layers.LeakyReLU(alpha=0.2))
    model.add(layers.Reshape((8, 8, 128)))
    
    # Upsample to 16x16
    model.add(layers.Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
    model.add(layers.LeakyReLU(alpha=0.2))
    
    # Upsample to 32x32
    model.add(layers.Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
    model.add(layers.LeakyReLU(alpha=0.2))
    
    # Upsample to 64x64
    model.add(layers.Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
    model.add(layers.LeakyReLU(alpha=0.2))
    
    # Output layer
    model.add(layers.Conv2D(3, (3,3), activation='tanh', padding='same'))
    return model

def build_discriminator():
    model = models.Sequential()
    # Input: 64x64
    model.add(layers.Conv2D(64, (3,3), strides=(2,2), padding='same', input_shape=(GAN_IMG_SIZE, GAN_IMG_SIZE, 3)))
    model.add(layers.LeakyReLU(alpha=0.2))
    model.add(layers.Dropout(0.4))
    
    # Downsample to 16x16
    model.add(layers.Conv2D(128, (3,3), strides=(2,2), padding='same'))
    model.add(layers.LeakyReLU(alpha=0.2))
    model.add(layers.Dropout(0.4))
    
    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation='sigmoid'))
    
    opt = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
    model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
    return model

def build_gan(g_model, d_model):
    d_model.trainable = False
    model = models.Sequential([g_model, d_model])
    opt = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
    model.compile(loss='binary_crossentropy', optimizer=opt)
    return model

# ==============================================================================
# 2. TRAINING UTILS
# ==============================================================================
def load_real_images(path):
    """Loads images and resizes them to 64x64 for GAN training"""
    X = []
    if not os.path.exists(path):
        return np.array([])
    for file in os.listdir(path):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            img = cv2.imread(os.path.join(path, file))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (GAN_IMG_SIZE, GAN_IMG_SIZE))
                X.append(img)
    if len(X) == 0: return np.array([])
    # Normalize to [-1, 1]
    return (np.array(X) - 127.5) / 127.5 

def train_and_generate(class_name, input_path, output_path, needed_count):
    print(f"\n⚡ Training GAN for '{class_name}' (Target: +{needed_count} images)")
    
    dataset = load_real_images(input_path)
    if len(dataset) < 5:
        print(f"   ⚠️ Skipping {class_name} (Too few images to train GAN, need > 5)")
        return

    # Initialize Models
    d_model = build_discriminator()
    g_model = build_generator()
    gan_model = build_gan(g_model, d_model)
    
    # Calculate batches
    bat_per_epo = int(dataset.shape[0] / BATCH_SIZE)
    if bat_per_epo == 0: bat_per_epo = 1
    
    # Training Loop
    progress = tqdm(range(EPOCHS), desc=f"   Training {class_name}", leave=False)
    for _ in progress:
        for _ in range(bat_per_epo):
            # 1. Train Discriminator
            idx = np.random.randint(0, dataset.shape[0], BATCH_SIZE // 2)
            X_real = dataset[idx]
            y_real = np.ones((BATCH_SIZE // 2, 1))
            d_loss1, _ = d_model.train_on_batch(X_real, y_real)
            
            noise = np.random.randn(BATCH_SIZE // 2, LATENT_DIM)
            X_fake = g_model.predict(noise, verbose=0)
            y_fake = np.zeros((BATCH_SIZE // 2, 1))
            d_loss2, _ = d_model.train_on_batch(X_fake, y_fake)
            
            # 2. Train Generator
            noise = np.random.randn(BATCH_SIZE, LATENT_DIM)
            y_gan = np.ones((BATCH_SIZE, 1))
            g_loss = gan_model.train_on_batch(noise, y_gan)

    # Generate Synthetic Data
    print(f"   Generating {needed_count} images...")
    noise = np.random.randn(needed_count, LATENT_DIM)
    X_gen = g_model.predict(noise, verbose=0)
    
    # Rescale from [-1, 1] back to [0, 255]
    X_gen = (X_gen + 1) / 2.0 * 255
    
    # Save Images
    for i in range(needed_count):
        img_rgb = X_gen[i].astype(np.uint8)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        
        # Upscale to 128x128 to match your project standard
        img_final = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
        
        filename = f"gan_gen_{i}.png"
        cv2.imwrite(os.path.join(output_path, filename), img_final)

# ==============================================================================
# 3. MAIN EXECUTION
# ==============================================================================
def run_generator():
    print("🚀 STARTING GAN IMAGE GENERATOR")
    
    # 1. Analyze existing counts
    if not os.path.exists(DATA_DIR_ORIGINAL):
        print(f"❌ Error: Data directory not found at {DATA_DIR_ORIGINAL}")
        return

    class_counts = {}
    for cls in os.listdir(DATA_DIR_ORIGINAL):
        path = os.path.join(DATA_DIR_ORIGINAL, cls)
        if os.path.isdir(path):
            count = len([f for f in os.listdir(path) if f.lower().endswith(('.png','.jpg'))])
            class_counts[cls] = count
    
    if not class_counts:
        print("❌ No classes found!")
        return

    target_count = max(class_counts.values())
    print(f"📊 Max Class Count: {target_count}")
    print(f"📂 Output Folder: {DATA_DIR_BALANCED}")

    # 2. Prepare Balanced Directory (Clean Start)
    if os.path.exists(DATA_DIR_BALANCED):
        shutil.rmtree(DATA_DIR_BALANCED)
    os.makedirs(DATA_DIR_BALANCED)

    # 3. Process Each Class
    for cls, count in class_counts.items():
        src = os.path.join(DATA_DIR_ORIGINAL, cls)
        dst = os.path.join(DATA_DIR_BALANCED, cls)
        os.makedirs(dst, exist_ok=True)
        
        # A. Copy Real Images (Resize to 128x128 standard)
        print(f"\nProcessing {cls}...")
        for f in os.listdir(src):
            if f.lower().endswith(('.png','.jpg','.jpeg')):
                img = cv2.imread(os.path.join(src, f))
                if img is not None:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    cv2.imwrite(os.path.join(dst, f), img)
        
        # B. Train GAN & Generate if needed
        needed = target_count - count
        if needed > 0:
            train_and_generate(cls, src, dst, needed)
        else:
            print(f"   ✅ Class already balanced ({count} images)")

    print("\n" + "="*50)
    print("🎉 GENERATION COMPLETE!")
    print(f"Images are saved in: {DATA_DIR_BALANCED}")
    print("="*50)
    print("NEXT STEPS:")
    print("1. Run 'main.py' to generate the CSV from 'data_balanced'.")
    print("2. Rename that CSV manually as needed.")
    print("3. Run 'classifiers2.py'.")

if __name__ == "__main__":
    run_generator()