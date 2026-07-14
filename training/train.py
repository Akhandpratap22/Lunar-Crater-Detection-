import os
import argparse
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from dataset import get_dataset
from model_architecture import build_unet
import numpy as np

def generate_mock_data(data_dir, num_samples=10):
    """Generates dummy images and masks for dry-run testing."""
    import cv2
    img_dir = os.path.join(data_dir, 'images')
    mask_dir = os.path.join(data_dir, 'masks')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    
    for i in range(num_samples):
        # Create blank dark image
        img = np.ones((224, 224), dtype=np.uint8) * 50
        mask = np.zeros((224, 224), dtype=np.uint8)
        
        # Add random circle
        x, y = np.random.randint(50, 150, size=2)
        r = np.random.randint(10, 30)
        cv2.circle(img, (x, y), r, 200, -1)
        cv2.circle(mask, (x, y), r, 255, -1)
        
        cv2.imwrite(os.path.join(img_dir, f'img_{i}.png'), img)
        cv2.imwrite(os.path.join(mask_dir, f'img_{i}.png'), mask)
    print(f"Generated {num_samples} mock images in {data_dir}")

def main():
    parser = argparse.ArgumentParser(description="Train Lunar Crater U-Net")
    parser.add_argument('--data_dir', type=str, default='data', help="Path to data directory (must contain 'images' and 'masks' subfolders)")
    parser.add_argument('--epochs', type=int, default=20, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=8, help="Batch size")
    parser.add_argument('--mock', action='store_true', help="Generate mock data for a dry run")
    args = parser.parse_args()

    if args.mock:
        generate_mock_data(args.data_dir, 20)

    image_dir = os.path.join(args.data_dir, 'images')
    mask_dir = os.path.join(args.data_dir, 'masks')

    if not os.path.exists(image_dir) or not os.path.exists(mask_dir):
        print(f"Error: Could not find {image_dir} or {mask_dir}.")
        print("Please ensure your dataset is structured correctly, or run with --mock flag.")
        return

    # Create dataset pipeline
    print("Initializing Data Pipeline...")
    train_dataset = get_dataset(image_dir, mask_dir, batch_size=args.batch_size, augment=True)
    # Ideally, you'd split validation data, but we use training set for validation here just to ensure it runs
    val_dataset = get_dataset(image_dir, mask_dir, batch_size=args.batch_size, augment=False)

    # Build Model
    print("Building U-Net Architecture...")
    model = build_unet()
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # Callbacks
    # Ensure the target directory for backend weights exists
    output_model_path = os.path.join('..', 'backend', 'app', 'ml', 'weights', 'crater_unet.h5')
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    
    checkpoint = ModelCheckpoint(filepath=output_model_path, 
                                 monitor='val_loss', 
                                 save_best_only=True, 
                                 verbose=1)
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)

    # Train
    print("Starting Training...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=args.epochs,
        callbacks=[checkpoint, early_stop, reduce_lr]
    )
    print(f"Training Complete. Best model saved to: {output_model_path}")

if __name__ == '__main__':
    main()
