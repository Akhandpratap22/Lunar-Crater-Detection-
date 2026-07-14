import os
import tensorflow as tf

def load_image_and_mask(img_path, mask_path, img_size=(224, 224)):
    # Load Image
    img = tf.io.read_file(img_path)
    img = tf.image.decode_png(img, channels=1) # Assuming grayscale
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32) / 255.0

    # Load Mask
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, img_size)
    mask = tf.cast(mask, tf.float32) / 255.0
    # Binarize mask
    mask = tf.where(mask > 0.5, 1.0, 0.0)

    return img, mask

def augment_data(img, mask):
    # Random flip left-right
    if tf.random.uniform(()) > 0.5:
        img = tf.image.flip_left_right(img)
        mask = tf.image.flip_left_right(mask)
        
    # Random flip up-down
    if tf.random.uniform(()) > 0.5:
        img = tf.image.flip_up_down(img)
        mask = tf.image.flip_up_down(mask)
        
    # Random rotation
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    img = tf.image.rot90(img, k)
    mask = tf.image.rot90(mask, k)

    return img, mask

def get_dataset(image_dir, mask_dir, batch_size=16, img_size=(224, 224), augment=True):
    # Get all file paths
    image_paths = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.png') or f.endswith('.jpg')])
    mask_paths = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith('.png') or f.endswith('.jpg')])
    
    if len(image_paths) != len(mask_paths) or len(image_paths) == 0:
        raise ValueError(f"Found {len(image_paths)} images and {len(mask_paths)} masks. They must match and be > 0.")

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    
    # Map load function
    dataset = dataset.map(lambda x, y: load_image_and_mask(x, y, img_size), num_parallel_calls=tf.data.AUTOTUNE)
    
    # Augmentation (only for training)
    if augment:
        dataset = dataset.map(augment_data, num_parallel_calls=tf.data.AUTOTUNE)

    # Batching and prefetching
    dataset = dataset.shuffle(buffer_size=100)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset
