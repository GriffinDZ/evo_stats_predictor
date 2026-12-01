import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class PokemonEvolutionPredictor:
    def __init__(self, data_path, sprites_dir):
        """Initialize the predictor with data and sprite paths"""
        self.data_path = data_path
        self.sprites_dir = sprites_dir
        self.df = None
        self.target_columns = None
        self.img_size = (64, 64)  # Reduced size for faster processing
        self.model = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load and preprocess the evolution data"""
        print("Loading evolution data...")
        self.df = pd.read_csv(self.data_path)
        
        # Check for missing values in sprite paths
        missing_sprites = self.df[(self.df['pre_evolution_sprite'].isna()) | 
                                 (self.df['evolution_sprite'].isna())]
        
        if not missing_sprites.empty:
            print(f"Warning: {len(missing_sprites)} evolution pairs have missing sprite paths")
            self.df = self.df.dropna(subset=['pre_evolution_sprite', 'evolution_sprite'])
        
        # Verify sprite files exist
        base_dir = os.path.dirname(self.data_path)
        self.df['pre_sprite_exists'] = self.df['pre_evolution_sprite'].apply(
            lambda x: os.path.exists(os.path.join(base_dir, x))
        )
        self.df['evo_sprite_exists'] = self.df['evolution_sprite'].apply(
            lambda x: os.path.exists(os.path.join(base_dir, x))
        )
        
        # Filter to only include rows where both sprites exist
        valid_data = self.df[self.df['pre_sprite_exists'] & self.df['evo_sprite_exists']]
        invalid_count = len(self.df) - len(valid_data)
        
        if invalid_count > 0:
            print(f"Warning: {invalid_count} evolution pairs have missing sprite files")
            self.df = valid_data
        
        print(f"Successfully loaded {len(self.df)} valid evolution pairs")
        
        # Extract target variables (stat changes)
        self.target_columns = ['hp_change', 'attack_change', 'defense_change', 
                              'special-attack_change', 'special-defense_change', 'speed_change']
        
        return self.df
    
    def load_and_preprocess_image(self, img_path, base_dir):
        """Load and preprocess a single image"""
        full_path = os.path.join(base_dir, img_path)
        img = Image.open(full_path).convert('RGB')
        img = img.resize(self.img_size)
        img_array = np.array(img) / 255.0  # Normalize to [0,1]
        return img_array
    
    def prepare_image_pairs(self):
        """Prepare image pairs for the model"""
        print("Preparing image pairs...")
        base_dir = os.path.dirname(self.data_path)
        
        # Pre-allocate arrays for better performance
        n_samples = len(self.df)
        pre_images = np.zeros((n_samples, self.img_size[0], self.img_size[1], 3))
        evo_images = np.zeros((n_samples, self.img_size[0], self.img_size[1], 3))
        
        for i, (_, row) in enumerate(self.df.iterrows()):
            pre_images[i] = self.load_and_preprocess_image(row['pre_evolution_sprite'], base_dir)
            evo_images[i] = self.load_and_preprocess_image(row['evolution_sprite'], base_dir)
            
            # Print progress every 50 images
            if (i + 1) % 50 == 0 or i == n_samples - 1:
                print(f"Processed {i+1}/{n_samples} image pairs")
        
        # Prepare target variables
        targets = self.df[self.target_columns].values
        
        # Scale the targets for better training
        targets_scaled = self.scaler.fit_transform(targets)
        
        # Split the data
        indices = np.arange(n_samples)
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
        
        self.train_pre_images = pre_images[train_idx]
        self.train_evo_images = evo_images[train_idx]
        self.train_targets = targets_scaled[train_idx]
        
        self.test_pre_images = pre_images[test_idx]
        self.test_evo_images = evo_images[test_idx]
        self.test_targets = targets_scaled[test_idx]
        
        print(f"Prepared {len(train_idx)} training samples and {len(test_idx)} test samples")
        
        return (self.train_pre_images, self.train_evo_images, self.train_targets,
                self.test_pre_images, self.test_evo_images, self.test_targets)
    
    def build_model(self):
        """Build the custom CNN model architecture with improved design"""
        print("Building custom CNN model...")
        
        # Input layers for pre-evolution and evolution images
        pre_input = layers.Input(shape=(self.img_size[0], self.img_size[1], 3), name='pre_evolution_input')
        evo_input = layers.Input(shape=(self.img_size[0], self.img_size[1], 3), name='evolution_input')
        
        # Simplified CNN architecture for faster training
        def create_cnn_branch():
            model = tf.keras.Sequential([
                # First block - 32 filters
                layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
                layers.MaxPooling2D((2, 2)),
                
                # Second block - 64 filters
                layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
                layers.MaxPooling2D((2, 2)),
                
                # Third block - 128 filters
                layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
                layers.MaxPooling2D((2, 2)),
                
                # Global pooling instead of flatten to reduce parameters
                layers.GlobalAveragePooling2D()
            ])
            return model
        
        # Create shared CNN and apply to both inputs
        shared_cnn = create_cnn_branch()
        pre_features = shared_cnn(pre_input)
        evo_features = shared_cnn(evo_input)
        
        # Concatenate features from both images
        concat_features = layers.concatenate([pre_features, evo_features])
        
        # Simplified fully connected layers for prediction
        x = layers.Dense(128, activation='relu')(concat_features)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        
        # Output layer for the 6 stat changes
        outputs = layers.Dense(6, activation='linear')(x)
        
        # Create the model
        self.model = models.Model(inputs=[pre_input, evo_input], outputs=outputs)
        
        # Compile the model with a moderate learning rate
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=0.0003),
            loss='mse',
            metrics=['mae']
        )
        
        print("Model built successfully")
        print(self.model.summary())
        
        return self.model
    
    def create_augmented_batch(self, pre_images, evo_images, targets, batch_size):
        """Create a batch of augmented image pairs and targets with simplified augmentation"""
        # Get random indices for the batch
        indices = np.random.randint(0, len(pre_images), batch_size)
        
        # Create empty arrays for the batch
        batch_pre = np.zeros((batch_size, self.img_size[0], self.img_size[1], 3))
        batch_evo = np.zeros((batch_size, self.img_size[0], self.img_size[1], 3))
        batch_targets = np.zeros((batch_size, targets.shape[1]))
        
        # Fill the batch with augmented images
        for i, idx in enumerate(indices):
            pre_img = pre_images[idx].copy()
            evo_img = evo_images[idx].copy()
            target = targets[idx].copy()
            
            # Simple augmentations that are faster to compute
            # Random horizontal flip
            if np.random.random() > 0.5:
                pre_img = pre_img[:, ::-1, :]
                evo_img = evo_img[:, ::-1, :]
            
            # Random brightness adjustment (±10%)
            if np.random.random() > 0.5:
                brightness = np.random.uniform(0.9, 1.1)
                pre_img = pre_img * brightness
                evo_img = evo_img * brightness
                # Clip values to [0, 1]
                pre_img = np.clip(pre_img, 0, 1)
                evo_img = np.clip(evo_img, 0, 1)
            
            # Add to batch
            batch_pre[i] = pre_img
            batch_evo[i] = evo_img
            batch_targets[i] = target
        
        return [batch_pre, batch_evo], batch_targets
    
    def train_model(self, epochs=50, batch_size=32):
        """Train the CNN model with data augmentation"""
        print(f"Training model for {epochs} epochs with batch size {batch_size}...")
        
        # Callbacks for training
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ModelCheckpoint('pokemon_evolution_model.h5', save_best_only=True)
        ]
        
        # Split training data into training and validation sets
        val_split = 0.2
        val_size = int(len(self.train_pre_images) * val_split)
        train_size = len(self.train_pre_images) - val_size
        
        # Create validation set (no augmentation for validation)
        val_indices = np.random.choice(len(self.train_pre_images), val_size, replace=False)
        train_indices = np.array([i for i in range(len(self.train_pre_images)) if i not in val_indices])
        
        val_pre_images = self.train_pre_images[val_indices]
        val_evo_images = self.train_evo_images[val_indices]
        val_targets = self.train_targets[val_indices]
        
        train_pre_images = self.train_pre_images[train_indices]
        train_evo_images = self.train_evo_images[train_indices]
        train_targets = self.train_targets[train_indices]
        
        # Calculate steps per epoch
        steps_per_epoch = train_size // batch_size
        
        # Training history
        history = {'loss': [], 'val_loss': [], 'mae': [], 'val_mae': []}
        
        # Manual training loop with data augmentation
        for epoch in range(epochs):
            # Training
            epoch_loss = 0
            epoch_mae = 0
            
            for step in range(steps_per_epoch):
                # Get augmented batch
                batch_x, batch_y = self.create_augmented_batch(
                    train_pre_images, train_evo_images, train_targets, batch_size)
                
                # Train on batch
                metrics = self.model.train_on_batch(batch_x, batch_y)
                epoch_loss += metrics[0]
                epoch_mae += metrics[1]
            
            # Average metrics for the epoch
            epoch_loss /= steps_per_epoch
            epoch_mae /= steps_per_epoch
            
            # Validation (no augmentation)
            val_metrics = self.model.evaluate(
                [val_pre_images, val_evo_images], val_targets, 
                verbose=0)
            val_loss = val_metrics[0]
            val_mae = val_metrics[1]
            
            # Update history
            history['loss'].append(epoch_loss)
            history['val_loss'].append(val_loss)
            history['mae'].append(epoch_mae)
            history['val_mae'].append(val_mae)
            
            # Print progress
            print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f} - mae: {epoch_mae:.4f} - val_loss: {val_loss:.4f} - val_mae: {val_mae:.4f}")
            
            # Check for early stopping
            if len(history['val_loss']) > 10:
                if all(history['val_loss'][-10] < history['val_loss'][-i] for i in range(1, 10)):
                    print("Early stopping: validation loss hasn't improved for 10 epochs")
                    break
            
            # Save best model
            if epoch == 0 or val_loss < min(history['val_loss'][:-1]):
                print(f"Saving model with val_loss: {val_loss:.4f}")
                self.model.save('pokemon_evolution_model.h5')
        
        # Load the best model
        self.model = models.load_model('pokemon_evolution_model.h5')
        
        print("Model training complete")
        return history
    
    def evaluate_model(self):
        """Evaluate the model on test data"""
        print("Evaluating model on test data...")
        
        # Evaluate the model
        test_loss, test_mae = self.model.evaluate(
            [self.test_pre_images, self.test_evo_images], 
            self.test_targets,
            verbose=1
        )
        
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test MAE: {test_mae:.4f}")
        
        # Make predictions
        predictions_scaled = self.model.predict([self.test_pre_images, self.test_evo_images])
        
        # Inverse transform to get original scale
        predictions = self.scaler.inverse_transform(predictions_scaled)
        actual = self.scaler.inverse_transform(self.test_targets)
        
        # Calculate errors
        errors = np.abs(predictions - actual)
        mean_errors = np.mean(errors, axis=0)
        
        # Calculate R² for each stat
        from sklearn.metrics import r2_score
        r2_scores = []
        
        print("\nPerformance Metrics by Stat:")
        print("-" * 40)
        print(f"{'Stat':<20} {'MAE':<10} {'R²':<10}")
        print("-" * 40)
        
        for i, col in enumerate(self.target_columns):
            # Calculate R² for this stat
            r2 = r2_score(actual[:, i], predictions[:, i])
            r2_scores.append(r2)
            
            # Print both metrics
            stat_name = col.replace('_change', '')
            print(f"{stat_name:<20} {mean_errors[i]:<10.2f} {r2:<10.4f}")
        
        # Calculate overall R²
        overall_r2 = r2_score(actual.flatten(), predictions.flatten())
        print("-" * 40)
        print(f"{'Overall':<20} {np.mean(mean_errors):<10.2f} {overall_r2:<10.4f}")
        
        return predictions, actual, r2_scores
    
    def predict_evolution_stats(self, pre_evolution_img_path, evolution_img_path):
        """Make a prediction for a new pair of Pokémon images"""
        # Load and preprocess the images
        base_dir = os.path.dirname(self.data_path)
        pre_img = self.load_and_preprocess_image(pre_evolution_img_path, base_dir)
        evo_img = self.load_and_preprocess_image(evolution_img_path, base_dir)
        
        # Reshape for prediction
        pre_img = np.expand_dims(pre_img, axis=0)
        evo_img = np.expand_dims(evo_img, axis=0)
        
        # Make prediction
        prediction_scaled = self.model.predict([pre_img, evo_img])
        
        # Inverse transform to get original scale
        prediction = self.scaler.inverse_transform(prediction_scaled)
        
        # Return the predicted stat changes
        result = {}
        for i, col in enumerate(self.target_columns):
            result[col] = prediction[0][i]
        
        return result


def main():
    # Initialize the predictor with both data path and sprites directory
    predictor = PokemonEvolutionPredictor('evolution_data.csv', 'sprites')
    
    # Load and prepare data
    predictor.load_data()
    predictor.prepare_image_pairs()
    
    # Build and train the model
    predictor.build_model()
    # Use smaller batch size for faster iterations
    predictor.train_model(epochs=100, batch_size=32)
    
    predictor.evaluate_model()
    
    # Example prediction
    # You can uncomment this to test on specific Pokémon
    result = predictor.predict_evolution_stats('sprites/bulbasaur.png', 'sprites/ivysaur.png')
    print("Predicted stat changes for Bulbasaur → Ivysaur:")
    for stat, change in result.items():
        print(f"{stat}: {change:.2f}")


if __name__ == "__main__":
    main()
