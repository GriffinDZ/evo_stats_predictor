# Pokémon Evolution Stat Change Predictor

This project uses a Convolutional Neural Network (CNN) to predict the change in Pokémon stats when they evolve, based solely on the visual differences between their sprites.

## Overview

When Pokémon evolve, their stats (HP, Attack, Defense, etc.) change. This project aims to predict these stat changes by analyzing the visual differences between the pre-evolution and post-evolution sprites.

## Data

The project uses two main data sources:
- `evolution_data.csv`: Contains information about Pokémon evolutions, including:
  - Pre-evolution and evolution names, IDs, and stats
  - Paths to sprite images
  - The changes in each stat (HP, Attack, Defense, Special Attack, Special Defense, Speed)
- `sprites/`: Directory containing PNG images of Pokémon sprites

## Model Architecture

The model uses a siamese-like CNN architecture:
1. Two identical CNN branches process the pre-evolution and evolution sprites
2. Features from both images are concatenated
3. Fully connected layers predict the changes in all six stats

## Usage

1. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Run the main script:
   ```
   python pokemon_evolution_cnn.py
   ```

3. The script will:
   - Load and preprocess the data
   - Build and train the CNN model
   - Evaluate the model on test data
   - Visualize predictions vs. actual stat changes

## Customization

You can modify the following parameters in the main function:
- Image size
- Number of epochs
- Batch size
- Model architecture

## Results

After training, the model will output:
- Mean Absolute Error for each stat prediction
- Visualizations comparing predicted vs. actual stat changes
- A saved model file (`pokemon_evolution_model.h5`)

## Future Improvements

Potential enhancements:
- Include type information as additional input
- Use transfer learning with pre-trained image models
- Experiment with different CNN architectures
- Add attention mechanisms to focus on relevant sprite features
