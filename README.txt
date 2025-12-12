AlpahGomoku (CS441 Fianl Project)

Project Structure:
  train.py: The main script to train the model. It handles data loading, training 
            loops, and saving the model weights.

  play.py: The interactive script to play a game against the trained AI.

  config.py: Central configuration for file paths, hyperparameters (Batch Size, 
            Learning Rate), and board settings.

  model.py: Defines the Neural Network architecture (Logistic Regression).

  utils.py: Handles parsing .psq files and unzipping data.

  game.py: Contains the game rules, win detection, and board printing logic.

Setup Instructions (Google Colab):
  1. Set up the Notebook Create a new Colab notebook
     Run this in the first cell:
      from google.colab import drive
      drive.mount('/content/drive')

      # CHANGE THIS PATH to match your actual Google Drive folder name
      %cd /content/drive/MyDrive/CS441/Final_Project

  2. Run the training in the next cell:
      !python train.py

  3. Run the Game:
      !python play.py

Then, you are good to play the game. You should choose to play black or white 
  (B/W) player. AI model will be another player.

