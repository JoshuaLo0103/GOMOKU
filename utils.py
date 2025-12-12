import os
import zipfile
import glob
import numpy as np
from sklearn.model_selection import train_test_split
import config
from tqdm import tqdm
import random

# def setup_data():
#     """Unzips data if not already present."""
#     if not os.path.exists(config.DATA_DIR):
#         print(f"Extracting data from {config.ZIP_PATH}...")
#         if os.path.exists(config.ZIP_PATH):
#             with zipfile.ZipFile(config.ZIP_PATH, 'r') as zip_ref:
#                 zip_ref.extractall(config.DATA_DIR)
#             print(f"Success! Data extracted to {config.DATA_DIR}")
#         else:
#             print(f"Error: Could not find {config.ZIP_PATH}. Please check config.py.")
#     else:
#         print(f"Data directory '{config.DATA_DIR}' already exists.")

# Verifies that the data directory exists
def setup_data():
    if os.path.exists(config.DATA_DIR):
        print(f"Data directory found: '{config.DATA_DIR}'")
        
        # Check data dir empty
        if not os.listdir(config.DATA_DIR):
             print(f"WARNING: '{config.DATA_DIR}' exists but appears to be empty!")
    else:
        print(f"ERROR: Data directory '{config.DATA_DIR}' not found!")
        print(f"Please make sure you uploaded your unzipped folder and named it '{config.DATA_DIR}'.")

# Parses lines from a .psq file
def parse_psq_content(lines):
    moves = []
    for line in lines:
        line = line.strip()
        if not line: continue

        parts = line.split(',')
        if len(parts) >= 2:
            # Filter headers/footers
            if parts[0].strip().lstrip('-').isdigit() and parts[1].strip().lstrip('-').isdigit():
                try:
                    x = int(parts[0]) - 1 # Convert 1-based to 0-based
                    y = int(parts[1]) - 1
                    if 0 <= x < config.BOARD_SIZE and 0 <= y < config.BOARD_SIZE:
                        moves.append((x, y))
                except ValueError:
                    continue
    return moves

def load_and_process_data():
    setup_data()
    
    # Find all files recursively
    files = glob.glob(os.path.join(config.DATA_DIR, "**", "*.psq"), recursive=True)
    print(f"Found {len(files)} files.")

    if len(files) < 10:
        print("WARNING: Very few files found. Check your zip file content.")

    # Split train/val set
    train_files, val_files = train_test_split(files, test_size=0.2, random_state=42)

    def augment_board(board, move, board_size, p = 0.5):
        boards = []
        moves = []

        x, y = move

        b = board

        # 1. identity
        boards.append((b, "identity"))
        moves.append((x, y))

        # helper
        def rot90(b): return np.rot90(b, 1)
        def rot180(b): return np.rot90(b, 2)
        def rot270(b): return np.rot90(b, 3)
        def flip_h(b): return np.flipud(b)
        def flip_v(b): return np.fliplr(b)
        def flip_md(b): return np.transpose(b)                  # main diagonal
        def flip_ad(b): return np.rot90(np.transpose(b), 2)     # anti-diagonal

        transforms = [
            flip_h, flip_v
        ]

        for t in transforms:
            if random.random() < p:
                tb = t(b)

                # compute transformed move
                if t == rot90:
                    tx, ty = y, board_size-1-x
                elif t == rot180:
                    tx, ty = board_size-1-x, board_size-1-y
                elif t == rot270:
                    tx, ty = board_size-1-y, x
                elif t == flip_h:  # flip up-down
                    tx, ty = board_size-1-x, y
                elif t == flip_v:  # left-right
                    tx, ty = x, board_size-1-y
                elif t == flip_md:  # main diagonal
                    tx, ty = y, x
                elif t == flip_ad:  # anti diagonal
                    tx, ty = board_size-1-y, board_size-1-x

                boards.append((tb, t.__name__))
                moves.append((tx, ty))

        return boards, moves

    # Added 'desc_text' parameter for the progress bar label
    def process_file_list(file_list, desc_text):
        X_temp = []
        y_temp = []
        
        # Wrap the file_list with tqdm to show a progress bar
        for filepath in tqdm(file_list, desc=desc_text, unit="file"):
            with open(filepath, 'r', errors='replace') as f:
                moves = parse_psq_content(f.readlines())
            
            if not moves: continue

            board = np.zeros((config.BOARD_SIZE, config.BOARD_SIZE), dtype=np.float32)
            last_board = np.zeros_like(board)
            current_player = 1 
            
            for x, y in moves:
                canon = board * current_player
                aug_boards, aug_moves = augment_board(board * current_player, (x, y), config.BOARD_SIZE)
                for (aug_cur, transform_name), (tx, ty) in zip(aug_boards, aug_moves):
                    if transform_name == "identity":
                        aug_prev = last_board.copy()
                    elif transform_name == "flip_h":
                        aug_prev = np.flipud(last_board)
                    elif transform_name == "flip_v":
                        aug_prev = np.fliplr(last_board)                    
                    ab_cnn = np.stack([aug_cur, aug_prev], axis=0).astype(np.float32)
                    X_temp.append(ab_cnn)

                    move_index = tx * config.BOARD_SIZE + ty
                    y_temp.append(move_index)
                
                old_canon = canon.copy()
                board[x, y] = current_player
                last_board = old_canon
                current_player *= -1
        return np.array(X_temp, dtype = np.float32), np.array(y_temp, dtype = np.float32)

    X_train, y_train = process_file_list(train_files, desc_text="Processing Train")
    X_val, y_val = process_file_list(val_files, desc_text="Processing Val")
    
    return X_train, y_train, X_val, y_val