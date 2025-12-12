import torch
import numpy as np
import config
from model import GomokuResNet
from game import GomokuGame
from tqdm import tqdm

# Define output filename
OUTPUT_FILE = "resnet_vs_resnet_output.txt"

class SimAI:
    def __init__(self, model_class, model_path, name, num_channels):
        self.device = config.DEVICE
        self.name = name
        self.num_channels = num_channels
        # Initialize architecture
        self.model = model_class(num_channels).to(self.device)
        
        # Load weights
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
        except Exception as e:
            print(f"ERROR: Could not load {name} from {model_path}. Error: {e}")
            exit(1)
        
        self.last_board = None

    def get_move(self, board, ai_color):
        # 1. Canonical Form: Flip board so AI always sees itself as '1'

        if self.num_channels == 1:
            canon = board * ai_color
            inp = torch.tensor(canon, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
        else:
            canon = board * ai_color
            if self.last_board is None:
                self.last_board = np.zeros_like(canon)

            planes = np.stack([canon, self.last_board], axis=0)
            inp = torch.tensor(planes, dtype=torch.float32).unsqueeze(0).to(self.device)
   
        with torch.no_grad():
            logits = self.model(inp)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        # Mask illegal moves
        probs[board.flatten() != 0] = -1

        best = np.argmax(probs)

        return best // config.BOARD_SIZE, best % config.BOARD_SIZE
    
    def update_last_board(self, board, ai_color):
        self.last_board = board * ai_color

def play_one_game(player_black, player_white):
    """
    Returns:
         1 if Black wins
        -1 if White wins
         0 if Draw
    """
    game = GomokuGame()
    while not game.game_over:
        # Determine who is moving
        if game.current_player == 1:
            player = player_black
            color = 1
        else:
            player = player_white
            color = -1
            
        # Get move
        if np.sum(game.board == 0) == config.BOARD_SIZE**2:
            
            empty = np.argwhere(game.board == 0)
            r, c = empty[np.random.randint(len(empty))]
        else:
            r, c = player.get_move(game.board, color)
        
        # Make move (Warning: If AI is broken and picks occupied spot, this loops forever.
        # Ideally, SimAI logic prevents this via masking.)
        if not game.make_move(r, c):
            # Fallback for safety: pick first empty spot
            empty_spots = np.argwhere(game.board == 0)
            if len(empty_spots) > 0:
                r, c = empty_spots[0]
                game.make_move(r, c)
            else:
                return 0 # Draw
            
        player_black.update_last_board(game.board, +1)
        player_white.update_last_board(game.board, -1)

        # Check Win
        if game.check_win(game.current_player):
            return game.current_player # 1 or -1
            
        # Check Draw
        if game.is_full():
            return 0
            
        game.switch_turn()
    return 0

def run_matchup(p1, p1_color_name, p2, p2_color_name, num_games):
    """
    Runs a batch of games and returns stats.
    p1 is always BLACK (1), p2 is always WHITE (-1) in this function scope.
    """
    p1_wins = 0
    p2_wins = 0
    draws = 0
    
    desc = f"{p1.name} ({p1_color_name}) vs {p2.name} ({p2_color_name})"
    
    for _ in tqdm(range(num_games), desc=desc):
        result = play_one_game(player_black=p1, player_white=p2)
        
        if result == 1:
            p1_wins += 1
        elif result == -1:
            p2_wins += 1
        else:
            draws += 1
            
    return p1_wins, p2_wins, draws

def main():
    print(f"Loading Models on {config.DEVICE}...")
    
    # 1. Initialize Agents
    # Ensure config.LOGREG_PATH and config.MLP_PATH are set in config.py
    cnn_agent = SimAI(GomokuResNet, config.RESNET_PATH, "ResNet", 1)
    mlp_agent = SimAI(GomokuResNet, "gomoku_resnet_0.5_two.pth", "ResNet2", 2)

    with open(OUTPUT_FILE, "w") as f:
        f.write("=== GOMOKU AI BATTLE RESULTS ===\n")
        f.write(f"Board Size: {config.BOARD_SIZE}x{config.BOARD_SIZE}\n\n")

    print("\nStarting Simulation...")

    # --- ROUND 1: LogReg (Black) vs MLP (White) ---
    p1_wins, p2_wins, draws = run_matchup(cnn_agent, "Black", mlp_agent, "White", 100)
    
    r1_log = (f"ROUND 1: ResNet (Black) vs ResNet2 (White) | "
              f"ResNet Wins: {p1_wins} | ResNet2 Wins: {p2_wins} | Draws: {draws}")
    print(r1_log)
    
    with open(OUTPUT_FILE, "a") as f:
        f.write(r1_log + "\n")

    # --- ROUND 2: MLP (Black) vs LogReg (White) ---
    # Note: run_matchup always treats first arg as Black
    p1_wins_r2, p2_wins_r2, draws_r2 = run_matchup(mlp_agent, "Black", cnn_agent, "White", 100)
    
    r2_log = (f"ROUND 2: ResNet2 (Black) vs ResNet (White) | "
              f"ResNet2 Wins: {p1_wins_r2} | ResNet Wins: {p2_wins_r2} | Draws: {draws_r2}")
    print(r2_log)
    
    with open(OUTPUT_FILE, "a") as f:
        f.write(r2_log + "\n")
        
        
    # --- FINAL CALCULATIONS ---
    total_logreg_wins = p1_wins + p2_wins_r2
    total_mlp_wins = p2_wins + p1_wins_r2
    total_draws = draws + draws_r2
    total_games = 200
    
    summary = (
        f"\n=== FINAL SUMMARY (200 Games) ===\n"
        f"ResNet Total Wins: {total_logreg_wins} ({total_logreg_wins/total_games*100:.1f}%)\n"
        f"ResNet2 Total Wins:    {total_mlp_wins} ({total_mlp_wins/total_games*100:.1f}%)\n"
        f"Draws:             {total_draws}\n"
    )
    
    print(summary)
    with open(OUTPUT_FILE, "a") as f:
        f.write(summary)
        
    print(f"Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()