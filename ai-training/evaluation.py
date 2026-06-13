import numpy as np
from environment import Game2048Env
from agent import DQNAgent

def evaluate(agent, num_games=100):
    print(f"Starting evaluation over {num_games} games...")
    scores = []
    highest_tiles = []
    
    for i in range(num_games):
        env = Game2048Env()
        state = env.get_state()
        
        while not env.done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
                
            # select_actions expects batched inputs
            actions = agent.select_actions([state], [valid_actions], evaluate=True)
            action = actions[0]
            
            if action == -1:
                break
                
            state, reward, done, _ = env.step(action)
            
        scores.append(env.score)
        highest_tiles.append(np.max(env.board))
        
        if (i + 1) % 10 == 0:
            print(f"Evaluated {i + 1}/{num_games} games...")

    avg_score = np.mean(scores)
    best_score = np.max(scores)
    avg_highest_tile = np.mean(highest_tiles)
    highest_tile_ever = np.max(highest_tiles)
    
    success_2048 = sum(1 for t in highest_tiles if t >= 2048)
    success_1024 = sum(1 for t in highest_tiles if t >= 1024)
    
    print("\n" + "="*30)
    print("EVALUATION RESULTS")
    print("="*30)
    print(f"Average Score       : {avg_score:.1f}")
    print(f"Best Score          : {best_score}")
    print(f"Average Highest Tile: {avg_highest_tile:.1f}")
    print(f"Highest Tile Ever   : {highest_tile_ever}")
    print(f"2048 Success Rate   : {success_2048 / num_games * 100:.1f}%")
    print(f"1024 Success Rate   : {success_1024 / num_games * 100:.1f}%")
    print("="*30 + "\n")
    
    return {
        "avg_score": avg_score,
        "best_score": best_score,
        "avg_highest_tile": avg_highest_tile,
        "highest_tile_ever": highest_tile_ever,
        "success_2048_rate": success_2048 / num_games,
        "success_1024_rate": success_1024 / num_games
    }
