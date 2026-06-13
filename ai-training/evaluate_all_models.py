import os
import glob
import re
import json
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch

from agent import DQNAgent
from environment import Game2048Env
from config import Config

def extract_episode(filename):
    basename = os.path.basename(filename)
    if "best_model" in basename:
        return 999999
    match = re.search(r'checkpoint_ep_(\d+)', basename)
    if match:
        return int(match.group(1))
    return -1

def evaluate_model(model_filename, num_games=100):
    agent = DQNAgent()
    try:
        agent.load_checkpoint(model_filename)
    except Exception as e:
        print(f"Failed to load {model_filename}: {e}")
        return None
        
    episodes_done = getattr(agent, 'episodes_done', 0)
    epsilon_saved = getattr(agent, 'epsilon', 0.0)
    
    agent.epsilon = 0.0 # Force greedy
    
    scores = []
    moves_list = []
    max_tiles = []
    
    tile_counts = {2:0, 4:0, 8:0, 16:0, 32:0, 64:0, 128:0, 256:0, 512:0, 1024:0, 2048:0, 4096:0}
    score_bins = {
        "score_under_1000": 0,
        "score_1000_2000": 0,
        "score_2000_5000": 0,
        "score_5000_10000": 0,
        "score_above_10000": 0
    }
    
    envs = [Game2048Env() for _ in range(Config.NUM_PARALLEL_ENVS)]
    envs_moves = [0 for _ in range(Config.NUM_PARALLEL_ENVS)]
    states = [env.get_state() for env in envs]
    games_completed = 0
    
    while games_completed < num_games:
        valid_actions_batch = [env.get_valid_actions() for env in envs]
        actions = agent.select_actions(states, valid_actions_batch, evaluate=True)
        
        for i in range(Config.NUM_PARALLEL_ENVS):
            if games_completed >= num_games:
                break
                
            done = False
            if actions[i] == -1:
                done = True
            else:
                next_state, reward, is_done, info = envs[i].step(actions[i])
                if info.get("moved", True):
                    envs_moves[i] += 1
                states[i] = next_state
                done = is_done
                
            if done:
                scores.append(envs[i].score)
                moves_list.append(envs_moves[i])
                max_tile = int(np.max(envs[i].board))
                max_tiles.append(max_tile)
                
                # Update tile counts
                if max_tile in tile_counts:
                    tile_counts[max_tile] += 1
                elif max_tile > 4096:
                    tile_counts[4096] += 1
                else:
                    for t in [4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2]:
                        if max_tile >= t:
                            tile_counts[t] += 1
                            break
                            
                s = envs[i].score
                if s < 1000: score_bins["score_under_1000"] += 1
                elif s < 2000: score_bins["score_1000_2000"] += 1
                elif s < 5000: score_bins["score_2000_5000"] += 1
                elif s < 10000: score_bins["score_5000_10000"] += 1
                else: score_bins["score_above_10000"] += 1
                
                games_completed += 1
                envs[i] = Game2048Env()
                envs_moves[i] = 0
                states[i] = envs[i].get_state()

    def get_sr(t):
        return sum(1 for m in max_tiles if m >= t) / num_games * 100.0

    stats = {
        "episodes_done": episodes_done,
        "epsilon_saved": epsilon_saved,
        
        "avg_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "min_score": float(np.min(scores)),
        "max_score": float(np.max(scores)),
        "std_score": float(np.std(scores)),
        
        "avg_moves": float(np.mean(moves_list)),
        "avg_max_tile": float(np.mean(max_tiles)),
        
        "highest_tile_ever": int(np.max(max_tiles)),
        "best_score_ever": float(np.max(scores)),
        
        "success_128_percent": get_sr(128),
        "success_256_percent": get_sr(256),
        "success_512_percent": get_sr(512),
        "success_1024_percent": get_sr(1024),
        "success_2048_percent": get_sr(2048),
        "success_4096_percent": get_sr(4096),
        
        "tile_distribution": {str(k): v for k, v in tile_counts.items()},
        "tile_percentages": {str(k): (v / num_games * 100.0) for k, v in tile_counts.items()},
        "score_distribution": score_bins
    }
    
    return stats

def main():
    saved_models_dir = Config.SAVE_DIR
    stats_dir = Config.STATS_DIR
    plots_dir = os.path.join(stats_dir, "plots")
    
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    checkpoints = [
    os.path.join(saved_models_dir, "checkpoint_ep_1000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_5000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_10000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_15000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_20000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_25000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_30000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_35000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_40000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_45000.pth"),
    os.path.join(saved_models_dir, "checkpoint_ep_50000.pth"),
    os.path.join(saved_models_dir, "best_model.pth")
]
    
    if not checkpoints:
        print("No models found!")
        return
        
    report = {}
    csv_rows = []
    
    for ckpt in checkpoints:
        basename = os.path.basename(ckpt)
        model_name = basename.replace('.pth', '')
        print(f"Evaluating {model_name}...")
        
        ep_val = extract_episode(ckpt)
        stats = evaluate_model(basename, num_games=100)
        if not stats:
            continue
            
        stats['episode_checkpoint'] = ep_val if ep_val != 999999 else "best_model"
        
        report[model_name] = stats
        
        row = {
            "model_name": model_name,
            "episode_checkpoint": stats["episode_checkpoint"],
            "episodes_done": stats["episodes_done"],
            "epsilon_saved": stats["epsilon_saved"],
            "avg_score": stats["avg_score"],
            "median_score": stats["median_score"],
            "min_score": stats["min_score"],
            "max_score": stats["max_score"],
            "std_score": stats["std_score"],
            "avg_moves": stats["avg_moves"],
            "avg_max_tile": stats["avg_max_tile"],
            "highest_tile_ever": stats["highest_tile_ever"],
            "best_score_ever": stats["best_score_ever"],
            "success_128_percent": stats["success_128_percent"],
            "success_256_percent": stats["success_256_percent"],
            "success_512_percent": stats["success_512_percent"],
            "success_1024_percent": stats["success_1024_percent"],
            "success_2048_percent": stats["success_2048_percent"],
            "success_4096_percent": stats["success_4096_percent"],
        }
        
        for k, v in stats["score_distribution"].items():
            row[k] = v
            
        for k, v in stats["tile_distribution"].items():
            row[f"count_{k}"] = v
        for k, v in stats["tile_percentages"].items():
            row[f"percent_{k}"] = v
            
        csv_rows.append(row)

    if csv_rows:
        with open(os.path.join(stats_dir, "model_comparison.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
            
    with open(os.path.join(stats_dir, "model_report.json"), "w") as f:
        json.dump(report, f)
        
    with open(os.path.join(stats_dir, "model_report_pretty.json"), "w") as f:
        json.dump(report, f, indent=4)
        
    episodes = []
    avg_scores = []
    highest_tiles = []
    epsilons = []
    s512 = []
    s1024 = []
    s2048 = []
    
    for r in csv_rows:
        if r["episode_checkpoint"] == "best_model":
            continue
        ep = r["episode_checkpoint"]
        episodes.append(ep)
        avg_scores.append(r["avg_score"])
        highest_tiles.append(r["highest_tile_ever"])
        epsilons.append(r["epsilon_saved"])
        s512.append(r["success_512_percent"])
        s1024.append(r["success_1024_percent"])
        s2048.append(r["success_2048_percent"])
        
    if episodes:
        plt.figure()
        plt.plot(episodes, avg_scores, marker='o')
        plt.title('Average Score vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('Average Score')
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "avg_score_vs_episode.png"))
        plt.close()
        
        plt.figure()
        plt.plot(episodes, highest_tiles, marker='o', color='purple')
        plt.title('Highest Tile vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('Highest Tile')
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "highest_tile_vs_episode.png"))
        plt.close()
        
        plt.figure()
        plt.plot(episodes, epsilons, marker='o', color='red')
        plt.title('Epsilon vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('Epsilon')
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "epsilon_vs_episode.png"))
        plt.close()
        
        plt.figure()
        plt.plot(episodes, s512, marker='o', color='green')
        plt.title('Success 512% vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('Success 512 (%)')
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "success_512_vs_episode.png"))
        plt.close()
        
        plt.figure()
        plt.plot(episodes, s1024, marker='o', color='teal')
        plt.title('Success 1024% vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('Success 1024 (%)')
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "success_1024_vs_episode.png"))
        plt.close()
        
        plt.figure()
        plt.plot(episodes, s2048, marker='o', color='gold')
        plt.title('Success 2048% vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('Success 2048 (%)')
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "success_2048_vs_episode.png"))
        plt.close()

    print("Model evaluation completed successfully.")

if __name__ == "__main__":
    main()
