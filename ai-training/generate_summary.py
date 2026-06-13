import csv
import json
import os

def generate_summary():
    csv_file = os.path.join("stats", "experiment_history.csv")
    json_file = os.path.join("stats", "training_stats.json")
    
    total_episodes = 0
    best_score = 0
    highest_tile_ever = 0
    latest_epsilon = 1.0
    average_score_last_100 = 0.0
    
    min_timestamp = None
    max_timestamp = None
    
    if os.path.exists(csv_file):
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    ep = int(row['episode'])
                    score = float(row['best_score'])
                    tile = int(row['highest_tile'])
                    eps = float(row['epsilon'])
                    avg_s = float(row['avg_score'])
                    ts = int(row['timestamp'])
                    
                    if ep > total_episodes: total_episodes = ep
                    if score > best_score: best_score = score
                    if tile > highest_tile_ever: highest_tile_ever = tile
                    
                    latest_epsilon = eps
                    average_score_last_100 = avg_s
                    
                    if min_timestamp is None or ts < min_timestamp:
                        min_timestamp = ts
                    if max_timestamp is None or ts > max_timestamp:
                        max_timestamp = ts
                except (ValueError, KeyError):
                    pass

    total_training_time = 0
    if min_timestamp is not None and max_timestamp is not None:
        total_training_time = max_timestamp - min_timestamp

    # Read success percentages from training_stats.json as they are not tracked historically in CSV
    success_512 = 0.0
    success_1024 = 0.0
    success_2048 = 0.0
    
    if os.path.exists(json_file):
        with open(json_file, 'r') as f:
            try:
                data = json.load(f)
                success_512 = data.get("success512", 0.0)
                success_1024 = data.get("success1024", 0.0)
                success_2048 = data.get("success2048", 0.0)
            except Exception:
                pass

    summary = {
        "total_episodes": total_episodes,
        "average_score_last_100": average_score_last_100,
        "best_score": best_score,
        "highest_tile_ever": highest_tile_ever,
        "success_512_percent": success_512,
        "success_1024_percent": success_1024,
        "success_2048_percent": success_2048,
        "total_training_time": total_training_time,
        "latest_epsilon": latest_epsilon
    }
    
    out_file = "training_summary.json"
    with open(out_file, 'w') as f:
        json.dump(summary, f, indent=4)
        
    print("Training Summary Generated Successfully")

if __name__ == "__main__":
    generate_summary()
