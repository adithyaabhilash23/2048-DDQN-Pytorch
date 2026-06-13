import time
import numpy as np
import json
import os
import torch
from torch.utils.tensorboard import SummaryWriter
from config import Config
from environment import Game2048Env
from agent import DQNAgent

class Trainer:
    def __init__(self):
        self.agent = DQNAgent()
        self.envs = [Game2048Env() for _ in range(Config.NUM_PARALLEL_ENVS)]
        self.states = [env.get_state() for env in self.envs]
        
        self.writer = SummaryWriter(log_dir=os.path.join(Config.BASE_DIR, "runs", "2048_ddqn"))
        self.stats_file = os.path.join(Config.STATS_DIR, "training_stats.json")
        self.csv_file = os.path.join(Config.STATS_DIR, "experiment_history.csv")
        
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, 'w') as f:
                f.write("episode,avg_score,best_score,highest_tile,epsilon,loss,steps_per_second,games_per_second,timestamp\n")
        
        self.tile_distribution = {16: 0, 32: 0, 64: 0, 128: 0, 256: 0, 512: 0, 1024: 0, 2048: 0}
        self.success_512_count = 0
        self.success_1024_count = 0
        self.success_2048_count = 0
        
    def train(self, total_episodes):
        start_time = time.time()
        
        # Stats tracking
        episode_rewards = []
        episode_scores = []
        episode_max_tiles = []
        
        completed_episodes = self.agent.episodes_done
        last_log_time = time.time()
        
        print(f"Starting training for {total_episodes} episodes...")
        
        while completed_episodes < total_episodes:
            valid_actions_batch = [env.get_valid_actions() for env in self.envs]
            actions = self.agent.select_actions(self.states, valid_actions_batch, evaluate=False)
            
            for i in range(Config.NUM_PARALLEL_ENVS):
                if actions[i] == -1:
                    # Game over (no valid actions)
                    completed_episodes += 1
                    self.agent.episodes_done += 1
                    
                    episode_scores.append(self.envs[i].score)
                    max_tile = np.max(self.envs[i].board)
                    episode_max_tiles.append(max_tile)
                    if max_tile in self.tile_distribution:
                        self.tile_distribution[max_tile] += 1
                    if max_tile >= 512: self.success_512_count += 1
                    if max_tile >= 1024: self.success_1024_count += 1
                    if max_tile >= 2048: self.success_2048_count += 1
                    
                    self.envs[i] = Game2048Env()
                    self.states[i] = self.envs[i].get_state()
                    continue
                    
                next_state, reward, done, info = self.envs[i].step(actions[i])
                
                # Push to memory
                self.agent.memory.push(self.states[i], actions[i], reward, next_state, done)
                self.states[i] = next_state
                
                # If game ended right after the move
                if done:
                    completed_episodes += 1
                    self.agent.episodes_done += 1
                    
                    episode_scores.append(self.envs[i].score)
                    max_tile = np.max(self.envs[i].board)
                    episode_max_tiles.append(max_tile)
                    if max_tile in self.tile_distribution:
                        self.tile_distribution[max_tile] += 1
                    if max_tile >= 512: self.success_512_count += 1
                    if max_tile >= 1024: self.success_1024_count += 1
                    if max_tile >= 2048: self.success_2048_count += 1
                    
                    self.envs[i] = Game2048Env()
                    self.states[i] = self.envs[i].get_state()
            
            # Optimize step
            loss = self.agent.optimize_model()
            
            # Logging
            current_time = time.time()
            if current_time - last_log_time > 1.0 and len(episode_scores) > 0:
                avg_score = np.mean(episode_scores[-100:])
                avg_max_tile = np.mean(episode_max_tiles[-100:])
                max_tile_ever = np.max(episode_max_tiles) if episode_max_tiles else 0
                current_score = episode_scores[-1]
                current_max_tile = episode_max_tiles[-1]
                
                sps = (self.agent.steps_done - getattr(self, 'last_steps_done', 0)) / (current_time - last_log_time)
                self.last_steps_done = self.agent.steps_done
                gps = (completed_episodes - getattr(self, 'last_episodes_done', 0)) / (current_time - last_log_time)
                self.last_episodes_done = completed_episodes
                
                # TensorBoard Logging - Training
                self.writer.add_scalar('Training/Loss', loss, completed_episodes)
                self.writer.add_scalar('Training/Epsilon', self.agent.epsilon, completed_episodes)
                self.writer.add_scalar('Training/LearningRate', Config.LR, completed_episodes)
                self.writer.add_scalar('Training/TargetNetworkUpdates', self.agent.steps_done // Config.TARGET_UPDATE_FREQ, completed_episodes)

                # TensorBoard Logging - Performance
                self.writer.add_scalar('Metrics/AverageScore', avg_score, completed_episodes)
                self.writer.add_scalar('Metrics/CurrentScore', current_score, completed_episodes)
                self.writer.add_scalar('Metrics/BestScore', np.max(episode_scores), completed_episodes)
                self.writer.add_scalar('Metrics/CurrentMaxTile', current_max_tile, completed_episodes)
                self.writer.add_scalar('Metrics/HighestTileEver', max_tile_ever, completed_episodes)
                self.writer.add_scalar('Metrics/AvgMaxTile', avg_max_tile, completed_episodes)
                self.writer.add_scalar('Metrics/ElapsedTime', current_time - start_time, completed_episodes)

                # TensorBoard Logging - Throughput
                self.writer.add_scalar('Performance/GamesPerSecond', gps, completed_episodes)
                self.writer.add_scalar('Performance/StepsPerSecond', sps, completed_episodes)
                self.writer.add_scalar('Performance/MemorySize', len(self.agent.memory), completed_episodes)
                self.writer.add_scalar('Performance/ReplayCapacity', Config.MEMORY_CAPACITY, completed_episodes)

                # TensorBoard Logging - Hardware
                self.writer.add_scalar('Hardware/CUDA', 1 if torch.cuda.is_available() else 0, completed_episodes)
                self.writer.add_scalar('Hardware/BatchSize', Config.BATCH_SIZE, completed_episodes)
                self.writer.add_scalar('Hardware/TrainFrequency', 1, completed_episodes)
                self.writer.add_scalar('Hardware/TargetUpdateFrequency', Config.TARGET_UPDATE_FREQ, completed_episodes)

                # TensorBoard Logging - Tiles
                for tile, count in self.tile_distribution.items():
                    self.writer.add_scalar(f'Tiles/{tile}', count, completed_episodes)

                # TensorBoard Logging - Success Rates
                total_games_so_far = max(1, completed_episodes)
                success512 = (self.success_512_count / total_games_so_far) * 100
                success1024 = (self.success_1024_count / total_games_so_far) * 100
                success2048 = (self.success_2048_count / total_games_so_far) * 100
                
                self.writer.add_scalar('SuccessRate/512', success512, completed_episodes)
                self.writer.add_scalar('SuccessRate/1024', success1024, completed_episodes)
                self.writer.add_scalar('SuccessRate/2048', success2048, completed_episodes)
                
                # JSON for Dashboard API
                stats_data = {
                    "episode": completed_episodes,
                    "loss": float(loss),
                    "epsilon": float(self.agent.epsilon),
                    
                    "avgScore": float(avg_score),
                    "bestScore": int(np.max(episode_scores)),
                    "currentScore": int(current_score),
                    
                    "currentMaxTile": int(current_max_tile),
                    "highestTileEver": int(max_tile_ever),
                    "avgMaxTile": float(avg_max_tile),
                    
                    "memorySize": len(self.agent.memory),
                    "replayCapacity": Config.MEMORY_CAPACITY,
                    
                    "stepsPerSecond": float(sps),
                    "gamesPerSecond": float(gps),
                    
                    "learningRate": Config.LR,
                    "batchSize": Config.BATCH_SIZE,
                    "trainFrequency": 1,
                    
                    "targetUpdateFrequency": Config.TARGET_UPDATE_FREQ,
                    "targetUpdateCounter": self.agent.steps_done // Config.TARGET_UPDATE_FREQ,
                    
                    "gpuName": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                    "cuda": torch.cuda.is_available(),
                    
                    "success512": float(success512),
                    "success1024": float(success1024),
                    "success2048": float(success2048),
                    
                    "elapsedTime": int(current_time - start_time),
                    "episodesRemaining": total_episodes - completed_episodes
                }
                
                try:
                    with open(self.stats_file, 'w') as f:
                        json.dump(stats_data, f)
                    
                    with open(self.csv_file, 'a') as f:
                        f.write(f"{completed_episodes},{avg_score:.2f},{np.max(episode_scores)},{max_tile_ever},{self.agent.epsilon:.4f},{loss:.4f},{sps:.2f},{gps:.2f},{int(current_time)}\n")
                except Exception:
                    pass

                if current_time - getattr(self, 'last_print_time', 0) > 5.0:
                    print(f"Ep: {completed_episodes} | "
                          f"Epsilon: {self.agent.epsilon:.3f} | "
                          f"Loss: {loss:.4f} | "
                          f"Avg Score: {avg_score:.1f} | "
                          f"Avg Max Tile: {avg_max_tile:.1f} | "
                          f"Best Tile: {max_tile_ever} | "
                          f"Mem: {len(self.agent.memory)} | "
                          f"Steps/sec: {sps:.1f}")
                    self.last_print_time = current_time
                
                last_log_time = current_time
                
            if completed_episodes > 0 and completed_episodes % 1000 == 0:
                if getattr(self, 'last_checkpoint_episode', -1) != completed_episodes:
                    self.agent.save_checkpoint(f"checkpoint_ep_{completed_episodes}.pth")
                    self.last_checkpoint_episode = completed_episodes
                    
                    if len(episode_scores) > 0:
                        current_avg_score = np.mean(episode_scores[-100:])
                        if not hasattr(self, 'best_avg_score') or current_avg_score > self.best_avg_score:
                            self.best_avg_score = current_avg_score
                            self.agent.save_checkpoint("best_model.pth")

        self.agent.save_checkpoint("final_model.pth")
        
        # Generate training summary
        total_games_so_far = max(1, completed_episodes)
        summary = {
            "average_score": float(np.mean(episode_scores[-100:])) if len(episode_scores) > 0 else 0,
            "best_score": int(np.max(episode_scores)) if len(episode_scores) > 0 else 0,
            "highest_tile_ever": int(np.max(episode_max_tiles)) if len(episode_max_tiles) > 0 else 0,
            "success_512": float((self.success_512_count / total_games_so_far) * 100),
            "success_1024": float((self.success_1024_count / total_games_so_far) * 100),
            "success_2048": float((self.success_2048_count / total_games_so_far) * 100),
            "total_training_time": int(time.time() - start_time)
        }
        
        with open(os.path.join(Config.BASE_DIR, "training_summary.json"), 'w') as f:
            json.dump(summary, f, indent=4)
            
        print("Training finished!")
