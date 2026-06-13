import torch
import torch.nn as nn
import torch.optim as optim
import random
import os
import math
import numpy as np
from config import Config
from dueling_network import DuelingDDQN
from replay_memory import ReplayMemory

class DQNAgent:
    def __init__(self):
        self.policy_net = DuelingDDQN().to(Config.DEVICE)
        self.target_net = DuelingDDQN().to(Config.DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=Config.LR)
        self.memory = ReplayMemory(Config.MEMORY_CAPACITY)
        
        self.steps_done = 0
        self.episodes_done = 0
        self.epsilon = Config.EPSILON_START
        
        # Mixed Precision Training
        self.scaler = torch.amp.GradScaler('cuda', enabled=Config.USE_AMP)
        
        # Huber Loss
        self.criterion = nn.SmoothL1Loss()

    def select_actions(self, states_batch, valid_actions_batch, evaluate=False):
        # Epsilon decay
        if evaluate:
            eps_threshold = 0.0
        else:
            self.epsilon = Config.EPSILON_END + (Config.EPSILON_START - Config.EPSILON_END) * \
                           math.exp(-1. * self.episodes_done / (Config.EPSILON_DECAY_EPISODES / 5.0))
            self.epsilon = max(Config.EPSILON_END, self.epsilon)
            eps_threshold = self.epsilon

        batch_size = len(states_batch)
        actions = []
        
        # We can predict all states at once for exploitation
        exploit_indices = []
        
        for i in range(batch_size):
            valid_actions = valid_actions_batch[i]
            if len(valid_actions) == 0:
                actions.append(-1)
                continue
                
            sample = random.random()
            if sample > eps_threshold:
                exploit_indices.append(i)
                actions.append(-1) # Placeholder
            else:
                actions.append(random.choice(valid_actions))
                
        if len(exploit_indices) > 0:
            states_np = np.array([states_batch[i] for i in exploit_indices])
            states_tensor = torch.from_numpy(states_np).to(Config.DEVICE)
            with torch.no_grad():
                with torch.amp.autocast('cuda', enabled=Config.USE_AMP):
                    q_values = self.policy_net(states_tensor)
            
            q_values_np = q_values.cpu().numpy()
            
            for idx, batch_idx in enumerate(exploit_indices):
                valid_actions = valid_actions_batch[batch_idx]
                q_vals = q_values_np[idx]
                
                # Mask out invalid actions
                masked_q_vals = [q_vals[a] if a in valid_actions else -float('inf') for a in range(4)]
                best_action = max(range(4), key=lambda x: masked_q_vals[x])
                actions[batch_idx] = best_action
                
        return actions

    def optimize_model(self):
        if len(self.memory) < Config.BATCH_SIZE:
            return 0.0

        states, actions, rewards, next_states, dones = self.memory.sample(Config.BATCH_SIZE)

        with torch.amp.autocast('cuda', enabled=Config.USE_AMP):
            # Q(s, a) from policy net
            state_action_values = self.policy_net(states).gather(1, actions)
            
            # Double DQN: Policy net selects best next action
            with torch.no_grad():
                next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
                
                # Target net evaluates the selected next action
                next_state_values = self.target_net(next_states).gather(1, next_actions)
                
                # Expected Q values
                expected_state_action_values = rewards + (Config.GAMMA * next_state_values * (1.0 - dones))

            # Huber Loss
            loss = self.criterion(state_action_values, expected_state_action_values)

        # Optimize the model
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        
        # Gradient Clipping
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        
        self.scaler.step(self.optimizer)
        self.scaler.update()

        self.steps_done += 1
        
        if self.steps_done % Config.TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def save_checkpoint(self, filename="checkpoint.pth"):
        path = os.path.join(Config.SAVE_DIR, filename)
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'steps_done': self.steps_done,
            'episodes_done': self.episodes_done,
            'epsilon': self.epsilon
        }, path)

    def load_checkpoint(self, filename="checkpoint.pth"):
        path = os.path.join(Config.SAVE_DIR, filename)
        if os.path.isfile(path):
            checkpoint = torch.load(path, map_location=Config.DEVICE)
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.steps_done = checkpoint['steps_done']
            self.episodes_done = checkpoint['episodes_done']
            self.epsilon = checkpoint['epsilon']
            print(f"Loaded checkpoint '{filename}'")
        else:
            print(f"No checkpoint found at '{path}'")
