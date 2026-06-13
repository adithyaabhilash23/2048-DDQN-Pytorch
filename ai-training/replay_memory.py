import numpy as np
import torch
from config import Config

class ReplayMemory:
    def __init__(self, capacity):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        
        # Preallocate memory as numpy arrays for speed
        self.states = np.zeros((capacity, 16), dtype=np.float32)
        self.next_states = np.zeros((capacity, 16), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = 1.0 if done else 0.0
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return (
            torch.from_numpy(self.states[ind]).to(Config.DEVICE, non_blocking=Config.NON_BLOCKING),
            torch.from_numpy(self.actions[ind]).to(Config.DEVICE, non_blocking=Config.NON_BLOCKING),
            torch.from_numpy(self.rewards[ind]).to(Config.DEVICE, non_blocking=Config.NON_BLOCKING),
            torch.from_numpy(self.next_states[ind]).to(Config.DEVICE, non_blocking=Config.NON_BLOCKING),
            torch.from_numpy(self.dones[ind]).to(Config.DEVICE, non_blocking=Config.NON_BLOCKING)
        )

    def __len__(self):
        return self.size
