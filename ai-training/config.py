import torch
import os

class Config:
    # Hardware
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_AMP = True  # Automatic Mixed Precision
    PIN_MEMORY = True
    NON_BLOCKING = True
    
    # Environment
    NUM_PARALLEL_ENVS = 16
    
    # Training
    BATCH_SIZE = 512
    MEMORY_CAPACITY = 100000
    GAMMA = 0.99
    LR = 0.0001
    TARGET_UPDATE_FREQ = 1000
    
    # Exploration
    EPSILON_START = 1.0
    EPSILON_END = 0.05
    EPSILON_DECAY_EPISODES = 10000
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    SAVE_DIR = os.path.join(BASE_DIR, "saved_models")
    STATS_DIR = os.path.join(BASE_DIR, "stats")
    
    @classmethod
    def setup(cls):
        os.makedirs(cls.SAVE_DIR, exist_ok=True)
        os.makedirs(cls.STATS_DIR, exist_ok=True)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
