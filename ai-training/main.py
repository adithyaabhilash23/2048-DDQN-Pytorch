import torch
import sys
from config import Config
from trainer import Trainer
from evaluation import evaluate

def main():
    print("="*40)
    print("2048 Dueling DDQN Training System")
    print("="*40)

    # Verify CUDA
    if not torch.cuda.is_available():
        print("[WARNING] CUDA is NOT available! Training will be extremely slow.")
        print("Aborting. Please ensure NVIDIA drivers and PyTorch with CUDA are installed.")
        sys.exit(1)

    print(f"Device     : {torch.cuda.get_device_name(0)}")
    print(f"CUDA Ver   : {torch.version.cuda}")
    print(f"Memory     : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print("="*40)

    Config.setup()

    print("Initializing Trainer...")
    trainer = Trainer()

    # Continue from latest checkpoint
    trainer.agent.load_checkpoint("checkpoint_ep_20000.pth")

    # Target total episodes
    TOTAL_EPISODES = 50000
    trainer.train(TOTAL_EPISODES)
    
    # Evaluate
    evaluate(trainer.agent, num_games=100)

if __name__ == "__main__":
    main()
