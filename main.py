from RegressTrainer import RegressTrainer
import os

if __name__ == "__main__":
    os.environ["CUDA_LAUNCH_BLOCKING"] = '1'
    trainer = RegressTrainer(r"cfg/default.yaml")
    trainer.train()
