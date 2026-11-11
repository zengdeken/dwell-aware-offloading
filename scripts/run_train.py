import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import params_from_args
from src.runner import train

if __name__ == "__main__":
    cfg = params_from_args()
    train(cfg)
