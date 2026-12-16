from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
RUN_DIR = ROOT / "runs"

IMAGE_SIZE = 224
BASE_CHANNELS = 16
BATCH_SIZE = 16
EPOCHS = 60
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
VAL_RATIO = 0.10
SEED = 42
USE_AMP = True
PIN_MEMORY = True
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Experiment D
ENCODER_LR = 1e-4
DECODER_LR = 1e-3
PRETRAINED = True

EXPERIMENT_NAME = "mobilenetv3_unet_224"