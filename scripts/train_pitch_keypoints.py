"""
xG Vision - Train Football Pitch Keypoint Detector
====================================================
Downloads a football pitch keypoint dataset from Roboflow and trains
a YOLOv8-pose model on your local GPU.

PREREQUISITES:
  1. Create a free Roboflow account at https://app.roboflow.com
  2. Go to Settings > API > Copy your API key
  3. Run this script:
     python scripts/train_pitch_keypoints.py --api-key YOUR_KEY_HERE

The trained model will be saved to:
  models/football_pitch_keypoints.pt

Author: Rishabh Vats
"""

import argparse
import os
import shutil
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Train a Football Pitch Keypoint Detector")
    parser.add_argument("--api-key", required=True, help="Your Roboflow API Key")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8, reduce if OOM)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for training (default: 640)")
    parser.add_argument("--model-base", type=str, default="yolov8n-pose.pt",
                        help="Base YOLO-Pose model to fine-tune from (default: yolov8n-pose.pt)")
    args = parser.parse_args()

    # =========================================================================
    # Step 1: Download the dataset from Roboflow
    # =========================================================================
    logger.info("Step 1/3: Downloading football pitch keypoint dataset from Roboflow...")
    
    try:
        from roboflow import Roboflow
    except ImportError:
        logger.info("Installing roboflow package...")
        os.system("pip install roboflow")
        from roboflow import Roboflow
    
    rf = Roboflow(api_key=args.api_key)
    
    # This is the official Roboflow football-field-detection keypoint dataset
    # If this specific project/version is unavailable, the user can substitute
    # any football pitch keypoint dataset from Roboflow Universe.
    try:
        project = rf.workspace().project("football-field-detection-f07vi")
        version = project.version(1)
        dataset = version.download("yolov8", location="datasets/football_pitch_keypoints")
        dataset_path = dataset.location
    except Exception as e:
        logger.error(f"Could not download the default dataset: {e}")
        logger.info("Trying alternative dataset...")
        try:
            project = rf.workspace().project("football-pitch-keypoints")
            version = project.version(1)
            dataset = version.download("yolov8", location="datasets/football_pitch_keypoints")
            dataset_path = dataset.location
        except Exception as e2:
            logger.error(f"Alternative also failed: {e2}")
            logger.info(
                "\n" + "="*60 + "\n"
                "MANUAL FALLBACK INSTRUCTIONS:\n"
                "1. Go to https://universe.roboflow.com\n"
                "2. Search for 'football pitch keypoints'\n"
                "3. Pick any project with >500 images\n"
                "4. Download in YOLOv8 format\n"
                "5. Extract to: datasets/football_pitch_keypoints/\n"
                "6. Re-run this script (it will skip download)\n"
                + "="*60
            )
            return

    logger.info(f"Dataset downloaded to: {dataset_path}")

    # =========================================================================
    # Step 2: Train the model
    # =========================================================================
    logger.info(f"Step 2/3: Training YOLOv8-Pose model for {args.epochs} epochs...")
    
    from ultralytics import YOLO
    
    model = YOLO(args.model_base)
    
    # Find the data.yaml inside the downloaded dataset
    data_yaml = os.path.join(dataset_path, "data.yaml")
    if not os.path.exists(data_yaml):
        # Some Roboflow exports nest it differently
        for root, dirs, files in os.walk(dataset_path):
            if "data.yaml" in files:
                data_yaml = os.path.join(root, "data.yaml")
                break
    
    if not os.path.exists(data_yaml):
        logger.error(f"Could not find data.yaml in {dataset_path}")
        return
        
    logger.info(f"Using data config: {data_yaml}")
    
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=0,       # Use GPU 0
        patience=10,     # Early stopping
        save=True,
        project="runs/pitch_keypoints",
        name="train",
        exist_ok=True,
    )

    # =========================================================================
    # Step 3: Copy the best weights to the models/ directory
    # =========================================================================
    best_weights = os.path.join("runs", "pitch_keypoints", "train", "weights", "best.pt")
    target_path = os.path.join("models", "football_pitch_keypoints.pt")
    
    if os.path.exists(best_weights):
        os.makedirs("models", exist_ok=True)
        shutil.copy2(best_weights, target_path)
        logger.info(f"Step 3/3: ✅ Model saved to {target_path}")
        logger.info("You can now run the pipeline and the keypoint model will be loaded automatically!")
    else:
        logger.error(f"Training completed but best.pt not found at {best_weights}")
        logger.info("Check the runs/pitch_keypoints/train/ directory for outputs.")

if __name__ == "__main__":
    main()
