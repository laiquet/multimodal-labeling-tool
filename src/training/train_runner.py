"""
Run Ultralytics YOLO training in its own process (started by the Train dialog).

    python -m src.training.train_runner --data <data.yaml> --model yolo11n-seg.pt
        --epochs 100 --imgsz 640 --batch 16 --device 0 --project <dir> --name <run>

Prints "SAVE_DIR: <run folder>" when training starts and the trained weights as a
final "BEST_WEIGHTS: <path>" line.
"""
import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train a YOLO model on an exported dataset")
    parser.add_argument("--data", required=True, help="data.yaml of the exported dataset")
    parser.add_argument("--model", required=True, help="Starting weights, e.g. yolo11n-seg.pt or a local .pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="-1 = auto")
    parser.add_argument("--device", default="0", help="GPU index, or cpu")
    parser.add_argument("--patience", type=int, default=50, help="Stop early after this many epochs without improvement")
    parser.add_argument("--project", required=True, help="Folder for training runs")
    parser.add_argument("--name", default="train")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(args.model)
    # Tell the dialog where the run lives so it can follow results.csv (per-epoch losses / metrics)
    model.add_callback("on_pretrain_routine_end",
                       lambda trainer: print(f"SAVE_DIR: {trainer.save_dir}", flush=True))
    results = model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, patience=args.patience, project=args.project, name=args.name,
        exist_ok=False, plots=True, verbose=True,
        workers=0 if sys.platform == "win32" else 8,  # Dataloader workers are unreliable on Windows
    )
    save_dir = Path(getattr(results, "save_dir", None) or model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        best = save_dir / "weights" / "last.pt"
    print(f"BEST_WEIGHTS: {best}", flush=True)
    return 0 if best.exists() else 1


if __name__ == "__main__":
    sys.exit(main())
