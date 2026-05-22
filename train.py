"""Train one experiment. Reads config.yaml; CLI picks variants and overrides hyperparams.

  python train.py --data utah_to_co --model deeplabv3plus --input rgb --loss ce --run-id demo

Optional: --lr / --epochs / --batch-size / --config <path>
"""
import argparse
import json
import sys
from pathlib import Path

import pytorch_lightning as pl
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data import FIELD_INPUT_MODES, IrrigationDataset, gather_tiles, split_train_val  # noqa: E402
from src.lit import SegLit  # noqa: E402


def parse(cfg):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    p.add_argument("--data",  required=True, choices=list(cfg["splits"]))
    p.add_argument("--model", required=True, choices=list(cfg["models"]))
    p.add_argument("--input", required=True, choices=list(cfg["inputs"]))
    p.add_argument("--loss",  required=True, choices=list(cfg["losses"]))
    p.add_argument("--run-id", required=True)
    p.add_argument("--lr",         type=float, default=None)
    p.add_argument("--epochs",     type=int,   default=None)
    p.add_argument("--batch-size", type=int,   default=None)
    p.add_argument("--seg-weight",  type=float, default=1.0)
    p.add_argument("--cons-weight", type=float, default=0.0)
    p.add_argument("--mask-weight", type=float, default=0.0)
    return p.parse_args()


def main():
    cfg_path = ROOT / "config.yaml"
    if "--config" in sys.argv:
        cfg_path = Path(sys.argv[sys.argv.index("--config") + 1])
    cfg = yaml.safe_load(cfg_path.read_text())
    args = parse(cfg)

    d = dict(cfg["defaults"])
    if args.lr is not None:         d["lr"] = args.lr
    if args.epochs is not None:     d["max_epochs"] = args.epochs
    if args.batch_size is not None: d["batch_size"] = args.batch_size

    inp   = cfg["inputs"][args.input]
    model = cfg["models"][args.model]
    loss  = cfg["losses"][args.loss]
    split = cfg["splits"][args.data]

    pl.seed_everything(d["seed"], workers=True)
    print(f"run_id={args.run_id}  data={args.data}  model={args.model}  input={args.input}  loss={args.loss}")

    # ---- data ----
    needs_field = inp["mode"] in FIELD_INPUT_MODES or args.cons_weight > 0 or args.mask_weight > 0
    train_all = gather_tiles(d["data_root"], split["train_state"], require_field=needs_field)
    train_tiles, val_tiles = split_train_val(train_all, d["val_frac"], d["seed"])
    print(f"train={len(train_tiles)}  val={len(val_tiles)}  needs_field={needs_field}", flush=True)

    dl_kw = dict(batch_size=d["batch_size"], num_workers=d["num_workers"], pin_memory=True)
    return_inst = args.cons_weight > 0 or args.mask_weight > 0
    train_dl = DataLoader(IrrigationDataset(train_tiles, inp["mode"], augment=d["augment"],
                                            return_instance=return_inst),
                          shuffle=True, drop_last=True, **dl_kw)
    val_dl   = DataLoader(IrrigationDataset(val_tiles,   inp["mode"], augment=False,
                                            return_instance=return_inst),
                          shuffle=False, drop_last=False, **dl_kw)

    # ---- model ----
    lit = SegLit(
        arch=model["arch"], encoder=model["encoder"],
        in_channels=inp["in_channels"], num_classes=d["num_classes"],
        loss_name=args.loss,
        lr=d["lr"], weight_decay=d["weight_decay"],
        ce_weight=loss["ce_weight"], dice_weight=loss["dice_weight"],
        seg_weight=args.seg_weight, cons_weight=args.cons_weight, mask_weight=args.mask_weight,
        pretrained=d["pretrained"], max_epochs=d["max_epochs"],
    )

    # ---- trainer ----
    ckpt_dir = Path(d["ckpt_root"]) / args.run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(dirpath=str(ckpt_dir), filename="best",
                              monitor=d["monitor"], mode=d["monitor_mode"], save_top_k=1)
    es_cb   = EarlyStopping(monitor=d["monitor"], mode=d["monitor_mode"],
                            patience=d["early_stopping_patience"])

    trainer = pl.Trainer(
        max_epochs=d["max_epochs"], accelerator="gpu", devices=1,
        precision=d["precision"], callbacks=[ckpt_cb, es_cb],
        gradient_clip_val=1.0, log_every_n_steps=20,
        enable_progress_bar=False, logger=False,
    )
    trainer.fit(lit, train_dl, val_dl)

    # ---- test on every test state separately ----
    best = ckpt_cb.best_model_path or None
    if best:
        lit = SegLit.load_from_checkpoint(best)

    per_state = {}
    for ts in split["test_states"]:
        tiles = gather_tiles(d["data_root"], ts, require_field=needs_field)
        if not tiles:
            print(f"WARN: no tiles for test state {ts}", flush=True); continue
        dl  = DataLoader(IrrigationDataset(tiles, inp["mode"], augment=False,
                                           return_instance=return_inst),
                         shuffle=False, **dl_kw)
        out = trainer.test(lit, dl, verbose=False)[0]
        per_state[ts] = {k: float(v) for k, v in out.items()}
        print(f"[{ts}] iou_macro={per_state[ts].get('test_iou_macro'):.4f}", flush=True)

    # ---- persist ----
    out_dir = Path(d["out_root"]); out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.run_id}.json", "w") as f:
        json.dump({
            "run_id":  args.run_id,
            "args":    vars(args),
            "split":   split,
            "input":   inp,
            "model":   model,
            "loss":    loss,
            "best_ckpt": best,
            "best_val":  float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else None,
            "test_per_state": per_state,
        }, f, indent=2)
    print(f"wrote {out_dir / (args.run_id + '.json')}", flush=True)


if __name__ == "__main__":
    main()
