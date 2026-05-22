"""LightningModule: training step, validation/test metrics, optimizer.

Batch may be (x, y) or (x, y, inst_map). When inst_map is provided AND
cons_weight/mask_weight > 0, the corresponding field-aware auxiliary loss is
added to the segmentation loss:

    total = seg_weight * L_seg + cons_weight * L_cons + mask_weight * L_mask
"""
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torchmetrics.classification import MulticlassJaccardIndex, MulticlassF1Score

from .losses import build_loss, field_consistency_kl, field_consistency_js
from .models import build_model


class SegLit(pl.LightningModule):
    def __init__(self, arch: str, encoder: str, in_channels: int, num_classes: int,
                 loss_name: str, lr: float, weight_decay: float,
                 ce_weight: float = 0.5, dice_weight: float = 0.5,
                 seg_weight: float = 1.0, cons_weight: float = 0.0, mask_weight: float = 0.0,
                 pretrained: bool = True, max_epochs: int = 30):
        super().__init__()
        self.save_hyperparameters()
        self.net = build_model(arch, encoder, in_channels, num_classes, pretrained=pretrained)
        self.loss = build_loss(loss_name, num_classes, ce_weight=ce_weight, dice_weight=dice_weight)
        self.num_classes = num_classes
        self._make_metrics("val")
        self._make_metrics("test")

    def _make_metrics(self, prefix: str):
        setattr(self, f"{prefix}_iou_macro", MulticlassJaccardIndex(self.num_classes, average="macro"))
        setattr(self, f"{prefix}_iou_per",   MulticlassJaccardIndex(self.num_classes, average="none"))
        setattr(self, f"{prefix}_f1_macro",  MulticlassF1Score(self.num_classes, average="macro"))
        setattr(self, f"{prefix}_f1_per",    MulticlassF1Score(self.num_classes, average="none"))

    def forward(self, x): return self.net(x)

    @staticmethod
    def _unpack(batch):
        if len(batch) == 3:
            return batch[0], batch[1], batch[2]
        return batch[0], batch[1], None

    def _forward(self, x, y):
        logits = self.net(x)
        if logits.shape[-2:] != y.shape[-2:]:
            logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
        return logits

    def _compute_loss(self, logits, y, inst):
        total = self.hparams.seg_weight * self.loss(logits, y)
        if inst is not None and self.hparams.cons_weight > 0:
            total = total + self.hparams.cons_weight * field_consistency_kl(logits, inst)
        if inst is not None and self.hparams.mask_weight > 0:
            total = total + self.hparams.mask_weight * field_consistency_js(logits, inst)
        return total

    def training_step(self, batch, _):
        x, y, inst = self._unpack(batch)
        logits = self._forward(x, y)
        loss = self._compute_loss(logits, y, inst)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def _val_test_step(self, batch, prefix):
        x, y, inst = self._unpack(batch)
        logits = self._forward(x, y)
        loss = self._compute_loss(logits, y, inst)
        preds = logits.argmax(1)
        getattr(self, f"{prefix}_iou_macro").update(preds, y)
        getattr(self, f"{prefix}_iou_per").update(preds, y)
        getattr(self, f"{prefix}_f1_macro").update(preds, y)
        getattr(self, f"{prefix}_f1_per").update(preds, y)
        return loss

    def validation_step(self, batch, _):
        loss = self._val_test_step(batch, "val")
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch, _, dataloader_idx: int = 0):
        self._val_test_step(batch, "test")

    def on_validation_epoch_end(self): self._epoch_end_log("val")
    def on_test_epoch_end(self):       self._epoch_end_log("test")

    def _epoch_end_log(self, prefix: str):
        iou_m = getattr(self, f"{prefix}_iou_macro").compute()
        iou_p = getattr(self, f"{prefix}_iou_per").compute()
        f1_m  = getattr(self, f"{prefix}_f1_macro").compute()
        f1_p  = getattr(self, f"{prefix}_f1_per").compute()
        self.log(f"{prefix}_iou_macro", iou_m, prog_bar=True)
        self.log(f"{prefix}_f1_macro", f1_m)
        for c in range(self.num_classes):
            self.log(f"{prefix}_iou_c{c}", iou_p[c])
            self.log(f"{prefix}_f1_c{c}", f1_p[c])
        for k in ("iou_macro", "iou_per", "f1_macro", "f1_per"):
            getattr(self, f"{prefix}_{k}").reset()

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams.max_epochs)
        return {"optimizer": opt, "lr_scheduler": sch}
