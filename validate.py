import torch
from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.engine.validator import BaseValidator
import torch.nn.functional as F
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import TQDM, LOGGER
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.torch_utils import de_parallel, select_device


class ShipVelocityValidator:
    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None):
        super().__init__()
        self.args = args
        self.dataloader = dataloader
        self.save_dir = save_dir or get_save_dir(self.args)
        self.metrics = {}
        self.batch_i = None
        (self.save_dir / "labels" if self.args.save_txt else self.save_dir).mkdir(parents=True, exist_ok=True)
        self.args.imgsz = check_imgsz(self.args.imgsz, max_dim=1)

        self.plots = {}
        self.callbacks = _callbacks

    def init_metrics(self, model):
        self.metrics = {"mse": 0.0,
                        "n": 0,
                        "y_true": [],
                        "y_pred": []}

    def update_metrics(self, preds, batch):
        gt = batch['speed'].view(-1)   #ensure [B]
        pred = preds['speed'].view(-1)

        self.metrics['mse'] += F.mse_loss(pred, gt, reduction='sum').item()
        self.metrics['n'] += gt.shape[0]
        self.metrics['y_true'].extend(gt.tolist())
        self.metrics['y_pred'].extend(pred.tolist())

    def finalize_metrics(self):
        n = self.metrics['n']
        self.metrics['mse'] /= n

    def print_results(self):
        print(f"[TailSpeedValidator] MSE: {self.metrics['mse']:.4f}, "
              f"")

    def preprocess(self, batch):
        batch["img"] = batch["img"].to(self.device, non_blocking=True)
        batch["img"] = batch["img"].half() if self.args.half else batch["img"].float()
        batch["heatmap"] = batch["heatmap"].to(self.device)
        batch["speed"] = batch["speed"].to(self.device)
        return batch

    def __call__(self, trainer=None, model=None):
        self.training = trainer is not None
        if self.training:
            self.device = trainer.device
            self.args.half = self.device.type != 'cpu' and trainer.amp
            model = trainer.ema.ema or trainer.model
            model = model.half() if self.args.half else model.float()
            self.loss = torch.zeros_like(trainer.loss_items, device=trainer.device)
            self.args.plots &= trainer.stopper.possible_stop or (trainer.epoch == trainer.epochs - 1)
            model.eval()
        else:
            if str(self.args.model).endswith(".yaml") and model is None:
                LOGGER.warning("WARNING ⚠️ validating an untrained model YAML will result in 0 mAP.")
            from ultralytics.nn.tasks import attempt_load_weights
            self.device = select_device(self.args.device, self.args.batch)
            model = attempt_load_weights(model, device=self.device)
            model = model.half() if self.args.half else model.float()
            model.eval()

        bar = TQDM(self.dataloader, total=len(self.dataloader))
        self.init_metrics(de_parallel(model))
        self.jdict = []
        for batch_i, batch in enumerate(bar):
            self.batch_i = batch_i
            batch = self.preprocess(batch)
            preds = model(batch["img"])
            loss_item = model.loss(batch, preds)[1]
            self.loss += loss_item
            self.update_metrics(preds, batch)
        self.finalize_metrics()
        self.print_results()
        if self.training:
            model.float()
            results = {**trainer.label_loss_items(self.loss.cpu() / len(self.dataloader), prefix="val")}
            return {k: round(float(v), 5) for k, v in results.items()}, -self.metrics['mse']
        else:
            return self.metrics







