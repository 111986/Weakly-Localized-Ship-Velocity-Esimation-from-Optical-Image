import re
import time
import json
import datetime
from pathlib import Path
from typing import Dict

import torch

from misc import dist
from data.coco.coco_utils import get_coco_api_from_dataset
#
from det_engine import train_one_epoch, evaluate
from model.RTDETR.rtdetr import DETR
from model.RTDETR.criterion import SetCriterion
from model.RTDETR.matcher import HungarianMatcher
from model.RTDETR.postprocessor import RTDETRPostProcessor
from torch.cuda.amp.grad_scaler import GradScaler
from data.dataloader import DataLoader, default_collate_fn
from optim.ema import ModelEMA
from data.coco.coco_dataset import CocoDetection
from data.transforms import Compose
import torch.optim as optim


class DetSolver(object):
    def __init__(self, args):
        self.clip_max_norm = args.clip_max_norm
        self.lr_scheduler = None
        self.optimizer = None
        self.scaler = None
        self.ema = None
        self.model = DETR()
        self.find_unused_parameters = args.find_unused_parameters
        self.sync_bn = args.sync_bn
        self.log_step = 100
        self.checkpoint_step = 1
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.last_epoch = -1
        self.criterion = SetCriterion(
            matcher=HungarianMatcher(
                weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}, alpha=0.25, gamma=2.0),
            weight_dict={"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2},
            losses=['vfl', 'boxes'],
            alpha=0.75,
            gamma=2.0
        )
        self.postprocessor = RTDETRPostProcessor(num_top_queries=300, num_classes=args.num_classes)
        self.tuning = args.tuning
        self.resume = args.resume
        self.use_ema = args.use_ema
        self.epoch = args.epoch
        self.output_dir = args.output_dir
        self.train_dataloader_shuffle = True
        self.val_dataloader_shuffle = False
        self.train_dataset_transform = [
            {"type": "RandomPhotometricDistort", "p": 0.5},
            {"type": "RandomZoomOut", "fill": 0},
            {"type": "RandomIoUCrop", "p": 0.8},
            {"type": "SanitizeBoundingBox", "min_size": 1},
            {"type": "RandomHorizontalFlip"},
            {"type": "Resize", "size": [640, 640], },
            {"type": "ToImageTensor"},
            {"type": "ConvertDtype"},
            {"type": "SanitizeBoundingBox", "min_size": 1},
            {"type": "ConvertBox", "out_fmt": 'cxcywh', "normalize": True}]
        self.val_dataset_transform = [
            {"type": "Resize", "size": [640, 640], },
            {"type": "ToImageTensor"},
            {"type": "ConvertDtype"}
        ]
        self.train_dataset = CocoDetection(img_folder=args.train_img_path, ann_file=args.ann_file, return_masks=False, transforms=Compose(ops=self.train_dataset_transform), remap_mscoco_category=True)
        self.val_dataset = CocoDetection(img_folder=args.val_img_path, ann_file=args.ann_file, return_masks=False, transforms=Compose(ops=self.val_dataset_transform), remap_mscoco_category=True)
        self.train_dataloader = DataLoader(self.train_dataset, batch_size=8, shuffle=self.train_dataloader_shuffle, num_workers=4, drop_last=True, collate_fn=default_collate_fn)
        self.val_dataloader = DataLoader(self.val_dataset, batch_size=8, shuffle=self.val_dataloader_shuffle, num_workers=4, drop_last=False, collate_fn=default_collate_fn)

    def setup(self, ):
        '''Avoid instantiating unnecessary classes
        '''
        self.model = dist.warp_model(self.model.to(self.device), self.find_unused_parameters, self.sync_bn)
        self.criterion = self.criterion.to(self.device)

        # NOTE (lvwenyu): should load_tuning_state before ema instance building
        if self.tuning:
            print(f'Tuning checkpoint from {self.tuning}')
            self.load_tuning_state(self.tuning)

        self.scaler = GradScaler(enabled=True)
        if self.use_ema:
            print("use ema")
            self.ema = ModelEMA(model=self.model, decay=0.9999, warmups=2000).to(self.device)
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def fit(self):
        print("Start training")
        self.train()
        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('number of params:', n_parameters)

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        # best_stat = {'coco_eval_bbox': 0, 'coco_eval_masks': 0, 'epoch': -1, }
        best_stat = {'epoch': -1, }

        start_time = time.time()
        for epoch in range(self.last_epoch + 1, self.epoch):
            if dist.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = train_one_epoch(
                self.model, self.criterion, self.train_dataloader, self.optimizer, self.device, epoch,
                self.clip_max_norm, print_freq=self.log_step, ema=self.ema, scaler=self.scaler)

            self.lr_scheduler.step()

            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'checkpoint.pth']
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % self.checkpoint_step == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist.save_on_master(self.state_dict(epoch), checkpoint_path)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module, self.criterion, self.postprocessor, self.val_dataloader, base_ds, self.device, self.output_dir
            )

            # TODO
            for k in test_stats.keys():
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
            print('best_stat: ', best_stat)

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         **{f'test_{k}': v for k, v in test_stats.items()},
                         'epoch': epoch,
                         'n_parameters': n_parameters}

            if self.output_dir and dist.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                       self.output_dir / "eval" / name)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))

    def train(self, ):
        self.setup()
        param_groups = [{"params": [p for n, p in self.model.named_parameters() if "backbone" in n], "lr": 1e-5},
                        {"params": [p for n, p in self.model.named_parameters()
                                    if re.match(r"^(?=.*encoder(?=.*bias|.*norm.*weight)).*$", n)], "weight_decay": 0.},
                        {"params": [p for n, p in self.model.named_parameters()
                                    if re.match(r"^(?=.*decoder(?=.*bias|.*norm.*weight)).*$", n)], "weight_decay": 0.}]
        self.optimizer = optim.AdamW(param_groups, lr=0.0001, betas=(0.9, 0.999),  weight_decay=0.0001)
        self.lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer=self.optimizer, gamma=0.1, milestones=[1000])

        # NOTE instantiating order
        if self.resume:
            print(f'Resume checkpoint from {self.resume}')
            self.resume(self.resume)

        self.train_dataloader = dist.warp_loader(self.train_dataloader, shuffle=self.train_dataloader_shuffle)
        self.val_dataloader = dist.warp_loader(self.val_dataloader, shuffle=self.val_dataloader_shuffle)

    def val(self, ):
        self.eval()

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                                              self.val_dataloader, base_ds, self.device, self.output_dir)

        if self.output_dir:
            dist.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")

        return

    def load_tuning_state(self, path, ):
        """only load model for tuning and skip missed/mismatched keys
        """
        if 'http' in path:
            state = torch.hub.load_state_dict_from_url(path, map_location='cpu')
        else:
            state = torch.load(path, map_location='cpu')

        module = dist.de_parallel(self.model)

        # TODO hard code
        if 'ema' in state:
            stat, infos = self._matched_state(module.state_dict(), state['ema']['module'])
        else:
            stat, infos = self._matched_state(module.state_dict(), state['model'])

        module.load_state_dict(stat, strict=False)
        print(f'Load model.state_dict, {infos}')

    @staticmethod
    def _matched_state(state: Dict[str, torch.Tensor], params: Dict[str, torch.Tensor]):
        missed_list = []
        unmatched_list = []
        matched_state = {}
        for k, v in state.items():
            if k in params:
                if v.shape == params[k].shape:
                    matched_state[k] = params[k]
                else:
                    unmatched_list.append(k)
            else:
                missed_list.append(k)

        return matched_state, {'missed': missed_list, 'unmatched': unmatched_list}

    def state_dict(self, last_epoch):
        '''state dict
        '''
        state = {'model': dist.de_parallel(self.model).state_dict(), 'date': datetime.datetime.now().isoformat(),
                 'last_epoch': last_epoch}
        # TODO

        if self.optimizer is not None:
            state['optimizer'] = self.optimizer.state_dict()

        if self.lr_scheduler is not None:
            state['lr_scheduler'] = self.lr_scheduler.state_dict()
            # state['last_epoch'] = self.lr_scheduler.last_epoch

        if self.ema is not None:
            state['ema'] = self.ema.state_dict()

        if self.scaler is not None:
            state['scaler'] = self.scaler.state_dict()

        return state

    def load_state_dict(self, state):
        '''load state dict
        '''
        # TODO
        if getattr(self, 'last_epoch', None) and 'last_epoch' in state:
            self.last_epoch = state['last_epoch']
            print('Loading last_epoch')

        if getattr(self, 'model', None) and 'model' in state:
            if dist.is_parallel(self.model):
                self.model.module.load_state_dict(state['model'])
            else:
                self.model.load_state_dict(state['model'])
            print('Loading model.state_dict')

        if getattr(self, 'ema', None) and 'ema' in state:
            self.ema.load_state_dict(state['ema'])
            print('Loading ema.state_dict')

        if getattr(self, 'optimizer', None) and 'optimizer' in state:
            self.optimizer.load_state_dict(state['optimizer'])
            print('Loading optimizer.state_dict')

        if getattr(self, 'lr_scheduler', None) and 'lr_scheduler' in state:
            self.lr_scheduler.load_state_dict(state['lr_scheduler'])
            print('Loading lr_scheduler.state_dict')

        if getattr(self, 'scaler', None) and 'scaler' in state:
            self.scaler.load_state_dict(state['scaler'])
            print('Loading scaler.state_dict')

    def _resume(self, path):
        '''load resume
        '''
        # for cuda:0 memory
        state = torch.load(path, map_location='cpu')
        self.load_state_dict(state)

    def eval(self, ):
        self.setup()
        self.val_dataloader = dist.warp_loader(self.val_dataloader, shuffle=self.val_dataloader_shuffle)

        if self.resume:
            print(f'resume from {self.resume}')
            self._resume(self.resume)
