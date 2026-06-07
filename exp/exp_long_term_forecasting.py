import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import adjust_learning_rate


def metric_np(pred, true):
    pred = np.asarray(pred).reshape(-1)
    true = np.asarray(true).reshape(-1)
    err = pred - true
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    sst = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / sst) if sst > 0 else float("nan")
    return mse, rmse, mae, r2


def prefixed(prefix, name):
    return f"{prefix}_{name}" if prefix else name


def model_inner(model):
    return model.module if hasattr(model, "module") else model


class Exp_Long_Term_Forecast(Exp_Basic):
    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _artifact_prefix(self):
        return getattr(self.args, "artifact_prefix", "") or ""

    def _run_output_dir(self, setting):
        out = getattr(self.args, "run_output_dir", "") or ""
        if out:
            os.makedirs(out, exist_ok=True)
            return out
        out = os.path.join("./results", setting)
        os.makedirs(out, exist_ok=True)
        return out

    def _checkpoint_path(self, setting):
        out = getattr(self.args, "run_output_dir", "") or ""
        if out:
            return os.path.join(out, prefixed(self._artifact_prefix(), "checkpoint.pth"))
        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)
        return os.path.join(path, "checkpoint.pth")

    def _forward(self, batch_x, batch_y, batch_x_mark, batch_y_mark):
        if self.args.model == "EA_DAGFormer":
            return self.model(batch_x, batch_x_mark, batch_y, batch_y_mark)
        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
        return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

    def _shared_step(self, batch):
        batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)
        outputs = self._forward(batch_x, batch_y, batch_x_mark, batch_y_mark)
        f_dim = -1 if self.args.features == "MS" else 0
        outputs = outputs[:, -self.args.pred_len:, f_dim:]
        target = batch_y[:, -self.args.pred_len:, f_dim:].to(outputs.device)
        return outputs, target

    def _auxiliary_loss(self, outputs, target):
        inner = model_inner(self.model)
        aux = getattr(inner, "aux_loss", None)
        weight = float(getattr(inner, "aux_loss_weight", 0.0))
        if aux is None or weight <= 0:
            return outputs.new_tensor(0.0)
        return weight * aux.to(outputs.device)

    def vali(self, vali_data, vali_loader, criterion):
        losses = []
        self.model.eval()
        with torch.no_grad():
            for batch in vali_loader:
                outputs, target = self._shared_step(batch)
                losses.append(float(criterion(outputs, target).detach().cpu().item()))
        self.model.train()
        return float(np.average(losses)) if losses else float("nan")

    def train(self, setting):
        train_data, train_loader = self._get_data("train")
        vali_data, vali_loader = self._get_data("val")
        optimizer = self._select_optimizer()
        criterion = self._select_criterion()
        checkpoint_path = self._checkpoint_path(setting)
        skip_eval = bool(int(getattr(self.args, "skip_epoch_eval", 0) or 0))

        for epoch in range(self.args.train_epochs):
            start = time.time()
            losses = []
            self.model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                outputs, target = self._shared_step(batch)
                loss = criterion(outputs, target) + self._auxiliary_loss(outputs, target)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu().item()))
            train_loss = float(np.average(losses)) if losses else float("nan")
            vali_loss = float("nan") if skip_eval else self.vali(vali_data, vali_loader, criterion)
            print(f"Epoch {epoch + 1}/{self.args.train_epochs} | train {train_loss:.7f} | val {vali_loss:.7f} | {time.time() - start:.1f}s")
            adjust_learning_rate(optimizer, epoch + 1, self.args)

        torch.save(self.model.state_dict(), checkpoint_path)
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data("test")
        checkpoint_path = self._checkpoint_path(setting)
        if test and os.path.exists(checkpoint_path):
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))

        preds, trues = [], []
        self.model.eval()
        with torch.no_grad():
            for batch in test_loader:
                outputs, target = self._shared_step(batch)
                preds.append(outputs.detach().cpu().numpy())
                trues.append(target.detach().cpu().numpy())
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        out_dir = self._run_output_dir(setting)
        prefix = self._artifact_prefix()
        mse, rmse, mae, r2 = metric_np(preds, trues)
        np.save(os.path.join(out_dir, prefixed(prefix, "pred.npy")), preds)
        np.save(os.path.join(out_dir, prefixed(prefix, "true.npy")), trues)
        np.save(os.path.join(out_dir, prefixed(prefix, "metrics.npy")), np.array([mse, rmse, mae, r2], dtype=np.float64))
        print(f"Test metrics | MSE {mse:.6f} | RMSE {rmse:.6f} | MAE {mae:.6f} | R2 {r2:.6f}")
        return mse, rmse, mae, r2
