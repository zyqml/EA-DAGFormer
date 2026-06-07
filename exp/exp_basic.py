import importlib
import os

import torch


class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.model_dict = {args.model: self._load_model_module(args.model)}
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    @staticmethod
    def _load_model_module(model_name):
        name_map = {
            "iTransformer": "iTransformer",
            "Concat_iTransformer": "Concat_iTransformer",
            "DAG_iTransformer": "DAG_iTransformer",
            "EA_DAGFormer": "EA_DAGFormer",
        }
        module_name = name_map.get(model_name, model_name)
        try:
            return importlib.import_module(f"models.{module_name}")
        except Exception as exc:
            raise ImportError(f"Failed to import model '{model_name}' from models/{module_name}.py: {exc}") from exc

    def _build_model(self):
        raise NotImplementedError

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device(f"cuda:{self.args.gpu}")
            print(f"Use GPU: cuda:{self.args.gpu}")
        else:
            device = torch.device("cpu")
            print("Use CPU")
        return device
