"""Pretrained ChemBERTa-2 SMILES encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer
from models.readouts import build_readout


class Smiles(Dataset):
    def __init__(self, frame, targets):
        self.smiles = frame.SMILES.tolist()
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        return {'smiles': self.smiles[i], 'y': torch.tensor(self.y[i])}


class ChemBERTaModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint)
        # add_pooling_layer=False: the MLM checkpoint has no trained pooler.
        self.encoder = AutoModel.from_pretrained(cfg.checkpoint,
                                                 add_pooling_layer=False).to(device)
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.config.hidden_size,
                                     n_targets).to(device)

    @property
    def device(self):
        return next(self.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(Smiles(frame, targets), batch_size=batch_size, shuffle=shuffle)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()),
                           'lr': self.cfg.encoder_lr})
        return groups

    def embed(self, batch):
        tokens = self.tokenizer(list(batch['smiles']), padding=True, truncation=True,
                                max_length=self.cfg.max_length, return_tensors='pt')
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        if self.cfg.freeze_encoder:
            with torch.no_grad():
                h = self.encoder(**tokens).last_hidden_state
        else:
            h = self.encoder(**tokens).last_hidden_state
        if self.cfg.pooling == 'cls':
            return h[:, 0, :]
        if self.cfg.pooling == 'mean':
            mask = tokens['attention_mask'].unsqueeze(-1).to(h.dtype)
            return (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        raise ValueError(f'Unknown pooling {self.cfg.pooling!r}')

    def forward(self, batch):
        return self.readout(self.embed(batch))