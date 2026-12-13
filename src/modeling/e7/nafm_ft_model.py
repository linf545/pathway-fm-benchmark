import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

from gnn.models.gnn import PretrainedGNN
from src.modeling.extract_nafm_embeddings import smiles_to_data


class NaFMClassifier(nn.Module):
    def __init__(self, checkpoint, n_outputs, binary=False):
        super().__init__()

        ckpt = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        hp = ckpt["hyper_parameters"]

        pretrained = PretrainedGNN(
            num_layer=hp["num_layer"],
            emb_dim=hp["emb_dim"],
            drop_ratio=hp["drop_ratio"],
            gnn_type=hp["gnn_type"],
            feat_dim=hp["feat_dim"],
        )

        prefix = "model.pretrain_gnn."
        state = {
            k[len(prefix):]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith(prefix)
        }

        pretrained.load_state_dict(state, strict=True)

        self.encoder = pretrained.representation_model
        self.emb_dim = hp["emb_dim"]
        self.head = nn.Linear(self.emb_dim, n_outputs)
        self.binary = binary

        self.encoder.requires_grad_(True)

        print(
            "NaFM pretrained checkpoint loaded:",
            checkpoint,
            "embedding dimension:", self.emb_dim,
            flush=True,
        )

    def forward(self, graphs):
        nodes = self.encoder(graphs)
        emb = global_mean_pool(nodes, graphs.batch)

        if emb.ndim != 2 or emb.shape[1] != self.emb_dim:
            raise RuntimeError(
                f"Unexpected NaFM embedding shape: {emb.shape}"
            )

        logits = self.head(emb)
        return logits.squeeze(1) if self.binary else logits
