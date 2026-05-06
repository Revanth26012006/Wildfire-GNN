import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class WildfireGCN(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 64)
        self.conv2 = GCNConv(64, 32)
        self.out = GCNConv(32, 1)   # 1 logit output

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        x = self.out(x, edge_index)
        return x.squeeze()   # shape [num_nodes]
