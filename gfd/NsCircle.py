"""Dataloader for the NsCircle dataset

The dataloader outputs a dictionary with the following keys:
- mesh_pos: (T, N, 2) tensor of the mesh position at each time step (constant for NsCircle)
- edges: (E, 2) tensor of the edges in the mesh, defined by the indices of the nodes
- velocity: (T, N, 2) tensor of the velocity field at each time step
- pressure: (T, N, 2) tensor of the pressure field at each time step
- node_type: (T, N) tensor of the type of each node. The types are integer labels and
  follows the same encoding as MeshGraphNet (NORMAL=0, INPUT=4, OUTPUT=5, WALL=6,
  DISABLE=2)
"""

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn.functional as F
import gfd.transforms as gfdt
import gfd.datasets as gfdd
import os
from typing import Union, List, Tuple, Optional, Dict

class NsCircleDataset(Dataset):
    """
    We essentially just load the gfd dataset implementation directly and then convert all of its attributes
    so that they match what the graph transformer pipeline expects once they are loaded.

    We also use a different clustering algorithm since we have a static mesh, and we don't need to worry
    about clustering differently per timestep.
    """
    def __init__(self, path, mode='train', steps=100, max_cluster_size=80):
        super(NsCircleDataset, self).__init__()
        transform = transforms.Compose([
            gfdt.RandomNodeSubset(3000),
            gfdt.ConnectKNN(6, period=[None, "auto"]),
            gfdt.ScaleNs({'u': (-2.1,2.6), 'v': (-2.25,2.1), 'p': (-3.7,2.35), 'Re': (500,1000)}, format='uvp'),
            gfdt.ScaleEdgeAttr(0.1),
            gfdt.RandomGraphRotation(eq='ns', format='uvp'),
            gfdt.RandomGraphFlip(eq='ns', format='uvp'),
            gfdt.AddUniformNoise(0.01)
        ])
        self.max_cluster_size=max_cluster_size
        self.steps=steps
        if(mode == 'train'):
            self.gfd_dataset = gfdd.NsCircle(format='uvp', path=os.path.join(path, mode, 'NsCircle.h5'), training_info={"n_in":1, "n_out":steps, "step":1, "T":100}, transform=transform)
        elif(mode == 'test'):
            self.gfd_dataset = gfdd.NsCircle(format='uvp', path=os.path.join(path, mode, 'NsCircleMidRe.h5'), training_info={"n_in":1, "n_out":steps, "step":1, "T":100}, transform=transform)

    def __len__(self):
        return len(self.gfd_dataset)

    def __getitem__(self, item):
        gfd_item = self.gfd_dataset[item]
        mesh_pos = gfd_item['pos'].unsqueeze(0).repeat(self.steps+1,1,1)
        edges = gfd_item['edge_index'].t().unsqueeze(0).repeat(self.steps+1,1,1)

        # Combine GFD initial condition and targets into one "continuous" tensor representing the whole scene
        total_field = torch.cat((gfd_item['field'], gfd_item['target']), dim=1)

        # Get u and v components, stack them
        u = total_field[:, torch.arange(0, total_field.shape[1], 3)].t()
        v = total_field[:, torch.arange(1, total_field.shape[1], 3)].t()
        velocity = torch.stack([u, v], dim=-1)
        
        # Get pressure component. Add a zero channel in the second index (missing info EAGLE has but NsCircle doesn't)
        pressure_scalar = total_field[:, torch.arange(2, total_field.shape[1], 3)].t()  # [T, N]
        pressure = torch.zeros(*pressure_scalar.shape, 2, dtype=pressure_scalar.dtype)
        pressure[..., 0] = pressure_scalar
        pressure[..., 1] = 0.0

        lookup = torch.tensor([0,6,5,4,6]) # Have NsCircle node types match EAGLE node types (but I think it shouldn't matter?)
        node_types = lookup[gfd_item['bound'].long()]
        node_types = F.one_hot(node_types, num_classes=9).float().unsqueeze(0).repeat(self.steps+1,1,1)

        clusters = morton_index_matrix(mesh_pos[0], self.max_cluster_size).unsqueeze(0).repeat(self.steps+1,1,1)

        output = {
            "mesh_pos": mesh_pos,
            "edges": edges,
            "velocity": velocity,
            "pressure": pressure,
            "node_type": node_types,
            "cluster": clusters
        }
        return output

def morton_index_matrix(x, m):
    """
    x: Tensor [N, 2] of float positions
    m: max cluster size

    Returns:
        index_matrix: LongTensor [K, m]
            Each row k contains the indices belonging to cluster k,
            padded with -1 as needed.
    """
    N = x.shape[0]

    # ---- 1. Normalize positions to 0..65535 for Morton coding ----
    x_norm = (x - x.min(0).values) / (x.max(0).values - x.min(0).values + 1e-9)
    x_int = (x_norm * 65535).long()   # [N,2]

    # ---- 2. Compute Morton (Z-order) codes ----
    morton = torch.zeros(N, dtype=torch.long)
    for bit in range(16):  # 16 bits for 2D gives 32-bit Morton code
        morton |= ((x_int[:,0] >> bit) & 1) << (2 * bit)
        morton |= ((x_int[:,1] >> bit) & 1) << (2 * bit + 1)

    # ---- 3. Sort points by Morton code ----
    order = torch.argsort(morton)

    # ---- 4. Partition into clusters of size m ----
    K = (N + m - 1) // m  # number of clusters (ceil)
    index_matrix = torch.full((K, m), -1, dtype=torch.long)

    # fill cluster rows
    for k in range(K):
        start = k * m
        end = min(start + m, N)
        count = end - start
        if count > 0:
            index_matrix[k, :count] = order[start:end]
        index_matrix = torch.cat([index_matrix, -torch.ones(1, index_matrix.shape[1])], dim=0)

    return index_matrix

def collate(x_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Aggregate a list of samples into a batch and pad the sequences to account for
    different number of nodes and edges in each sample.

    The function adds ghost nodes and edges to each sample so that they all have the
    same shape. The ghost nodes are added at the end of the sequence, and the ghost
    edges are added at the end of the edge list.

    Parameters:
        x_list (List[Dict[str, torch.Tensor]]): List of samples to aggregate.

    Returns:
        Dict[str, torch.Tensor]: Dictionary containing the aggregated samples.
    """
    # Find the maximum number of nodes and edges in the batch
    N_max = max([x["mesh_pos"].shape[-2] for x in x_list])
    E_max = max([x["edges"].shape[-2] for x in x_list])
    C_max = max([x["cluster"].shape[-2] for x in x_list])

    for batch, x in enumerate(x_list):
        # This step add phantom nodes to reach N_max + 1 nodes
        for key in ["mesh_pos", "velocity", "pressure"]:
            tensor = x[key]
            T, N, S = tensor.shape
            x[key] = torch.cat([tensor, torch.zeros(T, N_max - N + 1, S)], dim=1)

        tensor = x["node_type"]
        T, N, S = tensor.shape
        x["node_type"] = torch.cat([tensor, 2 * torch.ones(T, N_max - N + 1, S)], dim=1)

        x["cluster_mask"] = torch.ones_like(x["cluster"])
        x["cluster_mask"][x["cluster"] == -1] = 0
        x["cluster"][x["cluster"] == -1] = N_max

        if x["cluster"].shape[1] < C_max:
            c = x["cluster"].shape[1]
            x["cluster"] = torch.cat(
                [
                    x["cluster"],
                    N_max
                    * torch.ones(
                        x["cluster"].shape[0], C_max - c, x["cluster"].shape[-1]
                    ),
                ],
                dim=1,
            )
            x["cluster_mask"] = torch.cat(
                [
                    x["cluster_mask"],
                    torch.zeros(
                        x["cluster_mask"].shape[0], C_max - c, x["cluster"].shape[-1]
                    ),
                ],
                dim=1,
            )

        edges = x["edges"]
        T, E, S = edges.shape
        x["edges"] = torch.cat([edges, N_max * torch.ones(T, E_max - E + 1, S)], dim=1)
        x["mask"] = torch.cat([torch.ones(T, N), torch.zeros(T, N_max - N + 1)], dim=1)

    output = {key: torch.empty(1) for key in x_list[0].keys()}
    for key in output.keys():
        output[key] = torch.stack([x[key] for x in x_list], dim=0)
    return output