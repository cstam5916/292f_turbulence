import torch.nn as nn
import torch
from Models.base import MLP, GNN

NODE_NORMAL = 0
NODE_INPUT = 4
NODE_OUTPUT = 5
NODE_WALL = 6
NODE_DISABLE = 2


class GraphViT(nn.Module):
    def __init__(self, state_size, w_size=512, n_attention=4, nb_gn=4, n_heads=4):
        super(GraphViT, self).__init__()
        pos_start = -3
        pos_length = 8
        self.encoder = Encoder(nb_gn, state_size, pos_length)
        self.graph_pooling = GraphPooling(w_size, pos_length=pos_length)
        self.graph_retrieve = GraphRetrieveSimple(w_size, pos_length, state_size)
        self.attention = nn.ModuleList([AttentionBlock_PreLN(w_size, pos_length, n_heads) for _ in range(n_attention)])
        self.ln = nn.LayerNorm(w_size)

        self.noise_std = 0.0
        self.positional_encoder = Positional_Encoder(pos_start, pos_length)

        # physics defaults (can be overridden per-call) 
        self.phys_defaults = dict(
            rho=1.0,            # density
            nu=1.0e-3,          # kinematic viscosity
            dt=1.0,             # time step (simulation units)
            lambda_div=0.0,     # set >0 to enable divergence ablation
            lambda_mom=0.0,     # set >0 to enable momentum ablation
            lambda_bc=0.0,      # set >0 to penalize boundary violations
            lambda_spec=0.0,    # set >0 to enable spectrum/structure loss
            spec_grid=64        # raster size for spectrum term
        )

    def forward(self, mesh_pos, edges, state, node_type, clusters, clusters_mask, apply_noise=False):
        if apply_noise:
            # Following MGN, this add noise to the input. Better results are obtained with longer windows and no noise
            mask = torch.logical_or(node_type[:, 0, :, NODE_NORMAL] == 1, node_type[:, 0, :, NODE_OUTPUT] == 1)
            noise = torch.randn_like(state[:, 0]).to(state[:, 0].device) * self.noise_std
            state[:, 0][mask] = state[:, 0][mask] + noise[mask]

        state_hat, output_hat = [state[:, 0]], []
        target = []

        for t in range(1, state.shape[1]):
            mesh_posenc, cluster_posenc = self.positional_encoder(mesh_pos[:, t - 1], clusters[:, t - 1],
                                                                  clusters_mask[:, t - 1])

            V, E = self.encoder(mesh_pos[:, t - 1], edges[:, t - 1], state_hat[-1], node_type[:, t - 1], mesh_posenc)
            W = self.graph_pooling(V, clusters[:, t - 1], mesh_posenc, clusters_mask[:, t - 1])

            # This attention_mask deals with the ghost nodes needed to batch multiple simulations
            attention_mask = clusters_mask[:, t - 1].sum(-1, keepdim=True) == 0
            attention_mask = attention_mask.unsqueeze(1).repeat(1, len(self.attention), 1, W.shape[1]).view(-1, W.shape[1], W.shape[1])
            attention_mask[:, torch.eye(W.shape[1], dtype=torch.bool)] = False
            attention_mask = attention_mask.transpose(-1, -2)

            for i, a in enumerate(self.attention):
                W = a(W, attention_mask, cluster_posenc)
            W = self.ln(W)

            next_output = self.graph_retrieve(W, V, clusters[:, t - 1], mesh_posenc, edges[:, t - 1], E)
            next_state = state_hat[-1] + next_output

            target.append(state[:, t] - state_hat[-1])

            # Following MGN, we force the boundary conditions at each steps
            mask = torch.logical_or(node_type[:, t, :, NODE_INPUT] == 1, node_type[:, t, :, NODE_WALL] == 1)
            mask = torch.logical_or(mask, node_type[:, t, :, NODE_DISABLE] == 1)
            next_state[mask, :] = state[:, t][mask, :]

            state_hat.append(next_state)
            output_hat.append(next_output)

        velocity_hat = torch.stack(state_hat, dim=1)
        output_hat = torch.stack(output_hat, dim=1)

        target = torch.stack(target, dim=1)
        return velocity_hat, output_hat, target
    
    # helper to compute standard data loss
    @staticmethod
    def data_loss(output_hat, target, alpha=1.0):
        # velocity channels 0:2, pressure 2
        vel_loss = (output_hat[..., 0:2] - target[..., 0:2]).pow(2).mean()
        if target.shape[-1] >= 3:
            p_loss = (output_hat[..., 2] - target[..., 2]).pow(2).mean()
        else:
            p_loss = torch.tensor(0.0, device=output_hat.device, dtype=output_hat.dtype)
        
        print(f"[DATA LOSS] vel_loss={vel_loss.item():.3e}, p_loss={p_loss.item():.3e}", flush=True)
        
        return vel_loss + alpha * p_loss

    # physics-informed loss with ablations
    def compute_physics_loss(
        self,
        mesh_pos,     # [B, T, N, 2]
        edges,        # [B, T, E, 2] (int64; may include both directions + ghost)
        node_type,    # [B, T, N, D_onehot]
        velocity_hat, # [B, T, N, C] predicted states (u,v[,p]) -- denormalized
        **overrides   # any key in self.phys_defaults
    ):
        debug_print = overrides.pop("debug_print", False)
        debug_tag   = overrides.pop("debug_tag",   None)

        cfg = {**self.phys_defaults, **overrides}
        rho, nu, dt = cfg["rho"], cfg["nu"], cfg["dt"]
        lam_div, lam_mom = cfg["lambda_div"], cfg["lambda_mom"]
        lam_bc, lam_spec = cfg["lambda_bc"], cfg["lambda_spec"]

        B, T, N, C = velocity_hat.shape
        device = velocity_hat.device
        eps = 1e-8

        u_pred = velocity_hat[..., 0:2]                  # [B,T,N,2]
        p_pred = velocity_hat[..., 2:3] if C >= 3 else torch.zeros(B, T, N, 1, device=device, dtype=velocity_hat.dtype)

        # evaluate physics on steps t=1..T-1 (newly predicted states)
        steps = range(1, T)

        div_loss = torch.zeros((), device=device)
        mom_loss = torch.zeros((), device=device)
        bc_loss  = torch.zeros((), device=device)
        spec_loss = torch.zeros((), device=device)

        #  per-term counters to average robustly when some slices have no valid edges
        div_count = mom_count = bc_count = spec_count = 0  # 

        for t in steps:
            x = mesh_pos[:, t]          # [B,N,2]
            e = edges[:, t]             # [B,E,2]
            u = u_pred[:, t]            # [B,N,2]
            u_prev = u_pred[:, t-1]
            p = p_pred[:, t]            # [B,N,1]

            # loop per batch to filter edges (valid nodes only) and keep undirected-once
            for b in range(B): 
                # valid (non-ghost) nodes = not DISABLE (one-hot channel 2 is 1 for ghost/disabled)
                valid_nodes_b = (node_type[b, t, :, NODE_DISABLE] != 1)  # [N] bool   
                e_b = e[b]  # [E,2] 
                e_b_f = _filter_edges_undirected_once(e_b, valid_nodes_b)   
                if e_b_f.numel() == 0 or valid_nodes_b.sum() == 0:  # nothing to compute   
                    continue   

                x_b = x[b]        # [N,2]   
                u_b = u[b]        # [N,2]   
                u_prev_b = u_prev[b]  # [N,2]   
                p_b = p[b]        # [N,1]   

                # singleton-batch calls to graph operators   
                x1 = x_b.unsqueeze(0)              # [1,N,2]   
                e1 = e_b_f.unsqueeze(0)            # [1,E',2]  
                u1 = u_b.unsqueeze(0)              # [1,N,2]   
                # divergence, laplacian, grad p, jacobian   
                div_u_b = _graph_divergence(x1, e1, u1)[0]         # [N,1]   
                lap_u_b = _graph_laplacian(x1, e1, u1)[0]          # [N,2]   
                grad_p_b = _graph_grad_scalar(x1, e1, p_b[..., 0].unsqueeze(0))[0]  # [N,2]   
                jac_u_b  = _graph_grad_vector(x1, e1, u1)[0]       # [N,2,2]   
                adv_b = torch.einsum('nik,ni->nk', jac_u_b, u_b)   # (u·∇)u -> [N,2]   
                du_dt_b = (u_b - u_prev_b) / dt                    # [N,2]   

                # masks for averaging on real nodes only   
                vm = valid_nodes_b  # [N]   

                # loss weights
                if lam_div > 0:   
                    div_loss = div_loss + (div_u_b.squeeze(-1)[vm] ** 2).mean()   
                    div_count += 1   
                if lam_mom > 0:   
                    mom_res_b = du_dt_b + adv_b + (grad_p_b / (rho + eps)) - nu * lap_u_b   
                    mom_loss = mom_loss + (mom_res_b[vm] ** 2).mean()   
                    mom_count += 1   
                if lam_bc > 0:   
                    wall = node_type[b, t, :, NODE_WALL] == 1   
                    inlet = node_type[b, t, :, NODE_INPUT] == 1   
                    disable = node_type[b, t, :, NODE_DISABLE] == 1   
                    m = (wall | inlet | disable)   
                    if m.any():   
                        bc_loss = bc_loss + (u_b[m] ** 2).mean()   
                        bc_count += 1   
                if lam_spec > 0:   
                    xb_val = x_b[vm]  # [Nv,2]   
                    ub_val = u_b[vm]  # [Nv,2]   
                    # spectrum on valid nodes only (singleton batch)   
                    spec_loss = spec_loss + _spectrum_loss(xb_val.unsqueeze(0), ub_val.unsqueeze(0),
                                                          self_hat=None, grid=cfg["spec_grid"])   
                    spec_count += 1   

        # Average across evaluated slices (use per-term counters)   
        if lam_div > 0: div_loss = div_loss / max(1, div_count)   
        if lam_mom > 0: mom_loss = mom_loss / max(1, mom_count)   
        if lam_bc  > 0: bc_loss  = bc_loss  / max(1, bc_count)    
        if lam_spec> 0: spec_loss= spec_loss/ max(1, spec_count)  

        total = lam_div * div_loss + lam_mom * mom_loss + lam_bc * bc_loss + lam_spec * spec_loss

        if debug_print:
            tag = f" [{debug_tag}]" if debug_tag is not None else ""  
            print(
                f"[PHYS]{tag} div={div_loss.item():.3e} (λ={lam_div:g}) | "
                f"mom={mom_loss.item():.3e} (λ={lam_mom:g}) | "
                f"bc={bc_loss.item():.3e} (λ={lam_bc:g}) | "
                f"spec={spec_loss.item():.3e} (λ={lam_spec:g}) | "
                f"TOTAL={total.item():.3e}", flush=True
            )

        terms = dict(div=div_loss.detach(), mom=mom_loss.detach(), bc=bc_loss.detach(), spec=spec_loss.detach())
        return total, terms


class AttentionBlock_PreLN(nn.Module):
    def __init__(self, w_size, pos_length, n_heads):
        super(AttentionBlock_PreLN, self).__init__()
        self.ln1 = nn.LayerNorm(w_size)

        embed_dim = w_size + 4 * pos_length

        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=n_heads, batch_first=True)
        self.linear = nn.Linear(embed_dim, w_size)
        self.ln2 = nn.LayerNorm(w_size)
        self.mlp = MLP(input_size=w_size, n_hidden=1, output_size=w_size, hidden_size=w_size, layer_norm=False)

    def forward(self, W, attention_mask, posenc):
        W1 = self.ln1(W)
        W1_posenc = torch.cat([W1, posenc], dim=-1)
        W2 = self.attention(W1_posenc, W1_posenc, W1_posenc, attn_mask=attention_mask)[0]
        W3 = W + self.linear(W2)

        W4 = self.ln2(W3)
        W5 = self.mlp(W4)

        W6 = W3 + W5
        return W6


class GraphPooling(nn.Module):
    def __init__(self, w_size, pos_length):
        super(GraphPooling, self).__init__()
        input_size = 128 + pos_length * 8

        self.rnn_pooling = nn.GRU(input_size=input_size, hidden_size=w_size, batch_first=True)
        self.linear_rnn = MLP(input_size=w_size, output_size=w_size, n_hidden=1, layer_norm=False)

    def forward(self, V, clusters, positional_encoding, cluster_mask):
        pos_by_cluster = torch.gather(positional_encoding, -2, clusters.reshape(clusters.shape[0], -1, 1).repeat(1, 1,
                                                                                                                 positional_encoding.shape[
                                                                                                                     -1]))
        pos_features = pos_by_cluster.reshape(*clusters.shape, -1)

        V_by_cluster = torch.gather(V, -2, clusters.reshape(clusters.shape[0], -1, 1).repeat(1, 1, V.shape[-1]))
        V_by_cluster = V_by_cluster.reshape(*clusters.shape, -1)

        inpt_by_cluster = torch.cat([V_by_cluster, pos_features], dim=-1)

        B, C, N, S = inpt_by_cluster.shape
        output, h = self.rnn_pooling(inpt_by_cluster.reshape(B * C, N, S))
        indices = (cluster_mask.sum(-1).long() - 1).reshape(B * C)
        indices[indices == -1] = output.shape[-2] - 1
        w = torch.gather(output, 1, indices.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, output.shape[-1]))

        w = self.linear_rnn(w)
        W = w.reshape(B, C, -1)

        return W


class GraphRetrieveSimple(nn.Module):
    def __init__(self, w_size, pos_length, state_size):
        pos_size = pos_length * 8
        super(GraphRetrieveSimple, self).__init__()
        node_size = w_size + 128 + pos_size
        self.gnn = GNN(node_size=node_size, output_size=128)
        self.final_mlp = nn.Sequential(
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, state_size)
        )

    def forward(self, W, V, clusters, positional_encoding, edges, E):
        B, N, S = V.shape
        C = W.shape[1]
        K = clusters.shape[-1]

        W = W.unsqueeze(-2).repeat(1, 1, K, 1).view(B, C * K, -1)
        W = W.scatter(-2, clusters.reshape(B, -1, 1).repeat(1, 1, W.shape[-1]), W)
        W = W[:, :N]

        nodes = torch.cat([V, W, positional_encoding], dim=-1)
        nodes, _ = self.gnn(nodes, E, edges)
        final_state = self.final_mlp(nodes)
        return final_state


class Encoder(nn.Module):
    def __init__(self, nb_gn=4, state_size=3, pos_length=7):
        super(Encoder, self).__init__()
        self.encoder_node = MLP(input_size=9 + state_size, output_size=128, n_hidden=1, layer_norm=False)
        self.encoder_edge = MLP(input_size=3, output_size=128, n_hidden=1, layer_norm=False)

        node_size = 128 + pos_length * 8
        self.encoder_gn = nn.ModuleList(
            [GNN(node_size=node_size, edge_size=128, output_size=128, layer_norm=True) for _ in
             range(nb_gn)])

    def forward(self, mesh_pos, edges, states, node_type, pos_enc):
        V = torch.cat([states, node_type], dim=-1)

        senders = torch.gather(mesh_pos, -2, edges[..., 0].unsqueeze(-1).repeat(1, 1, 2))
        receivers = torch.gather(mesh_pos, -2, edges[..., 1].unsqueeze(-1).repeat(1, 1, 2))

        distance = senders - receivers
        norm = torch.sqrt((distance ** 2).sum(-1, keepdims=True))
        E = torch.cat([distance, norm], dim=-1)

        V = self.encoder_node(V)
        E = self.encoder_edge(E)

        for i in range(len(self.encoder_gn)):
            inpt = torch.cat([V, pos_enc], dim=-1)
            v, e = self.encoder_gn[i](inpt, E, edges)
            V = V + v
            E = E + e

        return V, E


class Positional_Encoder(nn.Module):
    def __init__(self, pos_start, pos_length):
        super(Positional_Encoder, self).__init__()
        self.pos_length = pos_length
        self.pos_start = pos_start

    def forward(self, mesh_pos, clusters, cluster_mask):
        B, N, _ = mesh_pos.shape
        _, K, C = clusters.shape

        meshpos_by_cluster = torch.gather(mesh_pos, -2, clusters.reshape(B, -1, 1).repeat(1, 1, 2))
        meshpos_by_cluster = meshpos_by_cluster.reshape(*clusters.shape, -1)

        clusters_centers = meshpos_by_cluster.sum(dim=-2)
        clusters_centers = clusters_centers / (cluster_mask.sum(-1, keepdim=True) + 1e-8)

        distances_to_cluster = clusters_centers.unsqueeze(-2) - meshpos_by_cluster
        pos_embeddings = self.embed(distances_to_cluster)
        S = pos_embeddings.shape[-1]
        pos_embeddings = pos_embeddings.reshape(B, -1, S)
        relative_positions = pos_embeddings.scatter(-2, clusters.reshape(B, -1, 1).repeat(1, 1, S),
                                                    pos_embeddings.view(B, -1, S))
        relative_positions = relative_positions[:, :N]

        nodes_embedding = torch.cat([self.embed(mesh_pos), relative_positions], dim=-1)

        return nodes_embedding, self.embed(clusters_centers)

    def embed(self, pos):
        original_shape = pos.shape
        pos = pos.reshape(-1, original_shape[-1])
        index = torch.arange(self.pos_start, self.pos_start + self.pos_length, device=pos.device)
        index = index.float()
        freq = 2 ** index * torch.pi
        cos_feat = torch.cos(freq.view(1, 1, -1) * pos.unsqueeze(-1))
        sin_feat = torch.sin(freq.view(1, 1, -1) * pos.unsqueeze(-1))
        embedding = torch.cat([cos_feat, sin_feat], dim=-1)
        embedding = embedding.view(*original_shape[:-1], -1)
        return embedding

# graph-operator helpers

def _flatten_batched_index(idx, B, N):
    device = idx.device
    off = torch.arange(B, device=device).view(B, 1) * N
    return (idx + off).reshape(-1)

def _edge_vectors(x, edges):
    send = torch.gather(x, 1, edges[..., 0].unsqueeze(-1).repeat(1, 1, 2))
    recv = torch.gather(x, 1, edges[..., 1].unsqueeze(-1).repeat(1, 1, 2))
    d = recv - send
    len2 = (d ** 2).sum(-1, keepdim=True) + 1e-8
    return d, len2

def _graph_grad_scalar(x, edges, s):
    B, N, _ = x.shape
    E = edges.shape[1]
    d, len2 = _edge_vectors(x, edges)              # [B,E,2], [B,E,1]
    unit = d / torch.sqrt(len2)
    w = 1.0 / len2                                  # [B,E,1]
    s_i = torch.gather(s, 1, edges[..., 0])
    s_j = torch.gather(s, 1, edges[..., 1])
    ds = (s_j - s_i).unsqueeze(-1)                 # [B,E,1]

    contrib_i = w * ds * unit                      # [B,E,2]
    contrib_j = -contrib_i

    # scatter add to nodes
    grad = torch.zeros(B * N, 2, device=x.device, dtype=x.dtype)
    den  = torch.zeros(B * N, 1, device=x.device, dtype=x.dtype)
    idx_i = _flatten_batched_index(edges[..., 0], B, N)
    idx_j = _flatten_batched_index(edges[..., 1], B, N)
    grad.index_add_(0, idx_i, contrib_i.reshape(B * E, 2))
    grad.index_add_(0, idx_j, contrib_j.reshape(B * E, 2))
    den.index_add_(0, idx_i, w.reshape(B * E, 1))
    den.index_add_(0, idx_j, w.reshape(B * E, 1))

    grad = grad / (den + 1e-8)
    return grad.view(B, N, 2)

def _graph_grad_vector(x, edges, u):
    J0 = _graph_grad_scalar(x, edges, u[..., 0])   # ∂u_x/∂x,∂u_x/∂y
    J1 = _graph_grad_scalar(x, edges, u[..., 1])   # ∂u_y/∂x,∂u_y/∂y
    return torch.stack([J0, J1], dim=2)            # [B,N,2,2]

def _graph_divergence(x, edges, u):
    J = _graph_grad_vector(x, edges, u)            # [B,N,2,2]
    div = J[..., 0, 0] + J[..., 1, 1]              # trace
    return div.unsqueeze(-1)

def _graph_laplacian(x, edges, u):
    B, N, _ = x.shape
    E = edges.shape[1]
    d, len2 = _edge_vectors(x, edges)              # for weights only
    w = 1.0 / (len2 + 1e-8)

    u_i = torch.gather(u, 1, edges[..., 0].unsqueeze(-1).repeat(1, 1, 2))
    u_j = torch.gather(u, 1, edges[..., 1].unsqueeze(-1).repeat(1, 1, 2))
    diff = (u_j - u_i) * w                         # [B,E,2]

    lap = torch.zeros(B * N, 2, device=x.device, dtype=x.dtype)
    idx_i = _flatten_batched_index(edges[..., 0], B, N)
    idx_j = _flatten_batched_index(edges[..., 1], B, N)

    # add contributions for i and j (symmetrize)
    lap.index_add_(0, idx_i, diff.reshape(B * E, 2))
    lap.index_add_(0, idx_j, (-diff).reshape(B * E, 2))

    # degree-normalize
    deg = torch.zeros(B * N, 1, device=x.device, dtype=x.dtype)
    deg.index_add_(0, idx_i, w.reshape(B * E, 1))
    deg.index_add_(0, idx_j, w.reshape(B * E, 1))
    lap = lap / (deg + 1e-8)
    return lap.view(B, N, 2)

def _spectrum_loss(x, u, self_hat=None, grid=64):
    B, N, _ = x.shape
    device = x.device
    # normalize coords to [0,1]
    xmin, _ = x.amin(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)
    rng = (x.amax(dim=1, keepdim=True) - xmin).clamp(min=1e-6)
    xn = (x - xmin) / rng
    gx = (xn[..., 0] * (grid - 1)).long().clamp(0, grid - 1)
    gy = (xn[..., 1] * (grid - 1)).long().clamp(0, grid - 1)
    idx = gy * grid + gx                                # [B,N]

    # scatter-average velocities into grid
    V = torch.zeros(B, grid * grid, 2, device=device, dtype=u.dtype)
    C = torch.zeros(B, grid * grid, 1, device=device, dtype=u.dtype)
    for b in range(B):
        V[b].index_add_(0, idx[b], u[b])
        ones = torch.ones_like(idx[b], dtype=u.dtype, device=device).unsqueeze(-1)
        C[b].index_add_(0, idx[b], ones)
    V = V / (C + 1e-8)
    V = V.view(B, grid, grid, 2).permute(0, 3, 1, 2).contiguous()   # [B,2,H,W]

    # power spectrum magnitude
    F = torch.fft.rfftn(V, dim=(-2, -1))
    P = (F.real ** 2 + F.imag ** 2).mean(dim=1)   # [B, H, W_r]
    # build radial bins
    H, W = P.shape[-2], P.shape[-1]
    ky = torch.fft.fftfreq(H, d=1.0).to(device)
    kx = torch.fft.rfftfreq(W * 2 - 2, d=1.0).to(device)  # inverse of rfftn shape
    KY, KX = torch.meshgrid(ky, kx, indexing="ij")
    R = torch.sqrt(KX ** 2 + KY ** 2)                     # [H, W_r]
    nb = H // 2
    bins = torch.linspace(0, R.max() + 1e-6, nb, device=device)
    loss = 0.0
    for b in range(B):
        pb = P[b]
        num = torch.zeros(nb - 1, device=device, dtype=pb.dtype)
        den = torch.zeros_like(num)
        for i in range(nb - 1):
            m = (R >= bins[i]) & (R < bins[i + 1])
            val = pb[m]
            if self_hat is not None:
                Vgt = self_hat[b]  # not used here
            num[i] = val.sum()
            den[i] = m.sum()
        Ek = (num / (den + 1e-8)).clamp(min=1e-12)
        Ek_smooth = torch.nn.functional.avg_pool1d(Ek.view(1, 1, -1), 3, stride=1, padding=1)[0, 0]
        loss = loss + ((torch.log(Ek) - torch.log(Ek_smooth)) ** 2).mean()
    return loss / B

#  keep only valid-node edges and one direction per undirected pair (for physics ops)
def _filter_edges_undirected_once(edges_bt, valid_nodes_mask):
    """
    edges_bt: [E,2] long, valid_nodes_mask: [N] bool
    Returns edges where both endpoints are valid AND i<j (undirected used once).
    """
    if edges_bt.numel() == 0:
        return edges_bt
    i = edges_bt[:, 0]
    j = edges_bt[:, 1]
    valid = valid_nodes_mask[i] & valid_nodes_mask[j]
    e = edges_bt[valid]
    if e.numel() == 0:
        return e
    mask_half = e[:, 0] < e[:, 1]
    return e[mask_half]
