from typing import Optional, List

import torch
from torch import nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Identity
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot
from torch_geometric.typing import Adj, OptPairTensor, OptTensor, SparseTensor
from torch_geometric.utils import is_torch_sparse_tensor
from torch_geometric.utils.sparse import set_sparse_value


class EnhancedSharedFrequencyCHATConv(MessagePassing):
    """
    Enhanced shared frequency-grouped CHAT convolution layer
    - Adds post_transform support (output fusion)
    - Uses the same fusion method as CHATConv
    Frequency grouping is computed externally and passed in to avoid redundant computation
    """
    _cached_edge_index: Optional[OptPairTensor]
    _cached_adj_t: Optional[SparseTensor]
    _alpha: OptTensor

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int,
        dropout: float = 0.0,
        post_transform: bool = False,
        post_transform_shared: bool = False,
        activation: str = "tanh",
        cached: bool = False,
        add_self_loops: bool = True,
        normalize: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("aggr", "add")
        super().__init__(**kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_groups = num_groups
        self.dropout = dropout
        self.post_transform = post_transform
        self.post_transform_shared = post_transform_shared
        self.activation = activation
        self.cached = cached
        self.add_self_loops = add_self_loops
        self.normalize = normalize

        self._cached_edge_index = None
        self._cached_adj_t = None
        self._alpha = None

        # Simplified attention layers
        self.att_l = Linear(in_channels, num_groups, bias=False)
        self.att_r = Linear(in_channels, num_groups, bias=False)

        # Add output fusion layers, consistent with CHATConv
        if self.post_transform:
            if self.post_transform_shared:
                self.fuse_l = self.fuse_r = Linear(
                    in_channels, out_channels, bias=False
                )
            else:
                self.fuse_l = Linear(in_channels, out_channels, bias=False)
                self.fuse_r = Linear(in_channels, out_channels, bias=False)
        else:
            self.fuse_l = Identity()
            self.fuse_r = Identity()

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self._cached_edge_index = None
        self._cached_adj_t = None
        glorot(self.att_l)
        glorot(self.att_r)
        # Initialize fuse layer parameters
        if self.post_transform:
            if self.post_transform_shared:
                glorot(self.fuse_l)
            else:
                glorot(self.fuse_l)
                glorot(self.fuse_r)

    def forward(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: OptTensor = None,
        return_attention_weights=None,
        x_init=None,
        frequency_masks: List[Tensor] = None,  # Required parameter
    ):
        if frequency_masks is None:
            raise ValueError("frequency_masks must be provided")
        
        # Normalization processing
        if self.normalize:
            if isinstance(edge_index, Tensor):
                assert edge_weight is None
                cache = self._cached_edge_index
                if cache is None:
                    edge_index, edge_weight = gcn_norm(
                        edge_index,
                        None,
                        x.size(self.node_dim),
                        False,
                        self.add_self_loops,
                        self.flow,
                        dtype=x.dtype,
                    )
                    if self.cached:
                        self._cached_edge_index = (edge_index, edge_weight)
                else:
                    edge_index, edge_weight = cache[0], cache[1]

            elif isinstance(edge_index, SparseTensor):
                assert not edge_index.has_value()
                cache = self._cached_adj_t
                if cache is None:
                    edge_index = gcn_norm(
                        edge_index,
                        None,
                        x.size(self.node_dim),
                        False,
                        self.add_self_loops,
                        self.flow,
                        dtype=x.dtype,
                    )
                    if self.cached:
                        self._cached_adj_t = edge_index
                else:
                    edge_index = cache
        else:
            if isinstance(edge_index, Tensor) and not is_torch_sparse_tensor(edge_index):
                assert edge_weight is not None
            elif isinstance(edge_index, SparseTensor):
                assert edge_index.has_value()

        # Compute attention using the provided frequency grouping
        # Use scatter operation to ensure correct gradient propagation
        
        B, C = x.shape
        alpha_l = torch.zeros_like(x)
        alpha_r = torch.zeros_like(x)

        attn_l = self.att_l(x) # [B, num_groups]
        attn_r = self.att_r(x) # [B, num_groups]

        for idx in range(self.num_groups):
            mask = frequency_masks[idx]                      # [C] bool
            G = mask.sum().item()
    
            aL = attn_l[:, idx].view(-1, 1)
            aL = aL.expand(-1, G)   
            aR = attn_r[:, idx].view(-1, 1)                  # [B, G]
            aR = aR.expand(-1, G)

            cols = mask.nonzero(as_tuple=False).squeeze(-1)  # [G]
            cols = cols.unsqueeze(0).expand(B, -1)           # [B, G]

            # Key: use out-of-place scatter (differentiable w.r.t. aL/aR)
            # Ensure aL and aR have the same dtype as x
            aL = aL.to(x.dtype)
            aR = aR.to(x.dtype)
            alpha_l = alpha_l + torch.zeros_like(x).scatter(1, cols, aL)
            alpha_r = alpha_r + torch.zeros_like(x).scatter(1, cols, aR)

        assert alpha_l.size(1) == alpha_r.size(1) == x.size(1)

        # Message propagation
        msg = self.propagate(
            edge_index,
            x=x,
            alpha=(alpha_l, alpha_r),
            edge_weight=edge_weight,
            size=None,
        )

        alpha = self._alpha
        self._alpha = None
        
        # Use the same output fusion method as CHATConv
        out = self.fuse_l(x) + self.fuse_r(msg)
        if x_init is not None:
            out = out + x_init

        if isinstance(return_attention_weights, bool):
            assert alpha is not None
            if isinstance(edge_index, Tensor):
                if is_torch_sparse_tensor(edge_index):
                    adj = set_sparse_value(edge_index, alpha)
                    return out, (adj, alpha)
                else:
                    return out, (edge_index, alpha)
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout="coo")
        else:
            return out

    def message(
        self, x_j: Tensor, alpha_j: Tensor, alpha_i: Tensor, edge_weight: OptTensor
    ) -> Tensor:
        assert edge_weight is not None
        alpha = getattr(F, self.activation)(alpha_j + alpha_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        self._alpha = alpha
        message = x_j * alpha * edge_weight.view(-1, 1)
        return message

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.in_channels}, {self.out_channels}, groups={self.num_groups})"

