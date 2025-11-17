from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from layers import CHATConv
from layers.enhanced_shared_frequency_chatconv import EnhancedSharedFrequencyCHATConv


class BaseModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        kwargs = defaultdict(lambda: None, kwargs)
        self.in_features = kwargs["in_features"]
        self.hidden_size = kwargs["hidden_size"]
        self.num_layers = kwargs["num_layers"]
        self.out_features = kwargs["out_features"]
        self.dropout = kwargs["dropout"]
        self.initial_dropout = kwargs["initial_dropout"]
        self.conv_layers = nn.ModuleList()
        self.dropout_layer = nn.Dropout(kwargs["dropout"])
        self.activation_func = kwargs["activation_func"]
        # attention layers accept None for "don't return the attention weights"
        if not kwargs["return_attention_weights"]:
            self.return_attention_weights = None
        else:
            self.return_attention_weights = True
        self.post_transform = kwargs["post_transform"]
        self.layer_norm = kwargs["layer_norm"]
        self.post_transform_shared = kwargs["post_transform_shared"]
        self.ca_activation = kwargs["ca_activation"]

    def activate_store_emb(self):
        representation_layer, side = self.representation_signature
        self.x_emb = None

        def store_out(l, inp, out):
            if side == "input":
                reps = inp[0]
            else:
                reps = out
            self.x_emb = reps.view(reps.size(0), -1)

        self.emb_hook_handle = representation_layer.register_forward_hook(store_out)

    def deactivate_store_emb(self):
        del self.x_emb
        self.emb_hook_handle.remove()


class AlternatingEnhancedSharedFrequencyCHATGNN(BaseModel):
    """
    CHAT-GNN model that alternately uses EnhancedSharedFrequencyCHATConv and CHATConv
    - Even layers (0, 2, 4...) use EnhancedSharedFrequencyCHATConv
    - Odd layers (1, 3, 5...) use CHATConv
    - Maintains frequency grouping related functionality
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_linear = nn.Linear(self.in_features, self.hidden_size, bias=True)
        self.output_linear = nn.Linear(self.hidden_size, self.out_features, bias=True)
        
        # Frequency grouping related attributes
        self.num_groups = kwargs["num_groups"]
        self.frequency_decomposition = kwargs.get("frequency_decomposition", "dct")
        
        # Add mask update strategy (default: update every 10 epochs)
        self.frequency_mask_update_interval = 10
        self.current_epoch = 0
        
        # Add computation method selection parameter (automatically set based on dataset size)
        self.sample_nodes = kwargs.get("sample_nodes")
        
        self.frequency_masks = None
        self.masks_computed = False
        
        if self.layer_norm:
            self.layer_norms = nn.ModuleList()
        
        # Alternately use EnhancedSharedFrequencyCHATConv and CHATConv
        for i in range(self.num_layers):
            if i % 2 == 0:  # Even layers use EnhancedSharedFrequencyCHATConv
                self.conv_layers.append(
                    EnhancedSharedFrequencyCHATConv(
                        self.hidden_size,
                        self.hidden_size,
                        num_groups=self.num_groups,
                        dropout=self.dropout,
                        post_transform=self.post_transform,
                        post_transform_shared=self.post_transform_shared,
                        activation=self.ca_activation,
                        add_self_loops=False,
                        cached=True,
                    )
                )
            else:  # Odd layers use CHATConv
                self.conv_layers.append(
                    CHATConv(
                        self.hidden_size,
                        self.hidden_size,
                        dropout=self.dropout,
                        post_transform=self.post_transform,
                        post_transform_shared=self.post_transform_shared,
                        activation=self.ca_activation,
                        add_self_loops=False,
                        cached=True,
                    )
                )
            if self.layer_norm:
                self.layer_norms.append(nn.LayerNorm(self.hidden_size))

    def _compute_frequency_masks(self, x: Tensor):
        """Compute frequency grouping - supports both numpy and torch computation methods"""
        if self.sample_nodes:
            x = x[torch.randperm(x.size(0))[:20000]]
        return self._compute_frequency_masks_torch(x)
    
    def _compute_frequency_masks_torch(self, x: Tensor):
        """Compute frequency grouping - using torch computation (suitable for small datasets)"""
        masks = []
        device = x.device
        
        with torch.no_grad():
            if self.frequency_decomposition == "dct":
                # Use torch to compute DCT
                dct_coeffs = self._apply_dct_matrix_torch(x)
                
                # Compute freq_energy
                freq_energy = torch.mean(dct_coeffs ** 2, dim=0)
            elif self.frequency_decomposition == "fft":
                # Use torch for FFT computation
                x_fft = torch.fft.fft(x, dim=0)
                fft_coeffs = torch.abs(x_fft)
                
                # Compute freq_energy
                freq_energy = torch.mean(fft_coeffs ** 2, dim=0)
            
            # Sort and group
            sorted_indices = torch.argsort(freq_energy, descending=True)
            channels_per_group = self.hidden_size // self.num_groups
            
            for group_idx in range(self.num_groups):
                start_idx = group_idx * channels_per_group
                end_idx = min((group_idx + 1) * channels_per_group, self.hidden_size)
                group_channels = sorted_indices[start_idx:end_idx]
                
                # Create mask
                mask = torch.zeros(self.hidden_size, dtype=torch.bool, device=device)
                mask[group_channels] = True
                masks.append(mask)
                
        return masks
    
    def _apply_dct_matrix_torch(self, x: Tensor):
        """DCT matrix computation - using torch computation (suitable for small datasets)"""
        N = x.size(0)
        device = x.device
        
        # Create DCT transformation matrix
        n_indices = torch.arange(N, dtype=torch.float64, device=device)
        k_indices = torch.arange(N, dtype=torch.float64, device=device)
        
        k_grid, n_grid = torch.meshgrid(k_indices, n_indices, indexing='ij')
        cos_args = torch.tensor(np.pi) * k_grid * (2 * n_grid + 1) / (2 * N)
        dct_basis = torch.cos(cos_args)
        
        # Normalization
        sqrt_N = np.sqrt(N)
        sqrt_2_over_N = np.sqrt(2.0 / N)
        
        dct_basis[0, :] = dct_basis[0, :] / sqrt_N
        dct_basis[1:, :] = dct_basis[1:, :] * sqrt_2_over_N
        
        # Apply DCT transformation
        dct_coeffs = torch.matmul(dct_basis, x.double())
        
        return dct_coeffs

    def set_epoch(self, epoch):
        """Set current epoch for periodic frequency mask updates"""
        self.current_epoch = epoch

    def forward(self, x, edge_index):
        # Input processing
        if self.initial_dropout:
            x = self.dropout_layer(x)
        x = self.input_linear(x)
        x = getattr(F, self.activation_func)(x)
        
        # Apply dropout and save initial value
        x = self.dropout_layer(x)
        x_0 = x

        # Compute frequency grouping before dropout for more stable frequency features
        # Update frequency grouping strategy
        should_update_mask = False
        if not self.masks_computed:
            should_update_mask = True
        elif self.frequency_mask_update_interval > 0:
            # If periodic updates are needed, check if it's time to update
            if self.current_epoch % self.frequency_mask_update_interval == 0:
                should_update_mask = True
        
        if should_update_mask:
            self.frequency_masks = self._compute_frequency_masks(x)
            self.masks_computed = True
        
        # Convolutional layers - alternating processing
        all_att_weights = []
        for i, layer in enumerate(self.conv_layers):
            # Decide whether to pass frequency_masks based on layer type
            if i % 2 == 0:  # EnhancedSharedFrequencyCHATConv layer
                x = layer(
                    x,
                    edge_index,
                    return_attention_weights=self.return_attention_weights,
                    x_init=x_0,
                    frequency_masks=self.frequency_masks,
                )
            else:  # CHATConv layer
                x = layer(
                    x,
                    edge_index,
                    return_attention_weights=self.return_attention_weights,
                    x_init=x_0,
                )
            if self.return_attention_weights:
                x, (_, att_weights) = x
                all_att_weights.append(att_weights)

            # Add layer_norm support
            if self.layer_norm:
                x = self.layer_norms[i](x)

        # Output
        x = self.output_linear(x)
        
        if self.return_attention_weights:
            return x, all_att_weights
        return x

    @property
    def representation_signature(self):
        return self.output_linear, "input"


MODEL_TO_CLS = {
    "alternating_enhanced_shared_freq_chatgnn": AlternatingEnhancedSharedFrequencyCHATGNN,
}
