# FrequencyCHATGNN

An implementation of a Graph Neural Network model that combines multi-frequency channel grouping-based attention strategy and intra-node contrastive learning into CHATGNN.

Tested on:
- Ubuntu 22.04 LTS
- Python 3.10
- NVidia RTX 3090
- PyTorch 2.0.1

### Installation

1. **Activate the conda environment:**
   ```bash
   conda create -n chatgnn python=3.10
   conda activate chatgnn
   ```

2. **Install PyTorch (required before other dependencies):**
   
   Choose the appropriate command based on your CUDA version:
   
    ### CUDA 11.7
    pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2
    ### CUDA 11.8
    pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

3. **Install PyTorch Geometric and its dependencies:**
   
   **IMPORTANT:** PyG dependencies must match your PyTorch and CUDA version!
   
   First, check your PyTorch and CUDA version:
   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
   ```
   
   Then install PyG dependencies matching your configuration. Replace `<PYTORCH_VERSION>` with your PyTorch version (e.g., `2.0.0`) and `<CUDA_VERSION>` with your CUDA version (e.g., `cu118`, `cpu`):

   ```
   PyTorch 2.0.*: ${TORCH}=2.0.0 and ${CUDA}=cpu|cu117|cu118
   ```
   
   ```bash
   pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-<PYTORCH_VERSION>+<CUDA_VERSION>.html
   ```
   
   After installing the dependencies, install PyTorch Geometric:
   ```bash
   pip install torch-geometric
   ```

4. **Install other Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Verify Installation

To verify that all dependencies are correctly installed:
```bash
python -c "import torch; import torch_geometric; import numpy; import sklearn; import networkx; import matplotlib; import wandb; print('All dependencies installed successfully!')"
```

## Project Structure

```
FrequencyCHATGNN/
├── data/                  # Dataset storage directory (will be downloaded automatically)
├── layers/                # Custom convolution layers
│   ├── __init__.py
│   ├── chatconv.py                        # Standard CHATConv layer
│   └── enhanced_shared_frequency_chatconv.py  # Enhanced frequency-grouped layer
├── model.py              # Model definitions
├── train.py              # Training script
├── eval.py               # Evaluation utilities
├── data.py               # Dataset loading utilities
├── util.py               # Utility functions
├── logger.py             # Logging configuration
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Supported Datasets

The project supports the following datasets:

**Citation Networks:**
- `cora`
- `citeseer`
- `pubmed`

**WebKB Networks:**
- `cornell`
- `texas`
- `wisconsin`

**Wikipedia Networks:**
- `chameleon`
- `squirrel`

**Other:**
- `actor`
- `roman-empire`
- `amazon-ratings`
- `minesweeper`
- `tolokers`
- `questions`

## Usage

### Citation Networks

**Cora:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=cora --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Citeseer:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=citeseer --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Pubmed:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=pubmed --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

### WebKB Networks

**Cornell:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=cornell --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Texas:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=texas --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Wisconsin:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=wisconsin --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

### Wikipedia Networks

**Chameleon:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=chameleon --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Squirrel:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=squirrel --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

### Other Datasets

**Actor:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=actor --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Roman-Empire:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=roman-empire --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Amazon-Ratings:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=amazon-ratings --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Minesweeper:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=minesweeper --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Tolokers:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=tolokers --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Questions:**
```bash
python train.py --ca_activation=tanh --contrastive_temperature=0.2 --contrastive_weight=0.1 --dataset=questions --dropout=0.5 --enable_contrastive_loss=True --frequency_decomposition=dct --hard_negative_mining=True --hidden_size=32 --initial_dropout=True --layer_norm=False --loglevel=error --lr=0.01 --model=alternating_enhanced_shared_freq_chatgnn --n_runs=10 --num_groups=8 --num_layers=5 --post_transform=False --save_model=True --top_k_negatives=250 --wandb_project=alternating-enhanced-shared-freq --weight_decay=0.0005
```

**Note:** You can adjust the hyperparameters (e.g., `--hidden_size`, `--num_layers`, `--num_groups`, `--lr`, `--weight_decay`, `--contrastive_weight`) based on your specific needs and dataset characteristics.


