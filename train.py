import argparse
import json
import os
from copy import deepcopy
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import wandb

from data import DATASET_TO_CLS, DATASET_TO_METRIC, get_dataset
from eval import evaluate
from logger import logger
from model import MODEL_TO_CLS
from util import get_device, num_parameters, set_seed

device = get_device()


def str2bool(v):
    """Convert string to boolean for argparse compatibility with wandb"""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def contrastive_loss(embeddings, labels, temperature=0.1, hard_negative_mining=False, top_k_negatives=None, sample_nodes=False):
    """
    Compute contrastive loss based on node labels using vectorized operations.
    
    Args:
        embeddings: Node embeddings tensor of shape (num_nodes, hidden_dim)
        labels: Node labels tensor of shape (num_nodes,)
        temperature: Temperature parameter for scaling similarities
        hard_negative_mining: If True, use only the hardest (most similar) negatives
        top_k_negatives: Number of hard negatives to use per node (None means use all)
    
    Returns:
        Contrastive loss value
    """
    if sample_nodes:
        embeddings = embeddings[torch.randperm(embeddings.size(0))[:20000]]
        labels = labels[torch.randperm(labels.size(0))[:20000]]
    
    # Normalize embeddings
    embeddings = F.normalize(embeddings, p=2, dim=1)
    
    # Compute pairwise similarities
    similarity_matrix = torch.mm(embeddings, embeddings.t()) / temperature
    
    # Create masks for positive and negative pairs
    labels_expanded = labels.unsqueeze(1)
    positive_mask = (labels_expanded == labels_expanded.t()).float()
    
    # Remove diagonal (self-similarity) from both positive and negative masks
    positive_mask.fill_diagonal_(0)
    negative_mask = (1 - positive_mask)
    negative_mask.fill_diagonal_(0)  # Also remove self from negative samples
    
    # Compute positive and negative similarities
    positive_similarities = similarity_matrix * positive_mask
    negative_similarities = similarity_matrix * negative_mask
    
    # Hard negative mining: select only the hardest negatives (vectorized version)
    if hard_negative_mining and top_k_negatives is not None and top_k_negatives > 0:
        # Keep places where negative similarity is set to -inf unchanged, retain places with negative samples
        masked_similarities = negative_similarities.clone()
        masked_similarities[negative_mask == 0] = -torch.inf
        
        # Sort each row and get top_k
        _, sorted_indices = masked_similarities.sort(dim=1, descending=True)
        
        # Select top-k column indices
        top_k_col_indices = sorted_indices[:, :top_k_negatives]
        
        # Create one-hot encoding matrix
        top_k_mask = torch.zeros_like(negative_mask)
        top_k_mask.scatter_(1, top_k_col_indices, 1.0)
        
        # Only retain places that originally had negative samples
        top_k_mask = top_k_mask * negative_mask
        negative_mask = top_k_mask
        negative_similarities = similarity_matrix * negative_mask
    
    # Vectorized InfoNCE loss computation
    # For each node, compute exp(pos_sim) and exp(neg_sim) sums
    # We need to exclude zeros (which represent no positive/negative pairs)
    
    # Create masks for non-zero similarities
    pos_nonzero_mask = positive_similarities != 0
    neg_nonzero_mask = negative_similarities != 0
    
    # Compute exp sums only for non-zero similarities
    pos_exp_sum = torch.zeros_like(positive_similarities)
    neg_exp_sum = torch.zeros_like(negative_similarities)
    
    pos_exp_sum[pos_nonzero_mask] = torch.exp(positive_similarities[pos_nonzero_mask])
    neg_exp_sum[neg_nonzero_mask] = torch.exp(negative_similarities[neg_nonzero_mask])
    
    # Sum over each row (for each node)
    pos_exp_sum = pos_exp_sum.sum(dim=1)
    neg_exp_sum = neg_exp_sum.sum(dim=1)
    
    # Handle cases where there are no positive or negative pairs
    # Only compute loss for nodes that have both positive and negative pairs
    valid_mask = (pos_exp_sum > 0) & (neg_exp_sum > 0)
    
    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
    
    # Compute InfoNCE loss for valid nodes
    pos_exp_valid = pos_exp_sum[valid_mask]
    neg_exp_valid = neg_exp_sum[valid_mask]
    
    # InfoNCE loss: -log(pos_exp / (pos_exp + neg_exp))
    loss = -torch.log(pos_exp_valid / (pos_exp_valid + neg_exp_valid))
    
    return loss.mean()


def get_optimizer(model, lr, weight_decay):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    return optimizer


def get_model(model_name, args):
    return MODEL_TO_CLS[model_name](**args)


def train(
    model,
    dataset,
    optimizer,
    loss_func,
    epochs,
    eval_metric,
    early_stopping_rounds,
    early_stopping_start,
    split=0,
    enable_contrastive_loss=False,
    contrastive_weight=0.1,
    contrastive_temperature=0.1,
    use_wandb=False,
    hard_negative_mining=False,
    top_k_negatives=None,
):
    best_train_eval = 0
    best_val_eval = 0
    best_train_loss = 1e10
    best_state = model.state_dict()
    early_stop_count = 0
    best_epoch = 0

    stats = {
        "train_loss": [],
        "train_eval": [],
        "test_loss": [],
        "test_eval": [],
        "val_loss": [],
        "val_eval": [],
    }
    
    # Add statistics for contrastive loss
    if enable_contrastive_loss:
        stats["main_loss"] = []
        stats["contrastive_loss"] = []
    
    graph = dataset[0]
    x = graph.x
    y = graph.y
    if dataset.num_classes == 2:
        y = y.to(torch.float32)
    edge_index = graph.edge_index
    if graph.train_mask.ndim > 1:
        train_mask = graph.train_mask[:, split]
    else:
        train_mask = graph.train_mask

    num_nodes = x.size(0)
    if num_nodes > 30000:
        sample_nodes = True
    else:
        sample_nodes = False

    progress_bar = tqdm(range(epochs))
    for e in progress_bar:
        # Set current epoch (for supporting dynamic frequency mask updates)
        if hasattr(model, 'set_epoch'):
            model.set_epoch(e)
        
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(str(device).split(":")[0]):
            # Get embeddings first if contrastive loss is enabled
            if enable_contrastive_loss:
                model.activate_store_emb()
            
            pred = model(x, edge_index)
            if dataset.num_classes == 2:
                pred = pred.squeeze()
            
            # Compute main classification loss
            main_loss = loss_func(pred[train_mask], y[train_mask])
            loss = main_loss
            
            # Add contrastive loss if enabled
            contrastive_loss_value = None
            if enable_contrastive_loss:
                embeddings = model.x_emb  # Get embeddings from hook
                model.deactivate_store_emb()
                
                # Compute contrastive loss on training nodes only
                contrastive_loss_value = contrastive_loss(
                    embeddings[train_mask], 
                    y[train_mask], 
                    temperature=contrastive_temperature,
                    hard_negative_mining=hard_negative_mining,
                    top_k_negatives=top_k_negatives,
                    sample_nodes=sample_nodes
                )
                loss = main_loss + contrastive_weight * contrastive_loss_value
                
        loss.backward()

        optimizer.step()

        eval_dict = evaluate(
            model,
            dataset,
            split,
            loss_func,
            eval_metric=eval_metric,
        )

        stats["train_loss"].append(eval_dict["train_loss"])
        stats["train_eval"].append(eval_dict["train_eval"])
        stats["test_loss"].append(eval_dict["test_loss"])
        stats["test_eval"].append(eval_dict["test_eval"])
        stats["val_loss"].append(eval_dict["val_loss"])
        stats["val_eval"].append(eval_dict["val_eval"])
        
        # Record contrastive loss statistics
        if enable_contrastive_loss:
            stats["main_loss"].append(main_loss.item())
            if contrastive_loss_value is not None:
                stats["contrastive_loss"].append(contrastive_loss_value.item())

        train_eval = eval_dict["train_eval"]
        val_eval = eval_dict["val_eval"]
        
        # Log to wandb if enabled
        if use_wandb:
            log_dict = {
                "epoch": e,
                "train_loss": eval_dict["train_loss"],
                "train_eval": train_eval,
                "val_loss": eval_dict["val_loss"],
                "val_eval": val_eval,
                "test_loss": eval_dict["test_loss"],
                "test_eval": eval_dict["test_eval"],
            }
            
            # Add contrastive loss logging
            if enable_contrastive_loss:
                log_dict["main_loss"] = main_loss.item()
                if contrastive_loss_value is not None:
                    log_dict["contrastive_loss"] = contrastive_loss_value.item()
                    log_dict["total_loss"] = loss.item()
            
            wandb.log(log_dict)

        if best_val_eval < val_eval:
            best_val_eval = val_eval
            best_state = deepcopy(model.state_dict())
            early_stop_count = 0
            best_epoch = e
        else:
            if e >= early_stopping_start:
                early_stop_count += 1
            if early_stop_count >= early_stopping_rounds:
                break

        if best_train_eval < train_eval:
            best_train_eval = train_eval

        if best_train_loss > loss:
            best_train_loss = loss.item()

        model.train()

        if (e + 1) % 50 == 0:
            progress_bar.set_postfix(
                {
                    "best_epoch": best_epoch,
                    "train_loss": loss.item(),
                    "best_loss": best_train_loss,
                    "train_eval": train_eval,
                    "best_train_eval": best_train_eval,
                    "val_eval": val_eval,
                    "best_val_eval": best_val_eval,
                }
            )
    sec_per_epoch = (progress_bar.last_print_t - progress_bar.start_t) / e
    stats["sec_per_epoch"] = round(sec_per_epoch, 2)
    model.load_state_dict(best_state)
    return model, stats


def run_experiment(args, dataset):
    train_evals = []
    val_evals = []
    test_evals = []
    if dataset._data.train_mask.ndim > 1:
        num_splits = dataset._data.train_mask.shape[-1]
    else:
        num_splits = 1

    num_nodes = dataset._data.num_nodes
    
    if args.dataset == 'questions':
        sample_nodes = True
    else:
        sample_nodes = False
    
    logger.critical(f"Dataset size: {num_nodes} nodes")
    logger.critical(f"Sampling nodes: {sample_nodes}")

    model_args = {
        "in_features": dataset.num_features,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "out_features": 1 if dataset.num_classes == 2 else dataset.num_classes,
        "dropout": args.dropout,
        "initial_dropout": args.initial_dropout,
        "activation_func": args.activation,
        "return_attention_weights": args.return_attention_weights,
        "post_transform": args.post_transform,
        "layer_norm": args.layer_norm,
        "post_transform_shared": args.post_transform_shared,
        "ca_activation": args.ca_activation,
    }
    model_args["num_groups"] = args.num_groups
    model_args["frequency_decomposition"] = args.frequency_decomposition
    model_args["sample_nodes"] = sample_nodes
    model_name = args.model

    for i in range(args.n_runs):
        split = i % num_splits

        model = get_model(model_name, model_args)
        model = model.to(device)
        if i == 0:
            logger.info(model)
            logger.info(f"Num. parameters: {num_parameters(model)}")
        optimizer = get_optimizer(
            model, args.lr, args.weight_decay
        )
        if model_args["out_features"] == 1:
            loss_func = torch.nn.BCEWithLogitsLoss()
        else:
            loss_func = torch.nn.CrossEntropyLoss()

        # Check if wandb is initialized
        use_wandb = wandb.run is not None
        
        model, stats = train(
            model,
            dataset,
            optimizer,
            loss_func,
            epochs=args.epochs,
            eval_metric=DATASET_TO_METRIC[args.dataset],
            early_stopping_rounds=args.early_stopping_rounds,
            early_stopping_start=args.early_stopping_start,
            split=split,
            enable_contrastive_loss=args.enable_contrastive_loss,
            contrastive_weight=args.contrastive_weight,
            contrastive_temperature=args.contrastive_temperature,
            use_wandb=use_wandb,
            hard_negative_mining=args.hard_negative_mining,
            top_k_negatives=args.top_k_negatives,
        )

        eval_dict = evaluate(
            model, dataset, split, eval_metric=DATASET_TO_METRIC[args.dataset]
        )
        train_eval = eval_dict["train_eval"]
        test_eval = eval_dict["test_eval"]
        val_eval = eval_dict["val_eval"]
        train_evals.append(train_eval)
        val_evals.append(val_eval)
        test_evals.append(test_eval)
        logger.info(
            f"""Best model evaluation:
                    (Run {i+1}/{args.n_runs})
                    Train: {np.round(train_eval * 100, 1)}
                    Validation: {np.round(val_eval * 100, 1)}
                    Test: {np.round(test_eval* 100, 1)}"""
        )

    train_mean = np.round(np.mean(train_evals) * 100, 1)
    train_std = np.round(np.std(train_evals) * 100, 1)
    val_mean = np.round(np.mean(val_evals) * 100, 1)
    val_std = np.round(np.std(val_evals) * 100, 1)
    test_mean = np.round(np.mean(test_evals) * 100, 1)
    test_std = np.round(np.std(test_evals) * 100, 1)
    logger.info(
        """Test mean: {} Test std: {}""".format(
            test_mean,
            test_std,
        )
    )
    
    # Log final results to wandb if enabled
    if wandb.run is not None:
        wandb.log({
            "train_mean": train_mean,
            "train_std": train_std,
            "val_mean": val_mean,
            "val_std": val_std,
            "test_mean": test_mean,
            "test_std": test_std,
        })

    if args.output_name:
        eval_dict = evaluate(
            model,
            dataset,
            split=0,
            loss_func=loss_func,
            calc_mad_gap=args.calc_mad_gap,
            calc_dirichlet_energy=args.calc_dirichlet,
            eval_metric=DATASET_TO_METRIC[args.dataset],
        )

        stats["eval"] = {
            "model": args.model,
            "dataset": args.dataset,
            "model_args": model_args,
            "train_args": vars(args),
            "split": split,
            "train_mean": train_mean,
            "train_std": train_std,
            "test_mean": test_mean,
            "test_std": test_std,
            "val_mean": val_mean,
            "val_std": val_std,
            "sec_per_epoch": stats["sec_per_epoch"],
            **eval_dict,
        }
    else:
        stats = {}

    return model, stats


def report_train_stats(stats, path):
    epochs = len(stats["train_loss"])
    plt.figure(figsize=(10, 10))
    plt.plot(np.arange(epochs), stats["train_loss"], label="Train")
    plt.plot(np.arange(epochs), stats["test_loss"], label="Test")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.savefig(os.path.join(path, "loss_per_epoch.png"))

    plt.figure(figsize=(10, 10))
    plt.plot(np.arange(epochs), stats["train_eval"], label="Train")
    plt.plot(np.arange(epochs), stats["test_eval"], label="Test")
    plt.xlabel("Epoch")
    plt.ylabel("Eval")
    plt.legend(loc="upper right")
    plt.savefig(os.path.join(path, "eval_per_epoch.png"))

    json.dump(
        stats["eval"],
        open(os.path.join(path, "eval.json"), "w"),
        indent=4,
        separators=(",", ": "),
    )


def save_node_rep(model, dataset, file_path):
    graph = dataset[0]
    x = graph.x
    edge_index = graph.edge_index
    model.eval()

    reps = {}

    def store_reps(self, input, output, layer_id):
        reps[layer_id] = output.cpu().numpy()

    for i, l in enumerate(model.conv_layers):
        l.register_forward_hook(partial(store_reps, layer_id=f"layer_{i}"))

    with torch.no_grad():
        model(x, edge_index)

    torch.save(reps, file_path)


def save_model(model, file_path):
    torch.save(model.state_dict(), file_path)


def load_model(model_name, model_args, file_path):
    model = get_model(model_name, model_args)
    model.load_state_dict(torch.load(file_path))
    model.eval()
    return model


def parse_arguments(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=str, default="cora", choices=DATASET_TO_CLS.keys(), help=""
    )
    parser.add_argument(
        "--model", type=str, default="alternating_enhanced_shared_freq_chatgnn", choices=MODEL_TO_CLS.keys(), help=""
    )
    parser.add_argument("--save-model", "--save_model", type=str2bool, nargs='?', const=True, default=False, dest="save_model", help="")
    parser.add_argument("--save-node-rep", "--save_node_rep", type=str2bool, nargs='?', const=True, default=False, dest="save_node_rep", help="")
    parser.add_argument("--hidden-size", "--hidden_size", type=int, default=16, dest="hidden_size", help="")
    parser.add_argument("--lr", type=float, default=0.01, help="")
    parser.add_argument("--dropout", type=float, default=0.5, help="")
    parser.add_argument("--initial-dropout", "--initial_dropout", type=str2bool, nargs='?', const=True, default=False, dest="initial_dropout", help="")
    parser.add_argument("--epochs", type=int, default=5000, help="")
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=5e-4, dest="weight_decay", help="")
    parser.add_argument("--num-layers", "--num_layers", type=int, default=2, dest="num_layers", help="")
    parser.add_argument("--n-runs", "--n_runs", type=int, default=1, dest="n_runs", help="")
    parser.add_argument("--n-heads", type=int, default=8, help="")
    parser.add_argument("--multi-out-heads", action="store_true", help="")
    parser.add_argument("--return-attention-weights", action="store_true", help="")
    parser.add_argument("--activation", type=str, default="relu", help="")
    parser.add_argument("--aggr", type=str, default="mean", help="")
    parser.add_argument("--calc-mad-gap", action="store_true", help="")
    parser.add_argument("--calc-dirichlet", action="store_true", help="")
    parser.add_argument("--output-name", "--output_name", type=str, dest="output_name", help="")
    parser.add_argument(
        "--loglevel", type=str, default="info", choices=["info", "error"], dest="loglevel", help=""
    )
    parser.add_argument("--early-stopping-rounds", type=int, default=500, help="")
    parser.add_argument("--early-stopping-start", type=int, default=200, help="")
    parser.add_argument("--device", type=str)

    # CHATConv params
    parser.add_argument("--post-transform", "--post_transform", type=str2bool, nargs='?', const=True, default=False, dest="post_transform", help="")
    parser.add_argument("--layer-norm", "--layer_norm", type=str2bool, nargs='?', const=True, default=False, dest="layer_norm", help="")
    parser.add_argument("--post-transform-shared", "--post_transform_shared", type=str2bool, nargs='?', const=True, default=False, dest="post_transform_shared", help="")
    parser.add_argument(
        "--ca-activation",
        "--ca_activation",
        type=str,
        default="tanh",
        choices=["tanh", "sigmoid"],
        help="",
    )

    # optional seed
    parser.add_argument("--seed", type=int, help="")
    
    # wandb parameters
    parser.add_argument("--use-wandb", "--use_wandb", type=str2bool, nargs='?', const=True, default=True, dest="use_wandb", help="Enable wandb logging")
    parser.add_argument("--wandb-project", "--wandb_project", type=str, default="chat-gnn-sweep", dest="wandb_project", help="Wandb project name")
    parser.add_argument("--wandb-entity", "--wandb_entity", type=str, dest="wandb_entity", help="Wandb entity (username or team)")
    parser.add_argument("--wandb-name", "--wandb_name", type=str, dest="wandb_name", help="Wandb run name")
    
    # AlternatingEnhancedSharedFrequencyCHATGNN parameters
    parser.add_argument("--num-groups", "--num_groups", type=int, default=4, dest="num_groups", help="Number of frequency groups")
    parser.add_argument("--frequency-decomposition", "--frequency_decomposition", type=str, default="dct", 
                       dest="frequency_decomposition", choices=["dct", "fft"], help="Frequency decomposition method")
    
    # contrastive loss parameters
    parser.add_argument("--enable-contrastive-loss", "--enable_contrastive_loss", type=str2bool, nargs='?', const=True, default=False, dest="enable_contrastive_loss", help="Enable contrastive loss")
    parser.add_argument("--contrastive-weight", "--contrastive_weight", type=float, default=0.1, dest="contrastive_weight", help="Weight of contrastive loss")
    parser.add_argument("--contrastive-temperature", "--contrastive_temperature", type=float, default=0.1, dest="contrastive_temperature", help="Temperature for contrastive loss")
    parser.add_argument("--hard-negative-mining", "--hard_negative_mining", type=str2bool, nargs='?', const=True, default=False, dest="hard_negative_mining", help="Enable hard negative mining in contrastive loss")
    parser.add_argument("--top-k-negatives", "--top_k_negatives", type=int, default=10, dest="top_k_negatives", help="Number of hard negatives to use per node")

    return parser.parse_args(args)


def main(args):
    if args.device:
        global device
        device = torch.device(args.device)

    logger.setLevel(args.loglevel.upper())
    
    # Initialize wandb if enabled
    if args.use_wandb or wandb.run is not None:
        # If wandb.run exists, it means we're in a sweep agent
        if wandb.run is None:
            # Manual run, initialize wandb
            wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity if hasattr(args, 'wandb_entity') and args.wandb_entity else None,
                name=args.wandb_name if hasattr(args, 'wandb_name') and args.wandb_name else None,
                config=vars(args),
            )
        else:
            # Sweep agent, update config from wandb
            # wandb uses underscores, argparse uses underscores in attribute names
            config = wandb.config
            for key, value in config.items():
                # wandb config keys already use underscores
                # Just set the attribute directly
                if hasattr(args, key):
                    setattr(args, key, value)
                else:
                    # Try converting dashes to underscores (shouldn't happen with wandb but just in case)
                    arg_key = key.replace('-', '_')
                    if hasattr(args, arg_key):
                        setattr(args, arg_key, value)

    dataset = get_dataset(
        args.dataset,
        device=device,
        undirected=True,
        one_hot=False,
    )

    logger.info(
        f"""
        Dataset: {args.dataset}
        Nodes: {dataset._data.num_nodes}
        Edges: {dataset._data.num_edges}
        Features: {dataset.num_features}
        Classes: {dataset.num_classes}
        """
    )

    model, stats = run_experiment(args, dataset)

    if args.output_name:
        os.makedirs(os.path.join("output", args.output_name), exist_ok=True)
        if args.save_node_rep:
            save_node_rep(
                model, dataset, os.path.join("output", args.output_name, "node_rep.pt")
            )
        report_train_stats(stats, os.path.join("output", args.output_name))
        if args.save_model:
            save_model(model, os.path.join("output", args.output_name, "model.pt"))

        return stats["eval"]
    
    # Finish wandb run if it was initialized
    if wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    args = parse_arguments()
    if args.seed:
        set_seed(args.seed)
    main(args)
