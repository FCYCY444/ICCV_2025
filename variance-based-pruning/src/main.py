import torch
import argparse

from utils import (
    get_data, 
    get_model, 
    set_seed, 
    save, 
    get_optimizer, 
    get_scheduler, 
    get_loss_fn
)
from pruner import score, threshold, indices, prune
from train import train
from evaluate import evaluate

def parse():
    parser = argparse.ArgumentParser(description="Pruning and Fine-tuning Script")

    # Model and Data Arguments
    parser.add_argument("--model", type=str, required=True, help="Model family name e.g., DeiT, ViT, Swin, ConvNeXt")
    parser.add_argument("--pretrained", action="store_true", help="Use a pretrained model from timm")
    parser.add_argument("--model_timm", type=str, default=None, help="timm model name. e.g., deit_tiny_patch16_224")
    parser.add_argument("--model_path", type=str, default=None, help="Path to a local model file.")

    parser.add_argument("--data_path", type=str, default="./data", help="Root folder for the dataset.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Pruning Arguments
    parser.add_argument("--num_batches", type=int, default=0, help="Batches for score estimation (0=all)")
    parser.add_argument("--percentage", type=float, default=None, help="Fraction of neurons to prune [0..1)")
    
    # Fine-tuning Arguments
    parser.add_argument("--num_epochs", type=int, default=10, help="Number of epochs for fine-tuning")

    parser.add_argument("--optimizer", type=str, default="AdamW", help="Optimizer (e.g., AdamW)")
    parser.add_argument("--lr", type=float, default=1.5e-5, help="Learning rate") 
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay for optimizer")

    parser.add_argument("--scheduler", type=str, default="CosineAnnealingLR", help="LR Scheduler")
    parser.add_argument("--min_lr", type=float, default=1e-8, help="Minimum learning rate for scheduler") 
    
    parser.add_argument("--loss", type=str, default="CrossEntropyLoss", help="Loss function (e.g., CrossEntropyLoss)")
    
    # Knowledge Distillation Arguments
    parser.add_argument("--knowledge_distillation", action="store_true", help="Enable knowledge distillation")
    parser.add_argument("--softmax_temp", type=float, default=1.0, help="Softmax temperature for KD")

    # Saving Arguments
    parser.add_argument("--save_path", type=str, default=None, help="Where to save the final pruned model")

    return parser.parse_args()

def main():
    args = parse()
    set_seed(args.seed)

    # 1. Setup Data and Models
    dataloader, test_dataloader = get_data(args)
    
    teacher_model = None
    if args.knowledge_distillation:
        print("Loading teacher model for knowledge distillation.")
        teacher_model = get_model(args).to(args.device)
        teacher_model.eval()

    student_model = get_model(args).to(args.device)

    # 2. Pruning
    print("Scoring model for pruning...")
    scores, means = score(args, student_model, dataloader)
    print("Thresholding scores...")
    thresh = threshold(args, scores)
    print("Identifying indices to prune...")
    pruned_indices = indices(args, scores, thresh)
    print(f"Pruning {args.percentage*100}% of the model...")
    pruned_model = prune(args, student_model, pruned_indices, means)

    evaluate(args, pruned_model, test_dataloader)

    # 3. Setup for Training using getters from utils
    optimizer = get_optimizer(args, pruned_model)
    scheduler = get_scheduler(args, optimizer)
    loss_fn = get_loss_fn(args)
    
    # 4. Fine-Tunine the pruned model
    train(
        args=args, 
        model=pruned_model, 
        teacher=teacher_model, 
        train_loader=dataloader, 
        test_loader=test_dataloader, 
        optimizer=optimizer, 
        scheduler=scheduler, 
        loss_fn=loss_fn
    )

    # 5. Save Final Model
    if args.save_path:
        print(f"Saving final model to {args.save_path}")
        save(pruned_model, args)

if __name__ == "__main__":
    main()
