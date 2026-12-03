import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

import torch.nn as nn
import torch.optim as optim

import timm

import os
from datetime import datetime

# Metrics & Performance
class RunningAverage():
    def __init__(self):
        self.steps = 0
        self.total = 0

    def update(self, val):
        self.total += val
        self.steps += 1

    def __call__(self):
        return self.total / float(self.steps)

def accuracy(outputs, labels):
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == labels).sum().item()
    return correct / labels.size(0)

# Hepler functions
def save(model, args):
    if args.save_path:
        os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
        torch.save(model, args.save_path)


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Getter functions
def get_data(args):
    train_dir = args.data_path + "/train"
    val_dir = args.data_path + "/val"

    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dataset = ImageFolder(train_dir, transform=train_transforms)
    val_dataset = ImageFolder(val_dir, transform=val_transforms)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True)
    return train_loader, val_loader

def get_model(args):
    if args.model_path:
        model = torch.load(args.model_path, map_location=args.device)
    elif args.model_timm:
        model = timm.create_model(args.model_timm, pretrained=args.pretrained)
    model.eval()
    model.to(args.device)
    return model

def get_optimizer(args, model):
    if args.optimizer.lower() == 'adamw':
        return optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

def get_scheduler(args, optimizer):
    if args.scheduler.lower() == 'cosineannealinglr':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=args.min_lr)
    else:
        raise ValueError(f"Unsupported scheduler: {args.scheduler}")

def get_loss_fn(args):
    if args.loss.lower() == 'crossentropyloss':
        return nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported loss function: {args.loss}")
