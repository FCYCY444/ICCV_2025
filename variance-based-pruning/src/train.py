import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from evaluate import evaluate_epoch, RunningAverage, accuracy

def train_epoch(args, model, teacher, dataloader, optimizer, loss_fn):
    model.train()
    if teacher:
        teacher.eval()
    
    summ = []
    loss_avg = RunningAverage()
    acc_avg = RunningAverage()

    with tqdm(dataloader, desc="Training") as t:
        for train_batch, labels_batch in t:
            train_batch, labels_batch = train_batch.to(args.device), labels_batch.to(args.device)

            output_batch = model(train_batch)

            if args.knowledge_distillation and teacher:
                with torch.no_grad():
                    teacher_output = teacher(train_batch)
                soft_student = F.log_softmax(output_batch / args.softmax_temp, dim=-1)
                soft_teacher = F.softmax(teacher_output / args.softmax_temp, dim=-1)
                loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (args.softmax_temp ** 2)
            else:
                loss = loss_fn(output_batch, labels_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            acc = accuracy(output_batch, labels_batch)
            summ.append({'loss': loss.item(), 'accuracy': acc})
            loss_avg.update(loss.item())
            acc_avg.update(acc)
            t.set_postfix(loss='{:05.3f}'.format(loss_avg()), acc='{:05.3f}'.format(acc_avg()))

    metrics_mean = {k: np.mean([x[k] for x in summ]) for k in summ[0]}
    return metrics_mean

def train(args, model, teacher, train_loader, test_loader, optimizer, scheduler, loss_fn):
    if not args.num_epochs:
        raise ValueError("Number of epochs not provided in args.")

    print(f"Starting training for {args.num_epochs} epoch(s)")

    for epoch in range(args.num_epochs):
        print(f"Epoch {epoch + 1}/{args.num_epochs}")

        train_metrics = train_epoch(args, model, teacher, train_loader, optimizer, loss_fn)
        print("Train metrics: " + " ; ".join(f"{k}: {v:05.3f}" for k, v in train_metrics.items()))

        test_metrics = evaluate_epoch(args, model, test_loader)
        print("Test metrics : " + " ; ".join(f"{k} : {v:05.3f}" for k, v in test_metrics.items()))

        scheduler.step()
