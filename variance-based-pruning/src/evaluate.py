import torch
import numpy as np

from tqdm import tqdm

from utils import RunningAverage, accuracy

def evaluate_epoch(args, model, dataloader):
    model.eval()
    summ = []
    acc_avg = RunningAverage()

    with torch.no_grad():
        with tqdm(dataloader, desc="Evaluating") as t:
            for val_batch, labels_batch in t:
                val_batch, labels_batch = val_batch.to(args.device), labels_batch.to(args.device)
                output_batch = model(val_batch)

                acc = accuracy(output_batch, labels_batch)
                summ.append({'accuracy': acc})
                acc_avg.update(acc)
                t.set_postfix(acc='{:05.3f}'.format(acc_avg()))
    
    metrics_mean = {k: np.mean([x[k] for x in summ]) for k in summ[0]}
    return metrics_mean

def evaluate(args, model, dataloader):

    print(f"Starting evaluation")

    test_metrics = evaluate_epoch(args, model, dataloader)
    print("Test metrics : " + " ; ".join(f"{k} : {v:05.3f}" for k, v in test_metrics.items()))
