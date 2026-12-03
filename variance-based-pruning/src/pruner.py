import torch
from tqdm import tqdm

class Welford:
    def __init__(self, device, hidden_dim: int):
        self.count = 0
        self.mean = torch.zeros(hidden_dim, dtype=torch.float64, device=device)
        self.M2 = torch.zeros(hidden_dim, dtype=torch.float64, device=device)

    def update(self, batch: torch.Tensor):
        batch = batch.to(dtype=torch.float64)  
        batch_count = batch.size(0)  
        batch_mean = torch.mean(batch, dim=0)  

        total_count = self.count + batch_count

        delta = batch_mean - self.mean
        self.mean += delta * (batch_count / total_count)

        batch_var = batch.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        self.M2 += batch_var * batch_count + (delta ** 2) * self.count * batch_count / total_count

        self.count = total_count

    def finalize(self):
        if self.count < 2:
            return self.mean.float(), torch.zeros_like(self.mean).float(), torch.zeros_like(self.mean).float()
        variance = self.M2 / (self.count - 1)
        return self.mean.float(), variance.float()


def score(args, model, dataloader):
    stats = {}
    hooks = []

    def get_hook(layer_id):
        def hook(module, input, output):
            if 'convnext' in args.model.lower():
                batch_size, height, width, channels = output.size()
                output = output.view(batch_size, -1, channels)

            batch_size, num_tokens, hidden_dim = output.size()
            flattened = output.view(-1, hidden_dim)
            stats[layer_id].update(flattened)
        return hook

    stages = []
    if 'deit' in args.model.lower() or 'vit' in args.model.lower():
        stages = [model]
    elif 'swin' in args.model.lower():
        stages = model.layers
    elif 'convnext' in args.model.lower():
        stages = model.stages

    for i, stage in enumerate(stages):
        for mlp in range(len(stage.blocks)):
            layer = "hidden"
            layer_id = str(i) + '.' + str(mlp) + '.' + layer

            hidden_dim = stage.blocks[mlp].mlp.fc1.out_features
            stats[layer_id] = Welford(args.device, hidden_dim)

            hooks.append(stage.blocks[mlp].mlp.act.register_forward_hook(get_hook(layer_id)))

    model.to(args.device)
    model.eval()

    with torch.no_grad():
        for batch_idx, (input_batch, _) in enumerate(
            tqdm(dataloader, desc="Collecting activation statistics",
                 total=args.num_batches if args.num_batches > 0 else None)
        ):
            if 0 < args.num_batches <= batch_idx:
                break
            input_batch = input_batch.to(args.device)
            model(input_batch)

    for h in hooks:
        h.remove()

    variances = {}
    means = {}
    for k, w in stats.items():
        mean, var = w.finalize()
        variances[k] = var
        means[k] = mean
    return variances, means


def threshold(args, scores_dict):
    all_scores = torch.cat([v.to("cpu") for v in scores_dict.values()])
    t = torch.quantile(all_scores, args.percentage)
    return t.item()


def indices(args, scores_dict, t):
    pruned = {}
    for k, v in scores_dict.items():
        mask = v <= t
        pruned[k] = torch.nonzero(mask, as_tuple=False).view(-1).tolist()
    return pruned


def prune(args, model, pruned, means):
    stages = []
    if 'deit' in args.model.lower() or 'vit' in args.model.lower():
        stages = [model]
    elif 'swin' in args.model.lower():
        stages = model.layers
    elif 'convnext' in args.model.lower():
        stages = model.stages

    total = 0
    for layer_id, indices in pruned.items():
        if not indices:
            continue

        s_str, b_str, _ = layer_id.split(".")
        s, b = int(s_str), int(b_str)

        blk = stages[0].blocks[b] if ('deit' in args.model.lower() or 'vit' in args.model.lower()) else stages[s].blocks[b]
        mlp = blk.mlp
        fc1 = mlp.fc1
        fc2 = mlp.fc2

        W1 = fc1.weight.data   
        b1 = fc1.bias.data     
        W2 = fc2.weight.data   
        b2 = fc2.bias.data    

        mean = means[layer_id][indices] 
        W2a = W2[:, indices]  

        delta_b = W2a @ mean.to(args.device) 
        b2 += delta_b

        mask_W1 = torch.ones(W1.size(0), dtype=torch.bool, device=args.device)
        mask_W2 = torch.ones(W2.size(1), dtype=torch.bool, device=args.device)
        mask_W1[indices] = False
        mask_W2[indices] = False

        W1 = W1[mask_W1] 
        b1 = b1[mask_W1]  
        W2 = W2[:, mask_W2]  

        fc1.weight.data = W1
        fc1.bias.data = b1
        fc1.out_features = W1.size(0)

        fc2.weight.data = W2
        fc2.bias.data = b2
        fc2.in_features = W2.size(1)

        total += len(indices)

    return model