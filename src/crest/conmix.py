import torch

from .training_utils import nt_xent
# Removed the gatherFeatures import for the single-device implementation.
# The DDP all-gather operation is needed only for training across devices.

# The single-device function does not take the DDP rank or world_size arguments.
# The original train_ConMix signature took those arguments before args.
def train_ConMix(train_loader, model, optimizer, epoch, args=None, updateLR=False, scheduler=None):
    for i, (inputs, target, idx) in enumerate(train_loader):
        if updateLR:
            scheduler.step()

        device = next(model.parameters()).device
        inputs = inputs.to(device, non_blocking=(device.type == "cuda"))
        input1 = inputs[:, 0, ...]
        input2 = inputs[:, 1, ...]
        model.train()
        optimizer.zero_grad()
        # Access the model directly in the single-device implementation.
        # The DDP implementation accessed it through model.module.
        model.set_prune_flag(False)  # special
        N = len(idx)
        random_labels = torch.randint(low=0, high=args.tag_num, size=(N,), dtype=torch.int64)
        with torch.no_grad():
            feature1 = model(input1)
            # Detach this device's features directly.
            # The DDP implementation gathered features from all devices here.
            feature1_no_grad = feature1.detach()
            feature1_no_grad = torch.nn.functional.normalize(feature1_no_grad, dim=-1)
        feature2 = model(input2)
        # The DDP implementation gathered feature2 from all devices here.
        feature2 = torch.nn.functional.normalize(feature2, dim=-1)

        loss = generateLoss(feature1_no_grad, feature2, random_labels, args.temperature, args.tag_num)

        # Use the loss directly on this device.
        # The DDP implementation multiplied it by the device count.
        loss.backward()
        feature1 = model(input1)
        # The DDP implementation gathered feature1 from all devices here.
        feature1 = torch.nn.functional.normalize(feature1, dim=-1)
        loss = generateLoss(feature1, feature2.detach(), random_labels, args.temperature, args.tag_num)
        # The DDP implementation multiplied this loss by the device count.
        loss.backward()
        optimizer.step()
        if i == 0:
            print("loss: {} in epoch {}".format(loss.detach().cpu(), epoch))

# The loss function below is carried over from ConMix.
def generateLoss(feature1, feature2, random_labels, temperature, n_labels):
    n_samples = len(random_labels)
    weight = torch.zeros([n_labels, n_samples], device=feature1.device)
    weight[random_labels, torch.arange(n_samples)] = 1
    weight = weight[torch.sum(weight, dim=1) != 0]
    weight = torch.nn.functional.normalize(weight, p=1, dim=1)  # l1 normalization
    mix_feature1 = torch.mm(weight, feature1)
    mix_feature2 = torch.mm(weight, feature2)
    mix_feature1 = torch.nn.functional.normalize(mix_feature1, dim=-1)
    mix_feature2 = torch.nn.functional.normalize(mix_feature2, dim=-1)
    loss = nt_xent(x=mix_feature1, t=temperature, features2=mix_feature2)
    return loss
