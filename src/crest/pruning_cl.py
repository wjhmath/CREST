import math
import time

import numpy as np
import torch.optim
import torch.utils.data
from munkres import Munkres
from sklearn.cluster import KMeans

from .training_utils import AverageMeter, nt_xent

# Removed torch.distributed for the single-device implementation.
# This implementation does not use distributed communication.
from .masking import Mask
from collections import Counter
import torch.nn.functional as F

# Removed the original gatherFeatures function from lines 16–21.
# The single-device implementation does not use DDP all-gather.


# The single-device signature omits local_rank, rank, and world_size.
# The original train_prune signature took those arguments before args.
def train_prune(train_loader, model, optimizer, scheduler, epoch, log, args=None):
    pruneMask = Mask(model)
    prunePercent = args.prune_percent
    randomPrunePercent = args.random_prune_percent
    magnitudePrunePercent = prunePercent - randomPrunePercent

    log.info("current prune percent is {}".format(prunePercent))
    if randomPrunePercent > 0:
        log.info("random prune percent is {}".format(randomPrunePercent))
    losses = AverageMeter()
    losses.reset()
    data_time_meter = AverageMeter()
    train_time_meter = AverageMeter()

    end = time.time()

    # prune every epoch
    pruneMask.magnitudePruning(magnitudePrunePercent, randomPrunePercent)

    for i, (inputs, target, idx) in enumerate(train_loader):

        data_time = time.time() - end
        data_time_meter.update(data_time)

        scheduler.step()

        device = next(model.parameters()).device
        inputs = inputs.to(device, non_blocking=(device.type == "cuda"))

        inputs_1 = inputs[:, 0, ...]
        inputs_2 = inputs[:, 1, ...]

        # As pytorch does not support run the same module twice without backward under distribution training,
        # we utilize the chain rule to make contrasting different models happen
        model.train()
        optimizer.zero_grad()

        # calculate the grad for non-pruned network
        with torch.no_grad():
            # branch with pruned network
            # Access the single-device model directly.
            model.set_prune_flag(True)
            features_2 = model(inputs_2)
            # Detach local features without a DDP gather.
            features_2_noGrad = features_2.detach()

        # Access the single-device model directly.
        model.set_prune_flag(False)
        features_1 = model(inputs_1)

        # The DDP implementation gathered features_1 across devices here.

        loss = nt_xent(features_1, features2=features_2_noGrad, t=args.temperature)
        # The DDP implementation multiplied the loss by the device count here.
        loss.backward()

        # Use the loss directly on this device.
        # The DDP implementation divided the reported loss by world_size.
        loss_val = float(loss.detach().cpu())

        # calculate the grad for pruned network
        features_1_no_grad = features_1.detach()
        # Access the single-device model directly.
        model.set_prune_flag(True)
        features_2 = model(inputs_2)
        # The DDP implementation gathered features_2 across devices here.

        loss = nt_xent(features_1_no_grad, features2=features_2, t=args.temperature)
        # The DDP implementation multiplied the loss by the device count here.
        loss.backward()

        optimizer.step()

        losses.update(loss_val, inputs.shape[0])

        train_time = time.time() - end
        end = time.time()
        train_time_meter.update(train_time)

        if i % args.print_freq == 0 or i == len(train_loader) - 1:
            log.info('Epoch: [{0}][{1}/{2}]\t'
                     'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                     'data_time: {data_time.val:.2f} ({data_time.avg:.2f})\t'
                     'train_time: {train_time.val:.2f} ({train_time.avg:.2f})\t'.format(
                epoch, i, len(train_loader), loss=losses,
                data_time=data_time_meter, train_time=train_time_meter))


    return losses.avg

# The single-device signature omits local_rank, rank, and world_size.
# The original train_noprune signature took those arguments before args.
def train_noprune(train_loader, model, optimizer, scheduler, epoch, log, args=None):
    losses = AverageMeter()
    losses.reset()
    data_time_meter = AverageMeter()
    train_time_meter = AverageMeter()

    end = time.time()

    for i, (inputs, target, idx) in enumerate(train_loader):

        data_time = time.time() - end
        data_time_meter.update(data_time)

        scheduler.step()

        device = next(model.parameters()).device
        inputs = inputs.to(device, non_blocking=(device.type == "cuda"))

        inputs_1 = inputs[:, 0, ...]
        inputs_2 = inputs[:, 1, ...]

        model.train()
        optimizer.zero_grad()
        # Access the single-device model directly.
        model.set_prune_flag(False)

        # calculate the grad for non-pruned network
        with torch.no_grad():
            features_2 = model(inputs_2)
            # Detach local features without a DDP gather.
            features_2_noGrad = features_2.detach()

        features_1 = model(inputs_1)

        # The DDP implementation gathered features_1 across devices here.

        loss = nt_xent(features_1, features2=features_2_noGrad, t=args.temperature)
        # The DDP implementation multiplied the loss by the device count here.
        loss.backward()

        # Report the loss without dividing by the number of devices.
        loss_val = float(loss.detach().cpu())

        features_1_no_grad = features_1.detach()
        features_2 = model(inputs_2)
        # The DDP implementation gathered features_2 across devices here.

        loss = nt_xent(features_1_no_grad, features2=features_2, t=args.temperature)
        # The DDP implementation multiplied the loss by the device count here.
        loss.backward()

        optimizer.step()

        losses.update(loss_val, inputs.shape[0])

        train_time = time.time() - end
        end = time.time()
        train_time_meter.update(train_time)

        if i % args.print_freq == 0 or i == len(train_loader) - 1:
            log.info('Epoch: [{0}][{1}/{2}]\t'
                     'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                     'data_time: {data_time.val:.2f} ({data_time.avg:.2f})\t'
                     'train_time: {train_time.val:.2f} ({train_time.avg:.2f})\t'.format(
                epoch, i, len(train_loader), loss=losses,
                data_time=data_time_meter, train_time=train_time_meter))


    return losses.avg
