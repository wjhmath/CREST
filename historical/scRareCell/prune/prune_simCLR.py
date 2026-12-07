import math

import numpy as np
import torch.optim
import torch.utils.data
from munkres import Munkres
from sklearn.cluster import KMeans

from utils import *

# 【改动】删除: import torch.distributed as dist
# 原因: 单卡不需要分布式通信
from .mask import Mask
from collections import Counter
import torch.nn.functional as F

# 【改动】删除: gatherFeatures 函数（原版第16-21行）
# 原因: gatherFeatures 是 DDP 多卡 all_gather，单卡不需要


# 【改动】函数签名去掉 local_rank, rank, world_size 参数
# 原版: def train_prune(train_loader, model, optimizer, scheduler, epoch, log, local_rank, rank, world_size, args=None):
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

        inputs = inputs.cuda(non_blocking=True)

        inputs_1 = inputs[:, 0, ...]
        inputs_2 = inputs[:, 1, ...]

        # As pytorch does not support run the same module twice without backward under distribution training,
        # we utilize the chain rule to make contrasting different models happen
        model.train()
        optimizer.zero_grad()

        # calculate the grad for non-pruned network
        with torch.no_grad():
            # branch with pruned network
            # 【改动】model.module.set_prune_flag → model.set_prune_flag
            model.set_prune_flag(True)
            features_2 = model(inputs_2)
            # 【改动】gatherFeatures(features_2, rank, world_size).detach() → features_2.detach()
            features_2_noGrad = features_2.detach()

        # 【改动】model.module.set_prune_flag → model.set_prune_flag
        model.set_prune_flag(False)
        features_1 = model(inputs_1)

        # 【改动】删除: features_1 = gatherFeatures(features_1, rank, world_size)

        loss = nt_xent(features_1, features2=features_2_noGrad, t=args.temperature)
        # 【改动】删除: loss = loss * world_size
        loss.backward()

        # 【改动】去掉 / world_size
        # 原版: loss_val = float(loss.detach().cpu() / world_size)
        loss_val = float(loss.detach().cpu())

        # calculate the grad for pruned network
        features_1_no_grad = features_1.detach()
        # 【改动】model.module.set_prune_flag → model.set_prune_flag
        model.set_prune_flag(True)
        features_2 = model(inputs_2)
        # 【改动】删除: features_2 = gatherFeatures(features_2, rank, world_size)

        loss = nt_xent(features_1_no_grad, features2=features_2, t=args.temperature)
        # 【改动】删除: loss = loss * world_size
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

# 【改动】函数签名去掉 local_rank, rank, world_size 参数
# 原版: def train_noprune(train_loader, model, optimizer, scheduler, epoch, log, local_rank, rank, world_size, args=None):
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

        inputs = inputs.cuda(non_blocking=True)

        inputs_1 = inputs[:, 0, ...]
        inputs_2 = inputs[:, 1, ...]

        model.train()
        optimizer.zero_grad()
        # 【改动】model.module.set_prune_flag → model.set_prune_flag
        model.set_prune_flag(False)

        # calculate the grad for non-pruned network
        with torch.no_grad():
            features_2 = model(inputs_2)
            # 【改动】gatherFeatures(...).detach() → features_2.detach()
            features_2_noGrad = features_2.detach()

        features_1 = model(inputs_1)

        # 【改动】删除: features_1 = gatherFeatures(features_1, rank, world_size)

        loss = nt_xent(features_1, features2=features_2_noGrad, t=args.temperature)
        # 【改动】删除: loss = loss * world_size
        loss.backward()

        # 【改动】去掉 / world_size
        loss_val = float(loss.detach().cpu())

        features_1_no_grad = features_1.detach()
        features_2 = model(inputs_2)
        # 【改动】删除: features_2 = gatherFeatures(features_2, rank, world_size)

        loss = nt_xent(features_1_no_grad, features2=features_2, t=args.temperature)
        # 【改动】删除: loss = loss * world_size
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
