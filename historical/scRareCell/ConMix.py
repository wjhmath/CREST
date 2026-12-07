import torch

from utils import nt_xent
# 【改动】删除: from prune.prune_simCLR import gatherFeatures
# 原因: gatherFeatures 是 DDP 多卡 all_gather，单卡不需要

# 【改动】函数签名去掉 rank, world_size 参数（DDP 专用）
# 原版: def train_ConMix(train_loader, model, optimizer, epoch, rank, world_size, args=None, updateLR=False, scheduler=None):
def train_ConMix(train_loader, model, optimizer, epoch, args=None, updateLR=False, scheduler=None):
    for i, (inputs, target, idx) in enumerate(train_loader):
        if updateLR:
            scheduler.step()

        inputs = inputs.cuda(non_blocking=True)
        input1 = inputs[:, 0, ...]
        input2 = inputs[:, 1, ...]
        model.train()
        optimizer.zero_grad()
        # 【改动】model.module.set_prune_flag → model.set_prune_flag
        # 原因: .module 是 DDP 包装后访问原始模型，单卡直接访问
        model.set_prune_flag(False)  # special
        N = len(idx)
        random_labels = torch.randint(low=0, high=args.tag_num, size=(N,), dtype=torch.int64)
        with torch.no_grad():
            feature1 = model(input1)
            # 【改动】gatherFeatures(feature1, rank, world_size).detach() → feature1.detach()
            # 原因: gatherFeatures 在多卡间收集特征，单卡不需要
            feature1_no_grad = feature1.detach()
            feature1_no_grad = torch.nn.functional.normalize(feature1_no_grad, dim=-1)
        feature2 = model(input2)
        # 【改动】删除: feature2 = gatherFeatures(feature2, rank, world_size)
        feature2 = torch.nn.functional.normalize(feature2, dim=-1)

        loss = generateLoss(feature1_no_grad, feature2, random_labels, args.temperature, args.tag_num)

        # 【改动】删除: loss = loss * world_size
        # 原因: 多卡时 loss 需要乘以卡数补偿，单卡不需要
        loss.backward()
        feature1 = model(input1)
        # 【改动】删除: feature1 = gatherFeatures(feature1, rank, world_size)
        feature1 = torch.nn.functional.normalize(feature1, dim=-1)
        loss = generateLoss(feature1, feature2.detach(), random_labels, args.temperature, args.tag_num)
        # 【改动】删除: loss = loss * world_size
        loss.backward()
        optimizer.step()
        if i == 0:
            print("loss: {} in epoch {}".format(loss.detach().cpu(), epoch))

# >>>>>>>>>> 以下 generateLoss 与原版完全一致，零修改 <<<<<<<<
def generateLoss(feature1, feature2, random_labels, temperature, n_labels):
    n_samples = len(random_labels)
    weight = torch.zeros([n_labels, n_samples]).cuda(non_blocking=True)
    weight[random_labels, torch.arange(n_samples)] = 1
    weight = weight[torch.sum(weight, dim=1) != 0]
    weight = torch.nn.functional.normalize(weight, p=1, dim=1)  # l1 normalization
    mix_feature1 = torch.mm(weight, feature1)
    mix_feature2 = torch.mm(weight, feature2)
    mix_feature1 = torch.nn.functional.normalize(mix_feature1, dim=-1)
    mix_feature2 = torch.nn.functional.normalize(mix_feature2, dim=-1)
    loss = nt_xent(x=mix_feature1, t=temperature, features2=mix_feature2)
    return loss
