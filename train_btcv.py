import torch
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

from datasets.dataset import RandomGenerator
from engine_btcv import *  # 使用BTCV的引擎

from models.vmunet.vmunet import VMUNet

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # "0, 1, 2, 3"

from utils import *
from configs.config_setting_btcv import setting_config  # 使用BTCV配置

import warnings

warnings.filterwarnings("ignore")


def main(config):
    print('#----------BTCV 数据集训练----------#')

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log_btcv')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints_btcv')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs_btcv')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train_btcv', log_dir)

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    set_seed(config.seed)
    gpu_ids = [0]
    torch.cuda.empty_cache()
    gpus_type, gpus_num = torch.cuda.get_device_name(), torch.cuda.device_count()
    if config.distributed:
        print('#----------Start DDP----------#')
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.manual_seed_all(config.seed)
        config.local_rank = torch.distributed.get_rank()

    print('#----------Preparing BTCV dataset----------#')
    # 训练集
    train_dataset = config.datasets(
        base_dir=config.data_path,
        list_dir=config.list_dir,
        split="train",
        transform=transforms.Compose([
            RandomGenerator(output_size=[config.input_size_h, config.input_size_w])
        ]))

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if config.distributed else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size // gpus_num if config.distributed else config.batch_size,
        shuffle=(train_sampler is None),
        pin_memory=True,
        num_workers=config.num_workers,
        sampler=train_sampler
    )

    # 验证集 - 注意BTCV的验证集split是"val"而不是"test_vol"
    val_dataset = config.datasets(
        base_dir=config.volume_path,
        list_dir=config.list_dir,
        split="val"  # BTCV使用"val"作为验证集
    )

    val_sampler = DistributedSampler(val_dataset, shuffle=False) if config.distributed else None
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
        num_workers=config.num_workers,
        sampler=val_sampler,
        drop_last=False  # BTCV可能需要保留不完整batch
    )

    print('#----------Prepareing Models----------#')
    model_cfg = config.model_config
    if config.network == 'vmunet':
        model = VMUNet(
            num_classes=model_cfg['num_classes'],
            input_channels=model_cfg['input_channels'],
            depths=model_cfg['depths'],
            depths_decoder=model_cfg['depths_decoder'],
            drop_path_rate=model_cfg['drop_path_rate'],
            load_ckpt_path=model_cfg['load_ckpt_path'],
            use_new_decoder=True,
            decoder_config={
                'use_dsa':True,
                'skip_reduce':False,
                'use_deep_supervision':True,
                'improved_version':True,
            }
        )
        model.load_from()
    else:
        raise ValueError('Please prepare a right net!')

    if config.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).cuda()
        model = DDP(model, device_ids=[config.local_rank], output_device=config.local_rank)
    else:
        model = torch.nn.DataParallel(model.cuda(), device_ids=gpu_ids, output_device=gpu_ids[0])

    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler()

    print('#----------Set other params----------#')
    min_loss = 999
    best_dice = 0.0
    start_epoch = 1
    min_epoch = 1

    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))

        # 处理权重加载
        model_state_dict = checkpoint['model_state_dict']
        current_state_dict = model.module.state_dict()

        # 移除可能的module前缀
        if list(model_state_dict.keys())[0].startswith('module.'):
            model_state_dict = {k[7:]: v for k, v in model_state_dict.items()}

        # 加载权重，允许类别数不同
        model.module.load_state_dict(model_state_dict, strict=False)

        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss = checkpoint.get('min_loss', min_loss)
        min_epoch = checkpoint.get('min_epoch', min_epoch)
        loss = checkpoint.get('loss', 0.0)

        log_info = f'Resuming BTCV model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)

    print('#----------Training BTCV----------#')
    for epoch in range(start_epoch, config.epochs + 1):
        torch.cuda.empty_cache()
        if train_sampler:
            train_sampler.set_epoch(epoch)

        loss = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            logger,
            config,
            scaler=scaler
        )

        if loss < min_loss:
            torch.save(model.module.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        if epoch % config.val_interval == 0:
            mean_dice, mean_hd95 = val_one_epoch(
                val_dataset,
                val_loader,
                model,
                epoch,
                logger,
                config,
                test_save_path=outputs,
                val_or_test=False
            )

            # 保存最好的dice模型
            if mean_dice > best_dice:
                best_dice = mean_dice
                torch.save(model.module.state_dict(), os.path.join(checkpoint_dir, 'best_dice.pth'))
                logger.info(f'New best dice model saved at epoch {epoch}: {best_dice:.4f}')

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'best_dice': best_dice,
                'loss': loss,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth')
        )

    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Testing BTCV----------#')
        best_weight = torch.load(os.path.join(checkpoint_dir, 'best.pth'), map_location=torch.device('cpu'))
        model.module.load_state_dict(best_weight)
        mean_dice, mean_hd95 = val_one_epoch(
            val_dataset,
            val_loader,
            model,
            epoch,
            logger,
            config,
            test_save_path=outputs,
            val_or_test=True
        )
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir, f'best-epoch{min_epoch}-mean_dice{mean_dice:.4f}-mean_hd95{mean_hd95:.4f}.pth')
        )


if __name__ == '__main__':
    config = setting_config
    main(config)