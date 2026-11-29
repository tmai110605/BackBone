#!/usr/bin/env python3

import argparse
import glob
import os
import sys
import time

import torch
import torch.nn
import torch.optim
import torch.optim.lr_scheduler
import torch.utils.data
import torchvision.datasets
import torchvision.transforms

from models.cross_entropy import LabelSmoothingCrossEntropy
from models.datasets import StanfordDogs
from models.mobilenet import build_MobileNet
import writeLogAcc as wA


ARCH_NAME_MAP = {
    'v1': 'MobileNetV1',
    'v2': 'MobileNetV2',
    'v3': 'MobileNetV3_large',
    'v3_large': 'MobileNetV3_large',
    'v3_small': 'MobileNetV3_small',
}


def get_args():
    """
    Parse the command line arguments.
    """
    parser = argparse.ArgumentParser(
        description='MobileNetV1/V2/V3 training script for CIFAR and fine-grained datasets.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('-r', '--data-root', type=str, default='../data', help='Dataset root path.')
    parser.add_argument('-d', '--dataset', type=str, choices=['cifar10', 'cifar100', 'dogs'], default='dogs', help='Dataset name.')
    parser.add_argument('--download', action='store_true', help='Download the specified dataset before running the training.')
    parser.add_argument('-a', '--arch', nargs='+', default=['v2'],
                        choices=['v1', 'v2', 'v3', 'v3_large', 'v3_small'],
                        help='MobileNet version(s) to run (v3 aliases v3_large). Supports passing multiple, e.g. -a v1 v2 v3.')
    parser.add_argument('--width-multiplier', '-wm', default=1.0, type=float, choices=[1.0, 0.75, 0.5],
                        help='Channel width multiplier (1.0 is standard).')
    parser.add_argument('-g', '--gpu-id', default=0, type=int, help='ID of the GPU to use. Set to -1 to use CPU.')
    parser.add_argument('-j', '--workers', default=4, type=int, help='Number of data loading workers.')
    parser.add_argument('-b', '--batch-size', default=64, type=int, help='Batch size.')
    parser.add_argument('-e', '--epochs', default=200, type=int, help='Number of total epochs to run.')
    parser.add_argument('-l', '--learning-rate', default=0.1, type=float, help='Initial learning rate.')
    parser.add_argument('-s', '--schedule', nargs='+', default=[100, 150, 180], type=int,
                        help='Learning rate schedule (epochs after which the learning rate should be dropped).')
    parser.add_argument('-m', '--momentum', default=0.9, type=float, help='SGD momentum.')
    parser.add_argument('-w', '--weight-decay', default=1e-4, type=float, help='SGD weight decay.')
    parser.add_argument('--group-threshold', '-th', nargs='+', default=[192], type=int,
                        help='Channel threshold(s) to apply group conv on PW1 (e.g. 0 for baseline, or 64 128 192 256 512).')
    parser.add_argument('--group-count', '-gc', default=2, type=int,
                        help='Number of groups for PW1 convolution (e.g. 2 or 4).')
    parser.add_argument('--th-mode', type=str, choices=['mid', 'in'], default='mid',
                        help='For MobileNetV2/V3: "mid" checks expanded DW channels (mid_channels >= th, matching th=192 scale); "in" checks bottleneck in_channels >= th.')
    parser.add_argument('--evaluate', dest='evaluate', action='store_true',
                        help='Evaluate model on validation set.')
    parser.add_argument('--checkpoint-path', type=str, default='', help='Path to checkpoint file for evaluation.')
    return parser.parse_args()


def get_device(args):
    if args.gpu_id >= 0 and torch.cuda.is_available():
        return torch.device('cuda:{}'.format(args.gpu_id))
    return torch.device('cpu')


def get_data_loader(args, train):
    if args.dataset in ('cifar10', 'cifar100'):
        if train:
            transform = torchvision.transforms.Compose([
                torchvision.transforms.RandomCrop(32, padding=4),
                torchvision.transforms.RandomHorizontalFlip(),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), value='random')
            ])
        else:
            transform = torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
            ])
        dataset_class = torchvision.datasets.CIFAR10 if args.dataset == 'cifar10' else torchvision.datasets.CIFAR100

    elif args.dataset in ('dogs',):
        if train:
            transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize(size=(256, 256)),
                torchvision.transforms.RandomCrop(224),
                torchvision.transforms.RandomHorizontalFlip(),
                torchvision.transforms.ColorJitter(0.4),
                torchvision.transforms.ToTensor()
            ])
        else:
            transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize(size=(256, 256)),
                torchvision.transforms.CenterCrop(224),
                torchvision.transforms.ToTensor()
            ])
        dataset_class = StanfordDogs
    else:
        raise NotImplementedError("Can't determine data loader for dataset '{}'".format(args.dataset))

    if args.download:
        dataset_class(root=args.data_root, train=train, download=True, transform=transform)

    dataset = dataset_class(root=args.data_root, train=train, download=True, transform=transform)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True if train else False,
        num_workers=args.workers
    )


def calculate_accuracy(output, target):
    with torch.no_grad():
        batch_size = output.shape[0]
        prediction = torch.argmax(output, dim=1)
        return torch.sum(prediction == target).item() / batch_size


def run_epoch(train, data_loader, model, criterion, optimizer, n_epoch, args, device):
    if train:
        model.train()
        torch.set_grad_enabled(True)
    else:
        model.eval()
        torch.set_grad_enabled(False)

    losses = []
    accs = []
    for (n_batch, (images, target)) in enumerate(data_loader):
        images = images.to(device)
        target = target.to(device)

        output = model(images)
        loss = criterion(output, target)

        losses.append(loss.item())
        accs.append(calculate_accuracy(output, target))

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return (sum(losses) / len(losses), sum(accs) / len(accs))


def train_single_config(args, arch, th, train_loader, val_loader, device, num_classes, is_cifar):
    dataset_prefix = 'CIFAR100' if args.dataset == 'cifar100' else ('CIFAR10' if args.dataset == 'cifar10' else 'StanfordDogs')
    arch_label = ARCH_NAME_MAP[arch]

    if th > 0:
        mode_tag = f"_{args.th_mode}" if (arch != 'v1' and args.th_mode != 'mid') else ""
        th_suffix = f"th{th}_g{args.group_count}{mode_tag}"
    else:
        th_suffix = "baseline"

    strmode = f"{dataset_prefix}_{arch_label}_w{args.width_multiplier}_{th_suffix}"
    pathout = os.path.join('./checkpoints', strmode)
    filenameLOG = os.path.join(pathout, strmode + '.txt')
    if not os.path.exists(pathout):
        os.makedirs(pathout)

    model = build_MobileNet(
        num_classes=num_classes,
        arch=arch,
        width_multiplier=args.width_multiplier,
        cifar=is_cifar,
        group_threshold=th,
        group_count=args.group_count,
        th_mode=args.th_mode
    ).to(device)

    num_params = sum(p.data.nelement() for p in model.parameters())
    print(f"\n==================== {strmode} ====================")
    print(f"Number of model parameters: {num_params:,} ({num_params / 1e6:.2f}M)")

    train_loss_fn = LabelSmoothingCrossEntropy(smoothing=0.1).to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        params=model.parameters(),
        lr=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=args.schedule, gamma=0.1)

    if args.evaluate:
        pathcheckpoint = args.checkpoint_path
        if not pathcheckpoint:
            best_ckpt = os.path.join(pathout, 'model_best.pth')
            if os.path.isfile(best_ckpt):
                pathcheckpoint = best_ckpt
            else:
                ckpts = sorted(glob.glob(os.path.join(pathout, 'checkpoint_epoch*.pth')))
                if ckpts:
                    pathcheckpoint = ckpts[-1]
        if pathcheckpoint and os.path.isfile(pathcheckpoint):
            print(f"=> loading checkpoint '{pathcheckpoint}'")
            checkpoint = torch.load(pathcheckpoint, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            del checkpoint
        else:
            print(f"=> no checkpoint found in '{pathout}'")
            return

        t0 = time.time()
        loss_val, acc_val = run_epoch(False, val_loader, model, criterion, None, 0, args, device)
        print(f"[ validating ], loss_val={loss_val:.5f}, acc_val={100.0 * acc_val:.2f}% ({(time.time() - t0) / 3600:.4f}h)")
        return

    acc_val_max = None
    acc_val_argmax = None
    for n_epoch in range(args.epochs):
        current_learning_rate = optimizer.param_groups[0]['lr']
        print(f"Starting epoch {n_epoch + 1}/{args.epochs}, learning_rate={current_learning_rate}")

        loss_train, acc_train = run_epoch(True, train_loader, model, train_loss_fn, optimizer, n_epoch, args, device)
        loss_val, acc_val = run_epoch(False, val_loader, model, criterion, None, n_epoch, args, device)

        if (acc_val_max is None) or (acc_val > acc_val_max):
            acc_val_max = acc_val
            acc_val_argmax = n_epoch
            state = {"model_state_dict": model.state_dict()}
            torch.save(state, os.path.join(pathout, f"checkpoint_epoch{n_epoch + 1:>04d}_{100.0 * acc_val_max:.2f}.pth"))
            torch.save(state, os.path.join(pathout, "model_best.pth"))

        scheduler.step()

        line = (
            f"Epoch {n_epoch + 1}/{args.epochs} summary:  "
            f"loss_train={loss_train:.5f},  acc_train={100.0 * acc_train:.2f}%,  "
            f"loss_val={loss_val:.2f},  acc_val={100.0 * acc_val:.2f}% "
            f"(best: {100.0 * acc_val_max:.2f}% @ epoch {acc_val_argmax + 1})"
        )
        print('=' * len(line))
        print(line)
        print('=' * len(line))
        wA.writeLogAcc(filenameLOG, line)


def main():
    args = get_args()
    print('Command: {}'.format(' '.join(sys.argv)))
    device = get_device(args)
    print('Using device {}'.format(device))

    is_cifar = args.dataset in ('cifar10', 'cifar100')
    num_classes = 10 if args.dataset == 'cifar10' else (100 if args.dataset == 'cifar100' else 120)

    train_loader = None if args.evaluate else get_data_loader(args=args, train=True)
    val_loader = get_data_loader(args=args, train=False)

    for arch in args.arch:
        for th in args.group_threshold:
            train_single_config(args, arch, th, train_loader, val_loader, device, num_classes, is_cifar)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped')
        sys.exit(0)
    except Exception as e:
        print('Error: {}'.format(e))
        sys.exit(1)
