import argparse
import json
import os
import random
import numpy as np
import torch
from pathlib import Path

from datasets import PotholesDataset
from proposals import GenerateAllProposals, SaveProposals, LoadProposals
from evaluate_proposals import EvaluateProposals
from dataloader import GetPotholeLoaders, GetPotholeLoadersMinusTest
from evaluator import TrainCNNModel, EvaluateClassifier
from label_proposals import LabelImage
import cnn
import resnet

from types import SimpleNamespace
from eval_test import run_test_evaluation

class _EvalTestRunner:
    def GetNetworkOptimizerCriterionAndScheduler(self, device, num_epochs):
        return self, None, None, None

# Each model file provides GetNetworkOptimizerCriterionAndScheduler(device, num_epochs)
MODELS = {
    'cnn': cnn,          # small CNN trained from scratch (baseline)
    'resnet18': resnet,  # ImageNet-pretrained ResNet-18, fine-tuned (Part 2, task 3)
    'eval_test': _EvalTestRunner(),  # Part 3 test evaluation entry
}


def set_seed(seed: int):
    """Sets deterministic seeds across PyTorch, NumPy, and Python built-ins."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ApplyLabelRule(results):
    """Relabel train/val proposals with the rule in label_proposals.py: IoU >= 0.5 pothole,
    IoU < 0.3 background, 0.3-0.5 dropped. GT boxes are added as extra positives for train only,
    so validation measures the classifier on real proposals. Test proposals are left as they are."""
    for p in results.values():
        if p.split in ('train', 'val'):
            boxes, labels, _ = LabelImage(p.proposals, p.boxes, add_gt=(p.split == 'train'))
            p.proposals, p.proposalLabels = boxes, labels


def GetDevice() -> torch.device:
    device = torch.device("cpu")
    if torch.backends.mps.is_available():
        print("The code will run on Apple Silicon GPU (MPS).")
        device = torch.device("mps")
    elif torch.cuda.is_available():
        print("The code will run on NVIDIA GPU (CUDA).")
        device = torch.device("cuda")
    else:
        print("The code will run on CPU.")
        device = torch.device("cpu")

    return device

# to use best proposals:                        python main.py --quality
# to use worse proposals:                       python main.py
# if you wish to generate other proposals:      python main.py --mode (choose mode) --size (optionally)

# note that selective search is deterministic, running the same mode/size combo twice will give identical proposals
   
def main():
    # run configuration
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['fast', 'quality'], default='quality') # choose selective search mode
    parser.add_argument('--size', nargs=2, type=int, default=None) #optional resize images (uniform size=decreased runtime)
    parser.add_argument('--regenerate', action='store_true')
    parser.add_argument('--model', choices=MODELS.keys(), default='resnet18')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_proposals', type=int, default=500)  # proposals per image in each batch
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--task', choices=['train', 'eval_test'], default='train')
    parser.add_argument('--weights', type=str, default=None)
    parser.add_argument('--proposals_cache', type=str, default='ss_quality_original.pt')
    parser.add_argument('--max_test_proposals', type=int, default=5000)
    parser.add_argument('--nms_iou_thresh', type=float, default=0.5)
    parser.add_argument('--nms_thresh_sweep', type=float, nargs='+', default=None)
    parser.add_argument('--score_thresh', type=float, default=0.5)
    parser.add_argument('--score_thresh_sweep', type=float, nargs='+', default=None)
    parser.add_argument('--iou_thresh', type=float, default=0.5)
    parser.add_argument('--vis_samples', type=int, default=2)
    parser.add_argument('--vis_dir', type=str, default='figures/test_detections')
    parser.add_argument('--test_output', type=str, default=None)
    args = parser.parse_args()
    set_seed(args.seed)
    if args.model == 'eval_test' or args.task == 'eval_test':
        target_model = 'resnet18' if args.model == 'eval_test' else args.model
        weights_path = args.weights or f'{target_model}_classifier.pth'
        test_output_path = args.test_output or f'results/test_ap_{target_model}.json'
        eval_args = SimpleNamespace(
            proposals=args.proposals_cache,
            weights=weights_path,
            model=target_model,
            size=tuple(args.size) if args.size else None,
            max_proposals=args.max_test_proposals,
            batch_size=256,
            nms_iou_thresh=args.nms_iou_thresh,
            nms_thresh_sweep=args.nms_thresh_sweep or [0.2, 0.3, 0.5],
            score_thresh=args.score_thresh,
            score_thresh_sweep=args.score_thresh_sweep or [0.3, 0.5, 0.7, 0.85, 0.95],
            iou_thresh=args.iou_thresh,
            vis_samples=args.vis_samples,
            vis_dir=args.vis_dir,
            limit=None,
            output=test_output_path,
        )
        run_test_evaluation(eval_args)
        return

    #info for generating output file name
    size_name = 'original' if args.size is None else f'{args.size[0]}x{args.size[1]}'
    output_path = f'ss_{args.mode}_{size_name}.pt'

    size = tuple(args.size) if args.size else None

    # reuse existing proposals if available
    if Path(output_path).exists() and not args.regenerate:
        print(f'Loading existing proposals: {output_path}')
        results = LoadProposals(output_path)
    else:
        print(f'Generating proposals: {output_path}')
        results = GenerateAllProposals(mode=args.mode, size=size)

        # save as
        SaveProposals(results, output_path)

    #evaluate
    counts = [500, 750, 1000, 1250, 1500, 2000, 5000] # counts are how many proposals per image we want to evaluate
    #this range is something we can tune, choosing what works based on results

    # tuning found ideal counts: mode=fast counts=2000, mode=quality counts=5000
    EvaluateProposals(results, counts)

    num_epochs = args.epochs
    ApplyLabelRule(results)

    # This uses a lot of ram so i dont load the test set.
    train_dataset = PotholesDataset(split='train', size=size)
    val_dataset = PotholesDataset(split='val', size=size)
    #test_dataset = PotholesDataset(split='test', size=size)

    #test_loader, train_loader, val_loader = GetPotholeLoadersMinusTest(train_dataset, val_dataset, test_dataset, results, batch_size=1, num_workers=0, max_proposals=500, outpute_image_size=(128, 128)) 
    train_loader, val_loader = GetPotholeLoadersMinusTest(train_dataset, val_dataset, results, batch_size=1, num_workers=args.num_workers, max_proposals=args.max_proposals, outpute_image_size=(128, 128)) 
    device = GetDevice()
    print(f'\nTraining {args.model} for {num_epochs} epochs (seed {args.seed})')
    model, optimizer, criterion, scheduler = MODELS[args.model].GetNetworkOptimizerCriterionAndScheduler(device, num_epochs)
    model, history = TrainCNNModel(device, num_epochs, model, optimizer, criterion, scheduler, train_loader, val_loader)

    # Part 2, task 4: classification accuracy of the best model on the validation proposals
    val = EvaluateClassifier(device, model, criterion, val_loader)
    (tn, fp), (fn, tp) = val['confusion_matrix']
    print(f'\n--- Validation classification ({args.model}, {val["n_pothole"]} pothole / {val["n_background"]} background proposals) ---')
    for k in ('accuracy', 'balanced_accuracy', 'pothole_accuracy', 'background_accuracy', 'pothole_precision', 'pothole_f1'):
        print(f'{k:>20}: {100*val[k]:.2f}%')
    print(f'Confusion matrix (rows = true, cols = predicted):')
    print(f'{"":>12}{"background":>12}{"pothole":>10}')
    print(f'{"background":>12}{tn:>12}{fp:>10}')
    print(f'{"pothole":>12}{fn:>12}{tp:>10}')

    # Save the trained model for Part 3 and the numbers for the report
    model_path = f'{args.model}_classifier.pth'
    torch.save(model.state_dict(), model_path)
    os.makedirs('results', exist_ok=True)
    metrics_path = f'results/{args.model}_seed{args.seed}.json'
    with open(metrics_path, 'w') as f:
        json.dump({'args': vars(args), 'val': val, 'history': history}, f, indent=2)
    print(f'\nSaved model to {model_path} and metrics to {metrics_path}')


if __name__ == '__main__':
    main()