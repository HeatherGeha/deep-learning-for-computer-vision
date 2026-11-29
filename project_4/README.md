# PART 1
- Familiarise yourself with the data and visualize some examples with the
ground-truth bounding boxes
- Extract object proposals for all the images of the dataset (e.g. Selecting
Search, Edge Boxes, etc). Note that you may have to resize the images
before you run SS for better efficiency.
- Evaluate the extracted proposals on the training set of the dataset and
determine the number of required proposals
- Prepare the proposals for the training of the object detector. This requires
assigning a label (i.e., class or background label) to each proposal.

## Part 1 status: done
| Task | File | How to run |
|---|---|---|
| 1. Visualise GT boxes | `visualize.py` | `python visualize.py` (HPC) → `figures/gt_examples.png` |
| 2. Extract proposals | `proposals.py`, `main.py` | already generated: `ss_fast_original.pt`, `ss_quality_original.pt` |
| 3. Evaluate proposals | `evaluate_proposals.py`, `main.py` | `python main.py --mode quality` |
| 4. Label proposals | `label_proposals.py` | `python label_proposals.py` → `labeled_proposals.pt` (not in git, takes seconds) |

**Chosen proposals (Heather):** SS quality mode, K = 5000 per image. Train recall@0.5 = 92.9%.

**Labelling:** IoU ≥ 0.5 → pothole (1), IoU < 0.3 → background (0), 0.3–0.5 dropped, plus the GT boxes as extra positives.
Train has 50,879 pothole and 1,246,421 background proposals (**24.5:1**); val has 6,324 and 128,014 (20:1).
Part 2 needs to handle this imbalance.
`labeled_proposals.pt` format: `{image_id: {'boxes': [N,4] xyxy, 'labels': [N], 'ious': [N], 'split'}}` (train/val only).

# PART 2
- Build a convolutional neural network to classify object proposals (N+1
classes)
- Build a dataloader for the object detection task. Think about the class
imbalance issue of the background proposals
- Finetune the network on the training set
- Evaluate the classification accuracy of the network on the validation set.
Note that this is different from the evaluation of the object detection tas

## Part 2 status: done (results pending the HPC run)
| Task | Who | File |
|---|---|---|
| 1. CNN for N+1 = 2 classes | Christian | `cnn.py` (from scratch, baseline) |
| 2. Dataloader + class imbalance | Christian | `dataloader.py`: crops proposals with `roi_align` (128×128); train batches are 25% pothole / 75% background |
| 3. Fine-tune | Alden | `resnet.py`: ImageNet-pretrained ResNet-18, new 2-class layer, backbone LR 1e-4 / head LR 1e-3, 20 epochs |
| 4. Validation classification accuracy | Alden | `evaluator.py`, `main.py`: accuracy, balanced accuracy, pothole/background accuracy, precision, F1, confusion matrix |

Training uses the Part 1 labelling rule (`label_proposals.py`), applied in `main.py`. Validation is scored on the first
500 real proposals per image, without GT boxes added, so it reflects what the classifier sees in Part 3.

**Run** (HPC, from `project_4`):
```
bsub < jobscript.sh                        # ResNet-18 (default)
MODEL=cnn bsub -env "all" < jobscript.sh   # Christian's CNN
```
Saves `{model}_classifier.pth` (best epoch by val balanced accuracy, not in git; Part 3 loads this) and `results/{model}_seed42.json`.

Why not plain accuracy: about 95% of validation proposals are background, so "always background" already scores ~95%.
Report balanced accuracy and pothole accuracy. This is per-proposal classification, not detection; detection is scored with AP in Part 3.

# PART 3
- Apply the CNN that you trained on the test images
- Implement and apply NMS to discard overlapping boxes
- Evaluate the object detection output using the Average Precision (AP)
metric