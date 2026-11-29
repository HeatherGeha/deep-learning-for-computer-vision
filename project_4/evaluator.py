import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BACKGROUND, POTHOLE = 0, 1


def ClassificationMetrics(predictions: torch.Tensor, labels: torch.Tensor) -> dict:
    """Per-proposal classification metrics (Part 2, task 4).

    About 95% of validation proposals are background, so plain accuracy is inflated:
    always answering 'background' would already score ~95%. Balanced accuracy (the mean of
    the pothole and background accuracies) and pothole precision/recall show what the
    network has actually learned.
    """
    tp = ((predictions == POTHOLE) & (labels == POTHOLE)).sum().item()
    tn = ((predictions == BACKGROUND) & (labels == BACKGROUND)).sum().item()
    fp = ((predictions == POTHOLE) & (labels == BACKGROUND)).sum().item()
    fn = ((predictions == BACKGROUND) & (labels == POTHOLE)).sum().item()

    pothole_acc = tp / (tp + fn) if tp + fn else float('nan')        # = pothole recall
    background_acc = tn / (tn + fp) if tn + fp else float('nan')
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * pothole_acc / (precision + pothole_acc) if precision + pothole_acc else 0.0

    return {
        'accuracy': (tp + tn) / len(labels),
        'balanced_accuracy': (pothole_acc + background_acc) / 2,
        'pothole_accuracy': pothole_acc,
        'background_accuracy': background_acc,
        'pothole_precision': precision,
        'pothole_f1': f1,
        'confusion_matrix': [[tn, fp], [fn, tp]],   # rows: true bg / pothole, cols: predicted bg / pothole
        'n_pothole': tp + fn,
        'n_background': tn + fp,
    }


def EvaluateClassifier(device: torch.device, model: torch.nn.Module, criterion: torch.nn.Module,
                       loader: torch.utils.data.DataLoader) -> dict:
    """Classify every proposal in the loader and return loss + ClassificationMetrics."""
    model.eval()
    running_loss, all_predictions, all_labels = 0.0, [], []
    with torch.no_grad():
        for proposalImages, proposalLabels in loader:
            images = proposalImages.to(device)
            labels = proposalLabels.to(device)

            output = model(images)
            running_loss += criterion(output, labels).item() * len(labels)
            all_predictions.append(output.argmax(1).cpu())
            all_labels.append(labels.cpu())

    labels = torch.cat(all_labels)
    metrics = ClassificationMetrics(torch.cat(all_predictions), labels)
    metrics['loss'] = running_loss / len(labels)
    return metrics


def TrainCNNModel(device: torch.device, num_epochs: int,
                  model: torch.nn.Module, optimizer: torch.optim.Optimizer, criterion: torch.nn.Module, scheduler: torch.optim.lr_scheduler.LRScheduler,
                  train_loader: torch.utils.data.DataLoader, val_loader: torch.utils.data.DataLoader):
    """Train, evaluate on the validation set every epoch, and keep the epoch with the best
    validation balanced accuracy. Returns (model with the best weights loaded, history)."""

    history = []
    best_score, best_state, best_epoch = -1.0, None, 0

    for epoch in range(num_epochs):
        # TRAIN
        model.train()
        running_loss, n_boxes, correct = 0.0, 0, 0
        n_potholes, correct_potholes = 0, 0

        for proposalImages, proposalLabels in train_loader:
            images = proposalImages.to(device)
            labels = proposalLabels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            predictions = output.argmax(1)

            running_loss += loss.item() * len(labels)
            correct += (predictions == labels).sum().item()
            n_boxes += len(labels)

            isPothole = labels == 1
            n_potholes += isPothole.sum().item()
            correct_potholes += (predictions[isPothole] == 1).sum().item()

        epoch_train_loss = running_loss / n_boxes
        epoch_train_acc = correct / n_boxes
        pothole_acc = correct_potholes / n_potholes if n_potholes > 0 else float('nan')

        # VALIDATE
        val = EvaluateClassifier(device, model, criterion, val_loader)

        current_lr = scheduler.get_last_lr()[0]
        history.append({'epoch': epoch + 1, 'lr': current_lr, 'train_loss': epoch_train_loss,
                        'train_accuracy': epoch_train_acc, 'train_pothole_accuracy': pothole_acc,
                        **{f'val_{k}': v for k, v in val.items() if k != 'confusion_matrix'}})

        print(f"Epoch {epoch+1:02d} | LR: {current_lr:.6f} | "
              f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {100*epoch_train_acc:.2f}%, Train Pothole Acc: {100*pothole_acc:.2f}% | "
              f"Val Loss: {val['loss']:.4f}, Val Acc: {100*val['accuracy']:.2f}%, "
              f"Val Pothole Acc: {100*val['pothole_accuracy']:.2f}%, Val Bg Acc: {100*val['background_accuracy']:.2f}%, "
              f"Val Balanced Acc: {100*val['balanced_accuracy']:.2f}%", flush=True)

        if val['balanced_accuracy'] > best_score:
            best_score, best_epoch = val['balanced_accuracy'], epoch + 1
            best_state = copy.deepcopy(model.state_dict())

        scheduler.step()

    print(f"Best epoch: {best_epoch} (val balanced accuracy {100*best_score:.2f}%)")
    model.load_state_dict(best_state)
    return model, history
