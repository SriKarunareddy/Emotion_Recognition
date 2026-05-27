import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import sys
from pathlib import Path

LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "ps",
    "sad",
]


def load_results(path: Path):
    df = pd.read_csv(path)
    cols = [c.lower() for c in df.columns]
    # per-sample format
    if 'true' in cols and 'pred' in cols:
        return df['true'].to_numpy(), df['pred'].to_numpy(), df.get('key', pd.Series([None]*len(df))).to_numpy()
    # aggregate accuracy table (Model,Accuracy)
    if set(cols) >= {'model', 'accuracy'}:
        return None, None, df
    # single-value file: either one row with numeric value, or header+value
    if df.shape[1] == 1 and df.shape[0] >= 1:
        try:
            # try first cell
            val = float(df.iloc[0, 0])
            return 'SINGLE_ACC', val, None
        except Exception:
            try:
                # maybe header was used and value is on second row
                if df.shape[0] >= 2:
                    val = float(df.iloc[1, 0])
                    return 'SINGLE_ACC', val, None
            except Exception:
                pass
    raise ValueError(f"CSV {path} not recognized (expected per-sample or aggregate accuracy table)")


def print_report(name, y_true, y_pred):
    print(f"\n=== {name} ===")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4))


def plot_confusion(name, y_true, y_pred, out_dir: Path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)))
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=range(len(LABELS)), yticks=range(len(LABELS)),
           xticklabels=LABELS, yticklabels=LABELS,
           title=f"{name} Confusion Matrix",
           xlabel="Predicted", ylabel="True")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    # annotate
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name.lower()}_confusion.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved confusion matrix to {out_path}")


def top_errors(name, y_true, y_pred, keys, top_n=10):
    errors = []
    for true, pred, key in zip(y_true, y_pred, keys):
        if true != pred:
            errors.append((LABELS[true] if true is not None else true, LABELS[pred] if pred is not None else pred, key))
    errors = errors[:top_n]
    print(f"\n{name} top {top_n} error cases:")
    for true_label, pred_label, key in errors:
        print(f"  {key}: true={true_label}, pred={pred_label}")


def analyze(path: Path, name: str, out_dir: Path):
    res = load_results(path)
    if res[0] is None and res[2] is not None:
        # aggregate table
        print(f"\n=== Aggregate results from {path.name} ===")
        print(res[2].to_string(index=False))
        return
    if res[0] == 'SINGLE_ACC':
        print(f"\n=== {name} ===")
        print(f"Accuracy: {res[1]:.4f}")
        return
    y_true, y_pred, keys = res
    print_report(name, y_true, y_pred)
    plot_confusion(name, y_true, y_pred, out_dir)
    top_errors(name, y_true, y_pred, keys, top_n=10)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[0]
    out_dir = root / 'results' / 'figs'
    default_files = {
        'Speech': root / 'results' / 'speech_results.csv',
        'Text': root / 'results' / 'text_results.csv',
        'Fusion': root / 'results' / 'fusion_results.csv',
    }
    # allow custom paths via cmd args
    args = sys.argv[1:]
    if args:
        for arg in args:
            name = Path(arg).stem
            analyze(Path(arg), name, out_dir)
    else:
        # handle per-pipeline files and also all_model_results
        all_path = root / 'results' / 'all_model_results.csv'
        if all_path.exists():
            analyze(all_path, 'All', out_dir)
        for name, p in default_files.items():
            if p.exists():
                analyze(p, name, out_dir)
            else:
                print(f"Warning: {p} not found, skipping {name} analysis")
