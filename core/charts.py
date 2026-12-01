import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TYPE_LABELS = {0: "L (Low)", 1: "M (Medium)", 2: "H (High)"}


def histogram(df, column):
    """Chart 1: how the values of one column are spread."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df[df["Machine failure"] == 0][column], bins=30, alpha=0.7, label="Healthy")
    ax.hist(df[df["Machine failure"] == 1][column], bins=30, alpha=0.7, label="Failed")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Number of machines")
    ax.legend()
    fig.tight_layout()
    return fig


def failure_by_type_bar(df):
    """Chart 2: how many machines failed in each quality type."""
    counts = df.groupby(["Type", "Machine failure"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[0, 1], fill_value=0)
    labels = [TYPE_LABELS.get(t, str(t)) for t in counts.index]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - 0.2 for i in x], counts[0], width=0.4, label="Healthy")
    ax.bar([i + 0.2 for i in x], counts[1], width=0.4, label="Failed")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_title("Healthy vs Failed Machines by Type")
    ax.set_xlabel("Product quality type")
    ax.set_ylabel("Number of machines")
    ax.legend()
    fig.tight_layout()
    return fig


def scatter(df, x_col, y_col):
    """Chart 3: relation between two columns, coloured by failure."""
    fig, ax = plt.subplots(figsize=(6, 4))
    healthy = df[df["Machine failure"] == 0]
    failed = df[df["Machine failure"] == 1]
    ax.scatter(healthy[x_col], healthy[y_col], s=8, alpha=0.4, label="Healthy")
    ax.scatter(failed[x_col], failed[y_col], s=14, alpha=0.9, color="red", label="Failed")
    ax.set_title(f"{y_col} vs {x_col}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.legend()
    fig.tight_layout()
    return fig


def correlation_heatmap(corr):
    """Chart 4: how strongly the columns are related."""
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Correlation")
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return fig


def confusion_matrix_chart(cm):
    """Chart 5: model correct and wrong predictions."""
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Healthy", "Failed"])
    ax.set_yticklabels(["Healthy", "Failed"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig