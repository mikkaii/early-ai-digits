import os
import time
import numpy as np
import matplotlib.pyplot as plt

from data_loader import load_digit_dataset
from perceptron import MultiClassPerceptron
from bag_of_patches import BagOfPatchesClassifier
from pandemonium import PandemoniumClassifier


def evaluate_model(name, model, x_train, y_train, x_test, y_test):
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    preds = model.predict(x_test)
    acc = np.mean(preds == y_test) * 100.0
    return acc, train_ms, preds


def save_visual_report(
    accuracies,
    perceptron,
    patch_clf,
    pandemonium,
    sample_img,
    true_label,
    out_path="results/comparison_and_traces.png",
):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("1950s AI Architectures on Handwritten Digit Classification", fontsize=14, fontweight="bold")

    # 1. Model Accuracy Comparison
    names = list(accuracies.keys())
    vals = [accuracies[k] for k in names]
    colors = ["#2b5c8f", "#388e3c", "#d97706"]
    bars = axes[0, 0].bar(names, vals, color=colors, width=0.55)
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].set_ylabel("Test Accuracy (%)")
    axes[0, 0].set_title("Classification Accuracy Comparison")
    for bar, v in zip(bars, vals):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold")

    # 2. Perceptron Learned Weight Template for the Sample Digit
    p_pred, _, contrib_map = perceptron.explain_prediction(sample_img)
    im1 = axes[0, 1].imshow(perceptron.weights[p_pred].reshape(sample_img.shape), cmap="RdBu_r")
    axes[0, 1].set_title(f"Perceptron Weight Template (Predicted: {p_pred}, True: {true_label})")
    axes[0, 1].axis("off")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    # 3. Bag of Patches: Top 16 Learned Stroke Primitives (Visual Words)
    centroids = patch_clf.kmeans.cluster_centers_
    p_size = patch_clf.patch_size
    grid = np.zeros((4 * p_size, 4 * p_size))
    for idx in range(min(16, len(centroids))):
        r = (idx // 4) * p_size
        c = (idx % 4) * p_size
        grid[r : r + p_size, c : c + p_size] = centroids[idx].reshape(p_size, p_size)
    axes[1, 0].imshow(grid, cmap="Greys")
    axes[1, 0].set_title(f"Bag of Patches: Learned {p_size}x{p_size} Stroke Codebook")
    axes[1, 0].axis("off")

    # 4. Pandemonium: Cognitive Demon Shout Levels for the Sample Image
    winner, shouts, _ = pandemonium.explain_decision(sample_img)
    digit_labels = [str(d) for d in range(10)]
    bar_colors = ["#d97706" if d == winner else "#94a3b8" for d in range(10)]
    axes[1, 1].bar(digit_labels, shouts, color=bar_colors)
    axes[1, 1].set_title(f"Pandemonium Cognitive Demon Shouts (Winner: {winner})")
    axes[1, 1].set_xlabel("Digit Cognitive Demon")
    axes[1, 1].set_ylabel("Weighted Shriek Evidence")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    os.makedirs("results", exist_ok=True)
    x_train, x_test, y_train, y_test = load_digit_dataset(name="digits", test_size=0.2, random_state=42)

    perceptron = MultiClassPerceptron(num_classes=10, learning_rate=0.05, epochs=35, seed=42)
    bag_of_patches = BagOfPatchesClassifier(patch_size=3, num_clusters=36, num_classes=10, random_state=42)
    pandemonium = PandemoniumClassifier(num_classes=10, learning_rate=0.05, epochs=50, seed=42)

    acc_p, time_p, _ = evaluate_model("Perceptron", perceptron, x_train, y_train, x_test, y_test)
    acc_b, time_b, _ = evaluate_model("Bag of Patches", bag_of_patches, x_train, y_train, x_test, y_test)
    acc_d, time_d, _ = evaluate_model("Pandemonium", pandemonium, x_train, y_train, x_test, y_test)

    print("=== CLASSICAL AI DIGIT CLASSIFICATION BENCHMARK ===")
    print(f"Dataset: {len(x_train)} train / {len(x_test)} test images ({x_train.shape[1]}x{x_train.shape[2]} pixels)\n")
    print(f"1. Pure NumPy Perceptron     : {acc_p:6.2f}% accuracy ({time_p:6.1f} ms)")
    print(f"2. Bag of Patches (K-Means)  : {acc_b:6.2f}% accuracy ({time_b:6.1f} ms)")
    print(f"3. Pandemonium Architecture  : {acc_d:6.2f}% accuracy ({time_d:6.1f} ms)")

    # Traceable decision audit on a single test digit
    sample_idx = 0
    sample_img = x_test[sample_idx]
    true_label = int(y_test[sample_idx])

    print(f"\n=== DECISION TRACE FOR TEST SAMPLE #{sample_idx} (TRUE DIGIT: {true_label}) ===")

    p_pred, p_scores, _ = perceptron.explain_prediction(sample_img)
    print(f"\n[Perceptron] Predicted: {p_pred} | Margin over runner-up: {np.sort(p_scores)[-1] - np.sort(p_scores)[-2]:.3f}")

    b_pred, b_sims, top_words = bag_of_patches.explain_prediction(sample_img)
    print(f"[Bag of Patches] Predicted: {b_pred} (cosine sim = {b_sims[b_pred]:.3f}) | Dominant visual word IDs: {list(top_words)}")

    d_pred, _, top_reasons = pandemonium.explain_decision(sample_img)
    print(f"[Pandemonium] Decision Demon selected Cognitive Demon '{d_pred}' based on top Feature Demon shrieks:")
    for feat_name, shriek_val, evidence in top_reasons:
        print(f"   - {feat_name:<24}: shriek={shriek_val:.2f}, weighted_evidence={evidence:+.3f}")

    accuracies = {
        "Perceptron\n(Pure NumPy)": acc_p,
        "Bag of Patches\n(Clustering)": acc_b,
        "Pandemonium\n(1959 Demons)": acc_d,
    }
    save_visual_report(
        accuracies,
        perceptron,
        bag_of_patches,
        pandemonium,
        sample_img,
        true_label,
        "results/comparison_and_traces.png",
    )
    print("\nSaved visual benchmark and decision trace plot to results/comparison_and_traces.png")


if __name__ == "__main__":
    main()