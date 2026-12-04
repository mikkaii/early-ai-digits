import numpy as np


class MultiClassPerceptron:
    """
    Averaged Multi-Class Perceptron implemented using only standard Python and NumPy.
    Maintains one weight vector w_c and bias b_c per digit class c in {0..9},
    averaging weights across all training steps to prevent boundary oscillation.
    """

    def __init__(self, num_classes=10, learning_rate=0.1, epochs=40, seed=42):
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed
        self.weights = None
        self.biases = None

    def fit(self, x_train, y_train):
        rng = np.random.default_rng(self.seed)
        num_samples, height, width = x_train.shape
        num_features = height * width
        x_flat = x_train.reshape(num_samples, num_features)

        w = np.zeros((self.num_classes, num_features), dtype=np.float64)
        b = np.zeros(self.num_classes, dtype=np.float64)

        w_sum = np.zeros_like(w)
        b_sum = np.zeros_like(b)
        step_count = 0

        for epoch in range(self.epochs):
            indices = rng.permutation(num_samples)
            lr = self.learning_rate / (1.0 + 0.05 * epoch)
            errors = 0

            for idx in indices:
                x_vec = x_flat[idx]
                true_label = int(y_train[idx])

                scores = np.dot(w, x_vec) + b
                pred_label = int(np.argmax(scores))

                if pred_label != true_label:
                    w[true_label] += lr * x_vec
                    b[true_label] += lr

                    w[pred_label] -= lr * x_vec
                    b[pred_label] -= lr
                    errors += 1

                w_sum += w
                b_sum += b
                step_count += 1

            if errors == 0:
                break

        self.weights = w_sum / max(step_count, 1)
        self.biases = b_sum / max(step_count, 1)

    def predict_scores(self, x_images):
        num_samples = x_images.shape[0]
        x_flat = x_images.reshape(num_samples, -1)
        return np.dot(x_flat, self.weights.T) + self.biases

    def predict(self, x_images):
        scores = self.predict_scores(x_images)
        return np.argmax(scores, axis=1)

    def explain_prediction(self, image):
        x_vec = image.flatten()
        scores = np.dot(self.weights, x_vec) + self.biases
        pred_class = int(np.argmax(scores))
        pixel_contributions = self.weights[pred_class] * x_vec
        return pred_class, scores, pixel_contributions.reshape(image.shape)