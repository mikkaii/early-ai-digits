import numpy as np


class MultiClassPerceptron:
    """
    Rosenblatt (1958) Multi-Class Perceptron implemented using only standard Python and NumPy.
    Maintains one weight vector w_c and bias b_c per digit class c in {0..9}.
    """

    def __init__(self, num_classes=10, learning_rate=0.05, epochs=30, seed=42):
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

        self.weights = rng.normal(0.0, 0.01, size=(self.num_classes, num_features))
        self.biases = np.zeros(self.num_classes, dtype=np.float64)

        for epoch in range(self.epochs):
            indices = rng.permutation(num_samples)
            errors = 0

            for idx in indices:
                x_vec = x_flat[idx]
                true_label = int(y_train[idx])

                # Compute raw activation scores for all 10 classes
                scores = np.dot(self.weights, x_vec) + self.biases
                pred_label = int(np.argmax(scores))

                # Classic perceptron update on misclassification
                if pred_label != true_label:
                    self.weights[true_label] += self.learning_rate * x_vec
                    self.biases[true_label] += self.learning_rate

                    self.weights[pred_label] -= self.learning_rate * x_vec
                    self.biases[pred_label] -= self.learning_rate
                    errors += 1

            if errors == 0:
                break

    def predict_scores(self, x_images):
        num_samples = x_images.shape[0]
        x_flat = x_images.reshape(num_samples, -1)
        return np.dot(x_flat, self.weights.T) + self.biases

    def predict(self, x_images):
        scores = self.predict_scores(x_images)
        return np.argmax(scores, axis=1)

    def explain_prediction(self, image):
        """Returns class activations and the top positive/negative pixel contributors."""
        x_vec = image.flatten()
        scores = np.dot(self.weights, x_vec) + self.biases
        pred_class = int(np.argmax(scores))
        pixel_contributions = self.weights[pred_class] * x_vec
        return pred_class, scores, pixel_contributions.reshape(image.shape)