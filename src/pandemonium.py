import numpy as np


class PandemoniumClassifier:
    """
    Oliver Selfridge's (1959) Pandemonium Cognitive Architecture:
    - Layer 1 (Image Demons)    : Raw pixel intensities.
    - Layer 2 (Feature Demons)  : Named geometric primitive detectors that 'shriek'
                                  in proportion to feature presence in the image.
    - Layer 3 (Cognitive Demons): 10 digit demons (0-9) that weight incoming feature
                                  shrieks according to learned association templates.
    - Layer 4 (Decision Demon)  : Selects the Cognitive Demon shouting the loudest.
    """

    def __init__(self, num_classes=10, learning_rate=0.05, epochs=40, seed=42):
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed
        self.feature_names = [
            "top_horizontal_bar",
            "mid_horizontal_bar",
            "bot_horizontal_bar",
            "left_vertical_stroke",
            "center_vertical_stroke",
            "right_vertical_stroke",
            "main_diagonal_slash",
            "anti_diagonal_slash",
            "center_cavity_loop",
            "upper_loop_enclosure",
            "lower_loop_enclosure",
            "top_left_ink",
            "top_right_ink",
            "bot_left_ink",
            "bot_right_ink",
            "horizontal_symmetry",
            "vertical_symmetry",
            "total_ink_density",
        ]
        self.cognitive_weights = None
        self.cognitive_biases = None

    def extract_feature_shrieks(self, image):
        """
        Layer 2: Each Feature Demon inspects the Image Demons and emits a shriek in [0, 1].
        Works cleanly on any 2D image resolution (e.g. 8x8 or 28x28).
        """
        h, w = image.shape
        r_third = max(1, h // 3)
        c_third = max(1, w // 3)
        r_mid = h // 2
        c_mid = w // 2

        # 1-3: Horizontal bar demons (top, middle, bottom)
        top_bar = np.mean(image[:r_third, :])
        mid_bar = np.mean(image[r_mid - 1 : r_mid + 1, :])
        bot_bar = np.mean(image[h - r_third :, :])

        # 4-6: Vertical stroke demons (left, center, right)
        left_vert = np.mean(image[:, :c_third])
        center_vert = np.mean(image[:, c_mid - 1 : c_mid + 1])
        right_vert = np.mean(image[:, w - c_third :])

        # 7-8: Diagonal stroke demons (\ and /)
        main_diag_vals = []
        anti_diag_vals = []
        for idx in range(min(h, w)):
            main_diag_vals.append(image[idx, idx])
            anti_diag_vals.append(image[idx, w - 1 - idx])
        main_diag = np.mean(main_diag_vals)
        anti_diag = np.mean(anti_diag_vals)

        # 9-11: Loop / cavity demons (bright ring surrounding a dark hollow center)
        border_ring = (top_bar + bot_bar + left_vert + right_vert) / 4.0
        center_hole = np.mean(image[r_third : h - r_third, c_third : w - c_third])
        center_cavity = np.clip(border_ring - center_hole + 0.3, 0.0, 1.0)

        upper_hole = np.mean(image[1:r_mid, c_third : w - c_third])
        upper_ring = (top_bar + mid_bar + left_vert + right_vert) / 4.0
        upper_loop = np.clip(upper_ring - upper_hole + 0.3, 0.0, 1.0)

        lower_hole = np.mean(image[r_mid : h - 1, c_third : w - c_third])
        lower_ring = (mid_bar + bot_bar + left_vert + right_vert) / 4.0
        lower_loop = np.clip(lower_ring - lower_hole + 0.3, 0.0, 1.0)

        # 12-15: Quadrant ink density demons
        tl_ink = np.mean(image[:r_mid, :c_mid])
        tr_ink = np.mean(image[:r_mid, c_mid:])
        bl_ink = np.mean(image[r_mid:, :c_mid])
        br_ink = np.mean(image[r_mid:, c_mid:])

        # 16-17: Symmetry demons
        horiz_sym = 1.0 - np.mean(np.abs(image - np.fliplr(image)))
        vert_sym = 1.0 - np.mean(np.abs(image - np.flipud(image)))

        # 18: Overall stroke density
        total_ink = np.mean(image)

        shrieks = np.array(
            [
                top_bar,
                mid_bar,
                bot_bar,
                left_vert,
                center_vert,
                right_vert,
                main_diag,
                anti_diag,
                center_cavity,
                upper_loop,
                lower_loop,
                tl_ink,
                tr_ink,
                bl_ink,
                br_ink,
                horiz_sym,
                vert_sym,
                total_ink,
            ],
            dtype=np.float64,
        )
        return shrieks

    def _featurize_batch(self, x_images):
        num_samples = len(x_images)
        num_feats = len(self.feature_names)
        shriek_matrix = np.zeros((num_samples, num_feats), dtype=np.float64)
        for i in range(num_samples):
            shriek_matrix[i] = self.extract_feature_shrieks(x_images[i])
        return shriek_matrix

    def fit(self, x_train, y_train):
        """
        Trains Layer 3 Cognitive Demon attention weights over the Feature Demon shrieks.
        """
        rng = np.random.default_rng(self.seed)
        shriek_matrix = self._featurize_batch(x_train)
        num_samples, num_feats = shriek_matrix.shape

        self.cognitive_weights = rng.normal(0.0, 0.05, size=(self.num_classes, num_feats))
        self.cognitive_biases = np.zeros(self.num_classes, dtype=np.float64)

        for _ in range(self.epochs):
            indices = rng.permutation(num_samples)
            for idx in indices:
                f_vec = shriek_matrix[idx]
                true_digit = int(y_train[idx])

                shouts = np.dot(self.cognitive_weights, f_vec) + self.cognitive_biases
                pred_digit = int(np.argmax(shouts))

                if pred_digit != true_digit:
                    self.cognitive_weights[true_digit] += self.learning_rate * f_vec
                    self.cognitive_biases[true_digit] += self.learning_rate

                    self.cognitive_weights[pred_digit] -= self.learning_rate * f_vec
                    self.cognitive_biases[pred_digit] -= self.learning_rate

    def predict(self, x_images):
        shriek_matrix = self._featurize_batch(x_images)
        shouts = np.dot(shriek_matrix, self.cognitive_weights.T) + self.cognitive_biases
        return np.argmax(shouts, axis=1)

    def explain_decision(self, image):
        """
        Full Pandemonium audit trail:
        - Active Feature Demon shrieks
        - Cognitive Demon shout scores for all 10 digits
        - Top 4 geometric features driving the Decision Demon's choice
        """
        shrieks = self.extract_feature_shrieks(image)
        cognitive_shouts = np.dot(self.cognitive_weights, shrieks) + self.cognitive_biases
        winner = int(np.argmax(cognitive_shouts))

        contributions = self.cognitive_weights[winner] * shrieks
        ranked_idx = np.argsort(contributions)[::-1]
        top_reasons = []
        for idx in ranked_idx[:4]:
            top_reasons.append(
                (self.feature_names[idx], float(shrieks[idx]), float(contributions[idx]))
            )
        return winner, cognitive_shouts, top_reasons