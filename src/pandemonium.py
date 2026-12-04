import numpy as np


class PandemoniumClassifier:
    """
    Upgraded Oliver Selfridge (1959) Pandemonium Cognitive Architecture:
    - Layer 1 (Image Demons)    : Raw pixel intensities.
    - Layer 2 (Feature Demons)  : 36 named geometric, topological, directional-gradient,
                                  and projection-profile detectors.
    - Layer 3 (Cognitive Demons): 10 digit demons (0-9) whose attention weights are solved
                                  analytically via regularized least-squares association.
    - Layer 4 (Decision Demon)  : Picks the Cognitive Demon shouting the loudest.
    """

    def __init__(self, num_classes=10, reg_lambda=1.0):
        self.num_classes = num_classes
        self.reg_lambda = reg_lambda
        self.feature_names = (
            [f"row_ink_band_{r}" for r in range(8)]
            + [f"col_ink_band_{c}" for c in range(8)]
            + [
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
                "horizontal_edge_energy",
                "vertical_edge_energy",
                "center_of_mass_y",
                "center_of_mass_x",
                "horizontal_symmetry",
                "vertical_symmetry",
                "top_left_ink",
                "top_right_ink",
                "bot_left_ink",
                "bot_right_ink",
            ]
        )
        self.cognitive_weights = None
        self.cognitive_biases = None

    def _resize_to_8x8(self, image):
        if image.shape == (8, 8):
            return image
        h, w = image.shape
        out = np.zeros((8, 8), dtype=np.float64)
        for r in range(8):
            r0 = int(round(r * h / 8.0))
            r1 = max(r0 + 1, int(round((r + 1) * h / 8.0)))
            for c in range(8):
                c0 = int(round(c * w / 8.0))
                c1 = max(c0 + 1, int(round((c + 1) * w / 8.0)))
                out[r, c] = np.mean(image[r0:r1, c0:c1])
        return out

    def extract_feature_shrieks(self, image):
        img = self._resize_to_8x8(image)
        h, w = img.shape

        # 1-16: Row and Column ink projection demons
        row_profiles = np.mean(img, axis=1)
        col_profiles = np.mean(img, axis=0)

        # 17-22: Structural bar & stroke demons
        top_bar = np.mean(img[0:2, :])
        mid_bar = np.mean(img[3:5, :])
        bot_bar = np.mean(img[6:8, :])
        left_vert = np.mean(img[:, 0:3])
        center_vert = np.mean(img[:, 3:5])
        right_vert = np.mean(img[:, 5:8])

        # 23-24: Diagonal stroke demons
        main_diag = np.mean([img[i, i] for i in range(8)])
        anti_diag = np.mean([img[i, 7 - i] for i in range(8)])

        # 25-27: Loop / cavity enclosure demons
        border_ring = (top_bar + bot_bar + left_vert + right_vert) / 4.0
        center_hole = np.mean(img[2:6, 2:6])
        center_cavity = np.clip(border_ring - center_hole + 0.35, 0.0, 1.0)

        upper_hole = np.mean(img[1:4, 2:6])
        upper_ring = (top_bar + mid_bar + left_vert + right_vert) / 4.0
        upper_loop = np.clip(upper_ring - upper_hole + 0.35, 0.0, 1.0)

        lower_hole = np.mean(img[4:7, 2:6])
        lower_ring = (mid_bar + bot_bar + left_vert + right_vert) / 4.0
        lower_loop = np.clip(lower_ring - lower_hole + 0.35, 0.0, 1.0)

        # 28-29: Directional gradient (edge) demons
        horiz_edges = np.mean(np.abs(np.diff(img, axis=0)))
        vert_edges = np.mean(np.abs(np.diff(img, axis=1)))

        # 30-31: Center of mass demons
        total_mass = np.sum(img) + 1e-12
        ys, xs = np.indices((h, w))
        com_y = np.sum(ys * img) / (total_mass * 7.0)
        com_x = np.sum(xs * img) / (total_mass * 7.0)

        # 32-33: Symmetry demons
        horiz_sym = 1.0 - np.mean(np.abs(img - np.fliplr(img)))
        vert_sym = 1.0 - np.mean(np.abs(img - np.flipud(img)))

        # 34-37: Quadrant density demons
        tl_ink = np.mean(img[:4, :4])
        tr_ink = np.mean(img[:4, 4:])
        bl_ink = np.mean(img[4:, :4])
        br_ink = np.mean(img[4:, 4:])

        extra_feats = np.array(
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
                horiz_edges,
                vert_edges,
                com_y,
                com_x,
                horiz_sym,
                vert_sym,
                tl_ink,
                tr_ink,
                bl_ink,
                br_ink,
            ],
            dtype=np.float64,
        )
        return np.concatenate([row_profiles, col_profiles, extra_feats])

    def _featurize_batch(self, x_images):
        num_samples = len(x_images)
        num_feats = len(self.feature_names)
        shriek_matrix = np.zeros((num_samples, num_feats), dtype=np.float64)
        for i in range(num_samples):
            shriek_matrix[i] = self.extract_feature_shrieks(x_images[i])
        return shriek_matrix

    def fit(self, x_train, y_train):
        """
        Solves Layer 3 Cognitive Demon attention weights via Ridge Regression
        over one-hot digit targets so all 10 Cognitive Demons calibrate simultaneously.
        """
        shriek_matrix = self._featurize_batch(x_train)
        num_samples, num_feats = shriek_matrix.shape

        # Augment with bias column
        x_aug = np.hstack([shriek_matrix, np.ones((num_samples, 1), dtype=np.float64)])
        y_onehot = np.zeros((num_samples, self.num_classes), dtype=np.float64)
        for i, label in enumerate(y_train):
            y_onehot[i, int(label)] = 1.0

        reg_eye = self.reg_lambda * np.eye(num_feats + 1, dtype=np.float64)
        reg_eye[-1, -1] = 0.0  # Do not penalize bias

        w_aug = np.linalg.solve(x_aug.T @ x_aug + reg_eye, x_aug.T @ y_onehot)
        self.cognitive_weights = w_aug[:-1, :].T
        self.cognitive_biases = w_aug[-1, :]

    def predict(self, x_images):
        shriek_matrix = self._featurize_batch(x_images)
        shouts = np.dot(shriek_matrix, self.cognitive_weights.T) + self.cognitive_biases
        return np.argmax(shouts, axis=1)

    def explain_decision(self, image):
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