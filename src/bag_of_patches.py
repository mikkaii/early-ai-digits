import numpy as np
from sklearn.cluster import KMeans


class BagOfPatchesClassifier:
    """
    Spatial-Pyramid Bag-of-Patches Classifier:
    1. Extracts local 3x3 patches with row/col coordinates.
    2. Clusters training patches into K 'visual words' via K-Means.
    3. Builds a 2-level spatial pyramid histogram (global + 4 quadrants) so the
       model knows both WHICH stroke occurred and WHERE it appeared.
    4. Classifies test images by cosine similarity to each digit's mean prototype.
    """

    def __init__(self, patch_size=3, num_clusters=64, num_classes=10, random_state=42):
        self.patch_size = patch_size
        self.num_clusters = num_clusters
        self.num_classes = num_classes
        self.random_state = random_state
        self.kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=random_state)
        self.class_prototypes = None

    def _extract_patches_with_coords(self, image):
        h, w = image.shape
        p = self.patch_size
        patches = []
        coords = []
        for r in range(h - p + 1):
            for c in range(w - p + 1):
                patch = image[r : r + p, c : c + p].flatten()
                if np.sum(patch) > 0.05:
                    patches.append(patch)
                    coords.append((r + p / 2.0, c + p / 2.0))
        if len(patches) == 0:
            patches.append(np.zeros(p * p, dtype=np.float64))
            coords.append((h / 2.0, w / 2.0))
        return np.array(patches, dtype=np.float64), coords

    def _image_to_pyramid_histogram(self, image):
        h, w = image.shape
        patches, coords = self._extract_patches_with_coords(image)
        cluster_ids = self.kmeans.predict(patches)

        # 5 regions: [0]=global, [1]=TL, [2]=TR, [3]=BL, [4]=BR
        hists = np.zeros((5, self.num_clusters), dtype=np.float64)
        for cid, (cy, cx) in zip(cluster_ids, coords):
            cid_int = int(cid)
            hists[0, cid_int] += 1.0
            quad_idx = 1 + (2 if cy >= h / 2.0 else 0) + (1 if cx >= w / 2.0 else 0)
            hists[quad_idx, cid_int] += 1.5

        flat_hist = hists.flatten()
        norm = np.linalg.norm(flat_hist) + 1e-12
        return flat_hist / norm

    def fit(self, x_train, y_train):
        all_patches = []
        for img in x_train:
            patches, _ = self._extract_patches_with_coords(img)
            for patch in patches:
                all_patches.append(patch)
        all_patches = np.array(all_patches, dtype=np.float64)

        self.kmeans.fit(all_patches)

        feat_dim = 5 * self.num_clusters
        self.class_prototypes = np.zeros((self.num_classes, feat_dim), dtype=np.float64)
        for c in range(self.num_classes):
            class_imgs = x_train[y_train == c]
            hists = np.zeros((len(class_imgs), feat_dim), dtype=np.float64)
            for i, img in enumerate(class_imgs):
                hists[i] = self._image_to_pyramid_histogram(img)
            mean_hist = np.mean(hists, axis=0)
            self.class_prototypes[c] = mean_hist / (np.linalg.norm(mean_hist) + 1e-12)

    def predict(self, x_images):
        preds = np.zeros(len(x_images), dtype=int)
        for i, img in enumerate(x_images):
            hist = self._image_to_pyramid_histogram(img)
            similarities = np.dot(self.class_prototypes, hist)
            preds[i] = int(np.argmax(similarities))
        return preds

    def explain_prediction(self, image):
        hist = self._image_to_pyramid_histogram(image)
        similarities = np.dot(self.class_prototypes, hist)
        pred_class = int(np.argmax(similarities))
        # Global word contributions (first K entries)
        global_contrib = hist[: self.num_clusters] * self.class_prototypes[pred_class, : self.num_clusters]
        top_words = np.argsort(global_contrib)[::-1][:3]
        return pred_class, similarities, top_words