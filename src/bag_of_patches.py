import numpy as np
from sklearn.cluster import KMeans


class BagOfPatchesClassifier:
    """
    Visual Bag-of-Words / Patch Clustering Classifier:
    1. Extracts local (patch_size x patch_size) patches across each digit image.
    2. Clusters training patches into K 'visual words' (stroke primitives) via K-Means.
    3. Represents each image as a normalized histogram over the K visual words.
    4. Classifies test images by cosine similarity to each digit's mean histogram.
    """

    def __init__(self, patch_size=3, num_clusters=32, num_classes=10, random_state=42):
        self.patch_size = patch_size
        self.num_clusters = num_clusters
        self.num_classes = num_classes
        self.random_state = random_state
        self.kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=random_state)
        self.class_prototypes = None

    def _extract_patches(self, image):
        h, w = image.shape
        p = self.patch_size
        patches = []
        for r in range(h - p + 1):
            for c in range(w - p + 1):
                patch = image[r : r + p, c : c + p].flatten()
                # Skip completely empty background patches so codebook captures strokes
                if np.sum(patch) > 0.05:
                    patches.append(patch)
        if len(patches) == 0:
            patches.append(np.zeros(p * p, dtype=np.float64))
        return np.array(patches, dtype=np.float64)

    def _image_to_histogram(self, image):
        patches = self._extract_patches(image)
        cluster_ids = self.kmeans.predict(patches)
        hist = np.zeros(self.num_clusters, dtype=np.float64)
        for cid in cluster_ids:
            hist[int(cid)] += 1.0
        norm = np.linalg.norm(hist) + 1e-12
        return hist / norm

    def fit(self, x_train, y_train):
        all_patches = []
        for img in x_train:
            patches = self._extract_patches(img)
            for patch in patches:
                all_patches.append(patch)
        all_patches = np.array(all_patches, dtype=np.float64)

        self.kmeans.fit(all_patches)

        # Compute normalized mean histogram prototype per digit class
        self.class_prototypes = np.zeros((self.num_classes, self.num_clusters), dtype=np.float64)
        for c in range(self.num_classes):
            class_imgs = x_train[y_train == c]
            hists = np.zeros((len(class_imgs), self.num_clusters), dtype=np.float64)
            for i, img in enumerate(class_imgs):
                hists[i] = self._image_to_histogram(img)
            mean_hist = np.mean(hists, axis=0)
            self.class_prototypes[c] = mean_hist / (np.linalg.norm(mean_hist) + 1e-12)

    def predict(self, x_images):
        preds = np.zeros(len(x_images), dtype=int)
        for i, img in enumerate(x_images):
            hist = self._image_to_histogram(img)
            similarities = np.dot(self.class_prototypes, hist)
            preds[i] = int(np.argmax(similarities))
        return preds

    def explain_prediction(self, image):
        hist = self._image_to_histogram(image)
        similarities = np.dot(self.class_prototypes, hist)
        pred_class = int(np.argmax(similarities))
        # Which visual words contributed most to this class match?
        word_contributions = hist * self.class_prototypes[pred_class]
        top_words = np.argsort(word_contributions)[::-1][:3]
        return pred_class, similarities, top_words