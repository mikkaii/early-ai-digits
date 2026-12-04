import tkinter as tk
from tkinter import ttk
import numpy as np

from data_loader import load_digit_dataset
from perceptron import MultiClassPerceptron
from bag_of_patches import BagOfPatchesClassifier
from pandemonium import PandemoniumClassifier


class InteractiveDigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("1950s AI Digit Classifier — Interactive Drawing Pad")
        self.root.resizable(False, False)

        # Canvas dimensions: 240x240 drawing grid (30x scale of 8x8)
        self.canvas_size = 240
        self.grid_size = 8
        self.hi_res = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float64)
        self.last_x = None
        self.last_y = None

        self._train_models()
        self._build_ui()

    def _train_models(self):
        x_train, _, y_train, _ = load_digit_dataset(name="digits", test_size=0.2, random_state=42)

        self.perceptron = MultiClassPerceptron(num_classes=10, learning_rate=0.05, epochs=35, seed=42)
        self.perceptron.fit(x_train, y_train)

        self.bag_of_patches = BagOfPatchesClassifier(
            patch_size=3, num_clusters=36, num_classes=10, random_state=42
        )
        self.bag_of_patches.fit(x_train, y_train)

        self.pandemonium = PandemoniumClassifier(
            num_classes=10, reg_lambda=1.0
        )
        self.pandemonium.fit(x_train, y_train)

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=14)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left Panel: Drawing Canvas & 8x8 Downsampled Preview
        left_frame = ttk.Frame(main_frame)
        left_frame.grid(row=0, column=0, padx=(0, 16), sticky="n")

        ttk.Label(left_frame, text="Draw a Digit (0–9)", font=("Segoe UI", 11, "bold")).pack(pady=(0, 6))

        self.draw_canvas = tk.Canvas(
            left_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            cursor="crosshair",
            highlightthickness=1,
            highlightbackground="#64748b",
        )
        self.draw_canvas.pack()
        self.draw_canvas.bind("<Button-1>", self._start_stroke)
        self.draw_canvas.bind("<B1-Motion>", self._draw_stroke)
        self.draw_canvas.bind("<ButtonRelease-1>", self._end_stroke)

        btn_frame = ttk.Frame(left_frame)
        btn_frame.pack(fill=tk.X, pady=(8, 12))

        ttk.Button(btn_frame, text="Predict Digit", command=self.run_predictions).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(btn_frame, text="Clear Pad", command=self.clear_canvas).pack(
            side=tk.RIGHT, expand=True, fill=tk.X, padx=(4, 0)
        )

        ttk.Label(left_frame, text="Centered 8x8 Model Input", font=("Segoe UI", 9, "bold")).pack()
        self.preview_canvas = tk.Canvas(
            left_frame,
            width=112,
            height=112,
            bg="black",
            highlightthickness=1,
            highlightbackground="#64748b",
        )
        self.preview_canvas.pack(pady=(4, 0))
        self._render_preview(np.zeros((8, 8)))

        # Right Panel: Live Predictions & Decision Trace Output
        right_frame = ttk.Frame(main_frame)
        right_frame.grid(row=0, column=1, sticky="nsew")

        ttk.Label(
            right_frame,
            text="Model Predictions & Decision Audit Trail",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        # Summary prediction cards
        cards_frame = ttk.Frame(right_frame)
        cards_frame.pack(fill=tk.X, pady=(0, 10))

        self.pred_vars = {
            "Perceptron": tk.StringVar(value="—"),
            "Bag of Patches": tk.StringVar(value="—"),
            "Pandemonium": tk.StringVar(value="—"),
        }

        for col_idx, (model_name, var) in enumerate(self.pred_vars.items()):
            card = ttk.LabelFrame(cards_frame, text=model_name, padding=8)
            card.grid(row=0, column=col_idx, padx=4, sticky="ew")
            cards_frame.columnconfigure(col_idx, weight=1)
            ttk.Label(card, textvariable=var, font=("Segoe UI", 22, "bold"), anchor="center").pack()

        # Detailed trace box
        ttk.Label(right_frame, text="Step-by-Step Decision Trace:", font=("Segoe UI", 9, "bold")).pack(
            anchor="w"
        )
        self.trace_text = tk.Text(
            right_frame,
            width=54,
            height=18,
            font=("Consolas", 9),
            bg="#0f172a",
            fg="#e2e8f0",
            padx=10,
            pady=8,
            state=tk.DISABLED,
        )
        self.trace_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

    def _start_stroke(self, event):
        self.last_x = event.x
        self.last_y = event.y
        self._paint_point(event.x, event.y)

    def _draw_stroke(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.draw_canvas.create_line(
                self.last_x,
                self.last_y,
                event.x,
                event.y,
                width=20,
                fill="white",
                capstyle=tk.ROUND,
                smooth=True,
            )
            # Rasterize line onto the NumPy array
            steps = max(abs(event.x - self.last_x), abs(event.y - self.last_y), 1)
            for s in range(steps + 1):
                t = s / steps
                ix = int(round(self.last_x + t * (event.x - self.last_x)))
                iy = int(round(self.last_y + t * (event.y - self.last_y)))
                self._paint_point(ix, iy)

        self.last_x = event.x
        self.last_y = event.y

    def _end_stroke(self, _event):
        self.last_x = None
        self.last_y = None
        self.run_predictions()

    def _paint_point(self, cx, cy, radius=10):
        x0 = max(0, cx - radius)
        x1 = min(self.canvas_size, cx + radius + 1)
        y0 = max(0, cy - radius)
        y1 = min(self.canvas_size, cy + radius + 1)

        for y in range(y0, y1):
            for x in range(x0, x1):
                dist_sq = (x - cx) ** 2 + (y - cy) ** 2
                if dist_sq <= radius ** 2:
                    # Soft brush falloff to mimic anti-aliased ink
                    intensity = max(0.0, 1.0 - (dist_sq / (radius ** 2)) * 0.45)
                    if intensity > self.hi_res[y, x]:
                        self.hi_res[y, x] = intensity

    def _preprocess_to_8x8(self):
        """
        Crops the drawn bounding box, centers by center-of-mass inside a padded square,
        and block-averages down to an 8x8 image matching the training distribution.
        """
        ys, xs = np.where(self.hi_res > 0.05)
        if len(xs) == 0 or len(ys) == 0:
            return np.zeros((8, 8), dtype=np.float64)

        min_x, max_x = xs.min(), xs.max()
        min_y, max_y = ys.min(), ys.max()
        crop = self.hi_res[min_y : max_y + 1, min_x : max_x + 1]

        # Pad into a square with ~22% margin
        h, w = crop.shape
        side = max(int(max(h, w) * 1.28), 8)
        square = np.zeros((side, side), dtype=np.float64)

        offset_y = (side - h) // 2
        offset_x = (side - w) // 2
        square[offset_y : offset_y + h, offset_x : offset_x + w] = crop

        # Shift so ink center-of-mass sits at the exact center of the square
        mass = np.sum(square) + 1e-12
        grid_y, grid_x = np.indices((side, side))
        com_y = np.sum(grid_y * square) / mass
        com_x = np.sum(grid_x * square) / mass
        shift_y = int(round((side / 2.0) - com_y))
        shift_x = int(round((side / 2.0) - com_x))
        square = np.roll(square, shift=(shift_y, shift_x), axis=(0, 1))

        # Downsample square to 8x8 via area averaging
        small = np.zeros((8, 8), dtype=np.float64)
        for r in range(8):
            r0 = int(round(r * side / 8.0))
            r1 = max(r0 + 1, int(round((r + 1) * side / 8.0)))
            for c in range(8):
                c0 = int(round(c * side / 8.0))
                c1 = max(c0 + 1, int(round((c + 1) * side / 8.0)))
                small[r, c] = np.mean(square[r0:r1, c0:c1])

        peak = np.max(small)
        if peak > 0:
            small = np.clip((small / peak) ** 0.85, 0.0, 1.0)
        return small

    def _render_preview(self, img_8x8):
        self.preview_canvas.delete("all")
        cell = 112 / 8.0
        for r in range(8):
            for c in range(8):
                val = int(np.clip(img_8x8[r, c] * 255, 0, 255))
                hex_color = f"#{val:02x}{val:02x}{val:02x}"
                self.preview_canvas.create_rectangle(
                    c * cell,
                    r * cell,
                    (c + 1) * cell,
                    (r + 1) * cell,
                    fill=hex_color,
                    outline="#1e293b",
                )

    def clear_canvas(self):
        self.draw_canvas.delete("all")
        self.hi_res.fill(0.0)
        self._render_preview(np.zeros((8, 8)))
        for var in self.pred_vars.values():
            var.set("—")
        self._set_trace_text("Draw a digit on the black pad to inspect how each model reasons.")

    def _set_trace_text(self, content):
        self.trace_text.config(state=tk.NORMAL)
        self.trace_text.delete("1.0", tk.END)
        self.trace_text.insert(tk.END, content)
        self.trace_text.config(state=tk.DISABLED)

    def run_predictions(self):
        img_8x8 = self._preprocess_to_8x8()
        self._render_preview(img_8x8)

        if np.max(img_8x8) <= 0.0:
            return

        # 1. Pure NumPy Perceptron
        p_pred, p_scores, _ = self.perceptron.explain_prediction(img_8x8)
        sorted_p = np.argsort(p_scores)[::-1]
        p_runner_up = sorted_p[1]

        # 2. Bag of Patches
        b_pred, b_sims, top_words = self.bag_of_patches.explain_prediction(img_8x8)
        sorted_b = np.argsort(b_sims)[::-1]
        b_runner_up = sorted_b[1]

        # 3. Pandemonium Architecture
        d_pred, d_shouts, top_reasons = self.pandemonium.explain_decision(img_8x8)
        sorted_d = np.argsort(d_shouts)[::-1]
        d_runner_up = sorted_d[1]

        self.pred_vars["Perceptron"].set(str(p_pred))
        self.pred_vars["Bag of Patches"].set(str(b_pred))
        self.pred_vars["Pandemonium"].set(str(d_pred))

        lines = [
            f"[1] PURE NUMPY PERCEPTRON -> Predicted: {p_pred}",
            f"    Winning score : {p_scores[p_pred]:+.3f} (runner-up '{p_runner_up}': {p_scores[p_runner_up]:+.3f})",
            "",
            f"[2] BAG OF PATCHES (3x3 K-MEANS) -> Predicted: {b_pred}",
            f"    Cosine sim    : {b_sims[b_pred]:.3f} (runner-up '{b_runner_up}': {b_sims[b_runner_up]:.3f})",
            f"    Top stroke cluster IDs: {list(top_words)}",
            "",
            f"[3] PANDEMONIUM ARCHITECTURE -> Predicted: {d_pred}",
            f"    Loudest Demon : '{d_pred}' ({d_shouts[d_pred]:+.3f}) vs '{d_runner_up}' ({d_shouts[d_runner_up]:+.3f})",
            "    Top Feature Demon Shrieks Driving Decision:",
        ]
        for feat_name, shriek_val, evidence in top_reasons:
            lines.append(f"      * {feat_name:<22} shriek={shriek_val:.2f} | ev={evidence:+.3f}")

        self._set_trace_text("\n".join(lines))


def main():
    root = tk.Tk()
    app = InteractiveDigitApp(root)
    app.clear_canvas()
    root.mainloop()


if __name__ == "__main__":
    main()