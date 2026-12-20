"""Task-specific motion predictor over a frozen V-JEPA 2.1 spatial encoder."""

import base64
import math
import random

SIDE = 32
CONTEXT = 4
FUTURE = 2
CHOICES = 3
GRID = 24


def cases(count, seed, training=False):
    """Generate labeled constant, accelerating and turning trajectories."""
    rng = random.Random(seed)
    for index in range(count):
        family = ("constant", "acceleration", "turn")[index % 3]
        if family == "constant":
            speed = (rng.randint(2, 4), rng.randint(0, 1))
            acceleration = (0, 0)
            alternatives = ((1, 0), (-1, 0))
        elif family == "acceleration":
            speed = (rng.randint(2, 4), rng.randint(0, 1))
            acceleration = (rng.randint(1, 2), 0)
            alternatives = ((0, 0), (-1, 0))
        else:
            speed = (rng.randint(2, 4), rng.randint(0, 1))
            acceleration = (-1, rng.randint(1, 2))
            alternatives = ((0, 0), (1, -1))

        direction_x = rng.choice((-1, 1))
        direction_y = rng.choice((-1, 1))
        swap = rng.choice((False, True))
        radius = rng.randint(1, 3)
        background = bytes(rng.randrange(8, 76) for _ in range(3))
        foreground = bytes(rng.randrange(145, 256) for _ in range(3))

        def point(step, change):
            x = (step * speed[0] + change[0] * step * (step + 1) // 2) * direction_x
            y = (step * speed[1] + change[1] * step * (step + 1) // 2) * direction_y
            return (y, x) if swap else (x, y)

        prefix = [point(step, acceleration) for step in range(-3, 1)]
        futures = [[point(step, change) for step in (1, 2)]
                   for change in (acceleration, *alternatives)]
        points = prefix + [p for future in futures for p in future]
        origin = tuple(
            rng.randint(radius - min(p[axis] for p in points),
                        SIDE - radius - 1 - max(p[axis] for p in points))
            for axis in (0, 1)
        )

        def absolute(relative):
            return [(x + origin[0], y + origin[1]) for x, y in relative]

        def encode(centers):
            return base64.b64encode(b"".join(
                foreground if (col - x)**2 + (row - y)**2 <= radius**2 else background
                for x, y in centers
                for row in range(SIDE) for col in range(SIDE)
            )).decode("ascii")

        context = absolute(prefix)
        correct_future = absolute(futures[0])
        options = [(i == 0, encode(absolute(future))) for i, future in enumerate(futures)]
        rng.shuffle(options)
        case = {
            "id": f"dynamics-{seed}-{family}-{index}",
            "expected": next(i for i, (correct, _) in enumerate(options) if correct),
            "problem": {
                "context_rgb32": encode(context),
                "continuations_rgb32": [encoded for _, encoded in options],
            },
        }
        if training:
            case["training_centers"] = context + correct_future
        yield case


class MotionSpecialist:
    """Learn a spatial readout and predict future object-position embeddings."""

    def __init__(self, backbone):
        self.torch = backbone.torch
        self.encoder = backbone.encoder
        self.device = backbone.device
        self.model_id = f"{backbone.model_id}+motion-head"
        axis = (self.torch.arange(GRID, device=self.device) + 0.5) * SIDE / GRID - 0.5
        ys, xs = self.torch.meshgrid(axis, axis, indexing="ij")
        self.grid = self.torch.stack([xs.flatten(), ys.flatten()], dim=1)
        self.readout = None
        self.forecaster = None

    def decode(self, encoded, frames):
        data = base64.b64decode(encoded, validate=True)
        if len(data) != frames * SIDE * SIDE * 3:
            raise ValueError("invalid frame count or size")
        return self.torch.frombuffer(bytearray(data), dtype=self.torch.uint8).reshape(
            frames, SIDE, SIDE, 3
        )

    def features(self, rgb):
        from torch.nn import functional as F

        frames = rgb.permute(0, 3, 1, 2).to(self.device, dtype=self.torch.float32) / 255
        frames = F.interpolate(frames, size=(384, 384), mode="bilinear", align_corners=False)
        mean = frames.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = frames.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        tokens = self.encoder(((frames - mean) / std).unsqueeze(2))
        if tokens.shape[1] != GRID * GRID:
            raise RuntimeError(f"unexpected image token grid {tokens.shape}")
        return self.torch.cat((tokens, self.torch.ones_like(tokens[..., :1])), dim=-1)

    def positions(self, features):
        scores = features @ self.readout
        values, indices = scores.topk(16, dim=-1)
        weights = (values * 12).softmax(dim=-1)
        return (weights[..., None] * self.grid[indices]).sum(dim=-2)

    def design(self, prefix):
        offset = (prefix[:, :-1] - prefix[:, -1:]).flatten(1) / SIDE
        return self.torch.cat((offset, self.torch.ones_like(offset[:, :1])), dim=-1)

    def fit(self, training_cases):
        torch = self.torch
        gram = rhs = None
        with torch.inference_mode():
            for case in training_cases:
                problem = case["problem"]
                frames = torch.cat((
                    self.decode(problem["context_rgb32"], CONTEXT),
                    self.decode(problem["continuations_rgb32"][case["expected"]], FUTURE),
                ))
                features = self.features(frames)
                centers = torch.tensor(case["training_centers"], device=self.device)
                labels = ((self.grid[None] - centers[:, None]).square().sum(dim=-1) / -4.5).exp()
                design = features.flatten(0, 1)
                x = design.T @ design
                y = design.T @ labels.flatten()
                gram = x if gram is None else gram + x
                rhs = y if rhs is None else rhs + y
            if gram is None or rhs is None:
                raise ValueError("empty motion training set")
            ridge = 0.002 * gram.diagonal().mean()
            self.readout = torch.linalg.solve(gram + ridge * torch.eye(len(gram), device=self.device), rhs)

            x_rows, y_rows = [], []
            for case in training_cases:
                problem = case["problem"]
                frames = torch.cat((
                    self.decode(problem["context_rgb32"], CONTEXT),
                    self.decode(problem["continuations_rgb32"][case["expected"]], FUTURE),
                ))
                positions = self.positions(self.features(frames))
                prefix = positions[:CONTEXT].unsqueeze(0)
                x_rows.append(self.design(prefix)[0])
                y_rows.append((positions[CONTEXT:] - prefix[0, -1]).flatten() / SIDE)
            x, y = torch.stack(x_rows), torch.stack(y_rows)
            ridge = 0.0001 * torch.eye(x.shape[1], device=self.device)
            self.forecaster = torch.linalg.solve(x.T @ x + ridge, x.T @ y)

    def load(self, path):
        state = self.torch.load(path, map_location=self.device, weights_only=True)
        self.readout = state["readout"]
        self.forecaster = state["forecaster"]

    def save(self, path):
        self.torch.save({"readout": self.readout.cpu(), "forecaster": self.forecaster.cpu()}, path)

    def choose(self, problem):
        options = problem["continuations_rgb32"]
        if len(options) != CHOICES:
            raise ValueError("invalid continuation count")
        with self.torch.inference_mode():
            frames = self.torch.cat([
                self.decode(problem["context_rgb32"], CONTEXT),
                *(self.decode(option, FUTURE) for option in options),
            ])
            positions = self.positions(self.features(frames))
            prefix = positions[:CONTEXT].unsqueeze(0)
            prediction = (self.design(prefix) @ self.forecaster).reshape(FUTURE, 2) * SIDE + prefix[0, -1]
            candidates = positions[CONTEXT:].reshape(CHOICES, FUTURE, 2)
            scores = (candidates - prediction).square().mean(dim=(1, 2)).tolist()
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("nonfinite motion score")
        return {
            "answer": {"choice": min(range(CHOICES), key=scores.__getitem__)},
            "certificate": {"latent_distances": scores, "model": self.model_id},
        }
