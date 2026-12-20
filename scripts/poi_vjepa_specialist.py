#!/usr/bin/env python3
"""PRISM video specialist adapter, resident V-JEPA worker, and labeled smoke clips."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import random
import sys
from urllib.request import ProxyHandler, Request, build_opener

SIDE = 32
CONTEXT = 4
FUTURE = 2
CHOICES = 3
MAX_BODY = 65_536


def generate_cases(count, seed, alternate_appearance=False):
    rng = random.Random(seed)
    for index in range(count):
        direction = -1 if index % 2 else 1
        horizontal = (index // 2) % 2 == 0
        origin = 16 - direction * rng.randrange(4, 8)
        lane = rng.randrange(8, 24)
        color = bytes(rng.randrange(125, 255) for _ in range(3))
        background = bytes((24, 28, 32))
        if alternate_appearance:
            color = bytes(255 - channel for channel in color)
            background = bytes((224, 220, 216))

        def frame(step):
            position = origin + direction * 2 * step
            x, y = (position, lane) if horizontal else (lane, position)
            return b"".join(
                color if abs(col - x) <= 2 and abs(row - y) <= 2 else background
                for row in range(SIDE) for col in range(SIDE)
            )

        def encode(frames):
            return base64.b64encode(b"".join(frames)).decode("ascii")

        options = [
            (True, encode([frame(4), frame(5)])),
            (False, encode([frame(2), frame(1)])),
            (False, encode([frame(3), frame(3)])),
        ]
        rng.shuffle(options)
        yield {
            "id": f"motion-{seed}-{index}",
            "expected": next(i for i, (correct, _) in enumerate(options) if correct),
            "problem": {
                "context_rgb32": encode(frame(step) for step in range(CONTEXT)),
                "continuations_rgb32": [encoded for _, encoded in options],
            },
        }


def generate_capacity_cases(count, seed):
    """Make three equally plausible continuations with a known motion rule."""
    patterns = (
        ("constant", ((2, 0), (2, 0), (2, 0)),
         (((2, 0), (2, 0)), ((1, 0), (1, 0)), ((3, 0), (3, 0)))),
        ("acceleration", ((1, 0), (2, 0), (3, 0)),
         (((4, 0), (5, 0)), ((3, 0), (3, 0)), ((2, 0), (1, 0)))),
        ("turn", ((4, -1), (3, 0), (2, 1)),
         (((1, 2), (0, 3)), ((2, 1), (2, 1)), ((3, 0), (3, -1)))),
    )
    rng = random.Random(seed)
    for index in range(count):
        family, history, futures = patterns[index % len(patterns)]
        x, y = rng.randrange(13, 18), rng.randrange(13, 18)
        reflect_x, reflect_y = rng.choice((-1, 1)), rng.choice((-1, 1))
        swap = rng.choice((False, True))
        radius = rng.choice((1, 2, 3))
        foreground = bytes(rng.randrange(145, 256) for _ in range(3))
        background = bytes(rng.randrange(8, 76) for _ in range(3))

        def frame(point):
            px, py = point
            px, py = px * reflect_x, py * reflect_y
            cx, cy = (x + py, y + px) if swap else (x + px, y + py)
            return b"".join(
                foreground if (col - cx)**2 + (row - cy)**2 <= radius**2 else background
                for row in range(SIDE) for col in range(SIDE)
            )

        def encode(points):
            return base64.b64encode(b"".join(map(frame, points))).decode("ascii")

        prefix = [(0, 0)]
        for dx, dy in reversed(history):
            px, py = prefix[-1]
            prefix.append((px - dx, py - dy))
        choices = []
        for choice, ((dx, dy), (ex, ey)) in enumerate(futures):
            choices.append((choice == 0, encode([(dx, dy), (dx + ex, dy + ey)])))
        rng.shuffle(choices)
        yield {
            "id": f"capacity-{seed}-{family}-{index}",
            "expected": next(i for i, (correct, _) in enumerate(choices) if correct),
            "problem": {
                "context_rgb32": encode(reversed(prefix)),
                "continuations_rgb32": [encoded for _, encoded in choices],
            },
        }


class VJepa:
    def __init__(self, source, checkpoint, device, variant):
        import torch

        sys.path.insert(0, str(source.resolve()))
        from src.hub.backbones import (
            _clean_backbone_key,
            vjepa2_1_vit_base_384,
            vjepa2_1_vit_large_384,
        )

        self.torch = torch
        self.device = device
        variant_loader, self.model_id = {
            "base": (vjepa2_1_vit_base_384, "V-JEPA-2.1-ViT-B/16"),
            "large": (vjepa2_1_vit_large_384, "V-JEPA-2.1-ViT-L/16"),
        }[variant]
        self.encoder, self.predictor = variant_loader(pretrained=False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.encoder.load_state_dict(_clean_backbone_key(state["ema_encoder"]), strict=True)
        self.predictor.load_state_dict(_clean_backbone_key(state["predictor"]), strict=True)
        self.encoder.eval().to(device)
        self.predictor.eval().to(device)

    def choose(self, problem):
        torch = self.torch
        from torch.nn import functional as F

        context = base64.b64decode(problem["context_rgb32"], validate=True)
        options = problem["continuations_rgb32"]
        if len(context) != CONTEXT * SIDE * SIDE * 3 or len(options) != CHOICES:
            raise ValueError("unexpected context or number of continuations")
        clips = []
        for option in options:
            future = base64.b64decode(option, validate=True)
            if len(future) != FUTURE * SIDE * SIDE * 3:
                raise ValueError("unexpected continuation size")
            clips.append(torch.frombuffer(bytearray(context + future), dtype=torch.uint8))
        with torch.inference_mode():
            frames = torch.stack(clips).reshape(-1, SIDE, SIDE, 3).permute(0, 3, 1, 2)
            frames = F.interpolate(
                frames.to(self.device, dtype=torch.float32) / 255,
                size=(384, 384), mode="bilinear", align_corners=False,
            )
            mean = frames.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = frames.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            frames = ((frames - mean) / std).reshape(CHOICES, CONTEXT + FUTURE, 3, 384, 384)
            videos = frames.transpose(1, 2).contiguous()
            tokens_per_tubelet = (384 // 16) ** 2
            visible = torch.arange(CONTEXT // 2 * tokens_per_tubelet, device=self.device)[None]
            target = torch.arange(
                visible.shape[1], (CONTEXT + FUTURE) // 2 * tokens_per_tubelet, device=self.device,
            )[None]
            # The prediction sees a common prefix. Masked frames are blanked before encoding.
            prefix = videos[:1].clone()
            prefix[:, :, CONTEXT:] = 0
            context_features = self.encoder(prefix, masks=visible)
            prediction, _ = self.predictor(context_features, visible, target)
            # ViT-B is distilled into a wider teacher space. Its visible-token head
            # maps observed candidates into the same space as the masked-token head.
            observed = torch.cat((visible, target), dim=1).expand(CHOICES, -1)
            empty = target[:, :0].expand(CHOICES, -1)
            _, projected = self.predictor(self.encoder(videos), observed, empty)
            features = projected[:, target[0]]
            if prediction.shape[1:] != features.shape[1:]:
                raise RuntimeError(f"predictor and target shapes differ: {prediction.shape}, {features.shape}")
            distances = (1 - F.cosine_similarity(prediction, features, dim=-1)).mean(dim=-1)
            scores = distances.tolist()
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("nonfinite continuation score")
        return {
            "answer": {"choice": min(range(CHOICES), key=scores.__getitem__)},
            "certificate": {"latent_distances": scores, "model": self.model_id},
        }


def serve(args):
    model = VJepa(args.source, args.checkpoint, args.device, args.variant)
    if args.motion_head:
        from poi_jepa_dynamics import MotionSpecialist

        specialist = MotionSpecialist(model)
        specialist.load(args.motion_head)
        model = specialist

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/choose":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("invalid request size")
                problem = json.loads(self.rfile.read(length))
                result = model.choose(problem)
            except (ValueError, KeyError, TypeError):
                self.send_error(400, "invalid clip input")
                return
            except RuntimeError as error:
                print(f"inference error: {error}", file=sys.stderr, flush=True)
                self.send_error(500, "model inference failed")
                return
            encoded = json.dumps(result, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            try:
                self.wfile.write(encoded)
            except BrokenPipeError:
                pass

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"{model.model_id} ready on loopback port {args.port} ({args.device})", flush=True)
    server.serve_forever()


def main():
    if len(sys.argv) == 1:
        port = int(os.environ.get("PRISM_VJEPA_PORT", "8081"))
        request = Request(
            f"http://127.0.0.1:{port}/choose",
            data=sys.stdin.buffer.read(MAX_BODY + 1),
            headers={"Content-Type": "application/json"},
        )
        with build_opener(ProxyHandler({})).open(request, timeout=60) as response:
            sys.stdout.buffer.write(response.read(MAX_BODY + 1))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("serve")
    worker.add_argument("--source", required=True, type=Path)
    worker.add_argument("--checkpoint", required=True, type=Path)
    worker.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    worker.add_argument("--port", default=8081, type=int)
    worker.add_argument("--variant", default="base", choices=("base", "large"))
    worker.add_argument("--motion-head", type=Path)
    fit = commands.add_parser("fit-motion")
    fit.add_argument("--source", required=True, type=Path)
    fit.add_argument("--checkpoint", required=True, type=Path)
    fit.add_argument("--out", required=True, type=Path)
    fit.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    fit.add_argument("--count", type=int, default=48)
    fit.add_argument("--seed", type=int, default=42100)
    fixtures = commands.add_parser("fixtures")
    fixtures.add_argument("--seed", type=int, default=40601)
    fixtures.add_argument("--count", type=int, default=12)
    shape = fixtures.add_mutually_exclusive_group()
    shape.add_argument("--alternate-appearance", action="store_true")
    shape.add_argument("--capacity", action="store_true")
    shape.add_argument("--dynamics", action="store_true")
    args = parser.parse_args()
    if args.command == "serve":
        serve(args)
    elif args.command == "fit-motion":
        from poi_jepa_dynamics import MotionSpecialist, cases

        backbone = VJepa(args.source, args.checkpoint, args.device, "large")
        model = MotionSpecialist(backbone)
        del backbone
        model.fit(list(cases(args.count, args.seed, training=True)))
        model.save(args.out)
    elif args.dynamics:
        from poi_jepa_dynamics import cases

        json.dump(list(cases(args.count, args.seed)), sys.stdout)
    else:
        cases = (
            generate_capacity_cases(args.count, args.seed)
            if args.capacity
            else generate_cases(args.count, args.seed, args.alternate_appearance)
        )
        json.dump(list(cases), sys.stdout)


if __name__ == "__main__":
    main()
