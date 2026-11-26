"""Single-request Strata backbone for the existing Drama 3 Omni pipeline."""
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn.functional import scaled_dot_product_attention

from sglang_omni.models.fishaudio_drama3.audio_decoder import AudioDecoder
from sglang_omni.models.fishaudio_drama3.hf_config import FishOmniConfig
from sglang_omni.models.fishaudio_drama3.request_builders import (
    Drama3FrameStreamer, Drama3RequestBuilder, Drama3ResultAdapter,
)
from sglang_omni.models.fishaudio_drama3.weights import load_audio_decoder_weights
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler


class Backbone:
    def __init__(self, binary, gguf, context, expert_slots, config):
        args = [binary, "--model", gguf, "--omni-pipe", "--no-warmup", "--no-graph",
                "--mtp", "0", "--chunk", "8", "--max-context", str(context),
                "--expert-slots", str(expert_slots)]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        magic, self.width, self.vocab, self.chunk = struct.unpack("<4i", self.read(16))
        if (magic, self.width, self.vocab) != (0x53545231, config.text_config.hidden_size,
                                              config.text_config.vocab_size):
            raise RuntimeError("Strata pipe or model dimensions differ from Omni")

    def read(self, size):
        data = self.proc.stdout.read(size)
        if len(data) != size:
            raise RuntimeError(f"Strata pipe closed after {len(data)}/{size} bytes (exit {self.proc.poll()})")
        return data

    def send(self, op, rows, data=b""):
        self.proc.stdin.write(struct.pack("<2i", op, rows))
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def reset(self):
        self.send(0, 0)
        if self.read(4) != bytes(4):
            raise RuntimeError("Invalid Strata reset reply")

    def tensor(self, rows, width, device, dtype):
        array = np.frombuffer(self.read(rows * width * 4), np.float32).reshape(rows, width).copy()
        return torch.from_numpy(array).to(device=device, dtype=dtype)

    def advance(self, decoder, rows):
        self.send(1, len(rows), rows[:, 0].to(device="cpu", dtype=torch.int32).numpy().tobytes())
        dtype = decoder.codebook_embeddings.weight.dtype
        embeddings = decoder.embed_backbone(rows, self.tensor(len(rows), self.width, rows.device, dtype))
        self.send(2, len(rows), embeddings.float().cpu().numpy().tobytes())
        hidden = self.tensor(len(rows), self.width, rows.device, dtype)
        return hidden, self.tensor(1, self.vocab, rows.device, torch.float32)


class Attention:
    """Contiguous, per-request cache; decode overwrites the last prompt position."""
    def __init__(self, config, limit):
        self.dim = config.head_dim
        self.limit = limit
        self.layers = {}
        self.start = 0

    def __call__(self, layer, query, key, value):
        rows = len(key)
        k = key.reshape(rows, -1, self.dim)
        v = value.reshape_as(k)
        if layer not in self.layers:
            shape = (self.limit, *k.shape[1:])
            self.layers[layer] = (k.new_empty(shape), v.new_empty(shape))
        keys, values = self.layers[layer]
        end = self.start + rows
        keys[self.start:end].copy_(k)
        values[self.start:end].copy_(v)
        q = query.reshape(rows, -1, self.dim).transpose(0, 1)
        groups = q.shape[0] // k.shape[1]
        keys = keys[:end].transpose(0, 1).repeat_interleave(groups, dim=0)
        values = values[:end].transpose(0, 1).repeat_interleave(groups, dim=0)
        # Multi-row queries are the entire prompt starting at zero.
        out = scaled_dot_product_attention(q[None], keys[None], values[None], is_causal=rows > 1)
        return out[0].transpose(0, 1).reshape(rows, -1)


def tower_tensors(directory):
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    for name, shard in index.items():
        if name.startswith(("audio_decoder.", "audio_decoder_mtp.", "audio_decoder_mtp_shared.")):
            shards.setdefault(shard, []).append(name)
    for shard, names in shards.items():
        with safe_open(directory / shard, framework="pt", device="cpu") as f:
            for name in names:
                yield name, f.get_tensor(name)


def create_executor(model_path, *, binary, gguf, expert_slots, context_length,
                    max_running_requests, max_prompt_rows, max_new_tokens, stream_stride,
                    stream_followup_stride_ramp, stream_followup_stride, gpu_id=0, **kwargs):
    if max_running_requests != 1:
        raise ValueError("The Strata pipe owns one request context")
    device = torch.device("cuda", gpu_id or 0)
    config = FishOmniConfig.from_pretrained(model_path)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            decoder = AudioDecoder(config).eval()
    finally:
        torch.set_default_dtype(dtype)
    load_audio_decoder_weights(decoder, tower_tensors(Path(model_path)))
    backbone = Backbone(binary, gguf, context_length, expert_slots, config)
    builder = Drama3RequestBuilder(config=config, context_length=context_length,
                                   max_prompt_rows=max_prompt_rows, max_new_tokens_cap=max_new_tokens)
    streamer = Drama3FrameStreamer(eos_token_id=config.eos_token_id, stream_stride=stream_stride,
                                   stream_followup_stride_ramp=stream_followup_stride_ramp,
                                   stream_followup_stride=stream_followup_stride)
    result = Drama3ResultAdapter(eos_token_id=config.eos_token_id)

    @torch.inference_mode()
    def generate(payload):
        request = builder(payload)
        backbone.reset()
        frames = request.prompt_frames.to(device)
        hidden_rows = []
        for chunk in frames.split(backbone.chunk):
            h, logits = backbone.advance(decoder, chunk)
            hidden_rows.append(h)
        hidden = torch.cat(hidden_rows)
        pos = torch.arange(len(frames), device=device)
        labels = torch.cat((frames[1:], frames.new_zeros((1, frames.shape[1]))))
        labels[-1, 0] = config.eos_token_id
        attention = Attention(config.audio_decoder_config, len(frames) + request.max_new_tokens)
        decoder.prefill(hidden, pos, frames, labels, attention)
        frame, h = frames[-1:], hidden[-1:]
        previous = torch.full((1, 16), -1, dtype=torch.int64, device=device)
        t, k, p = [torch.tensor([v], device=device) for v in
                   (request.temperature, request.top_k, request.top_p)]
        request.finish_reason = "length"
        for i in range(request.max_new_tokens):
            with scheduler.lock:
                if payload.request_id not in scheduler.pending:
                    break
            attention.start = len(frames) - 1 + i
            pos = torch.tensor([attention.start], device=device)
            frame = decoder.decode_step(logits, h, pos, frame, previous, t, k, p, attention)
            row = frame[0].tolist()
            request.frame_rows.append(row)
            if row[0] == config.eos_token_id:
                request.finish_reason = "stop"
                break
            for msg in streamer(payload.request_id, request, None):
                scheduler.outbox.put(msg)
            previous = torch.cat((previous[:, 1:], frame[:, :1]), dim=1)
            if i + 1 < request.max_new_tokens:
                h, logits = backbone.advance(decoder, frame)
        return result(request)

    scheduler = ThreadedSimpleScheduler(generate, max_concurrency=1)
    return scheduler
