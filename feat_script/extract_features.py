"""Extract CAD input features from raw MUSIC-AVQA videos.

For each video it writes two ``.npy`` files (named by ``video_id``):

* ``<audio_out>/<id>.npy``  -- PANNs (Cnn14) embeddings, shape ``[T, 2048]``
* ``<visual_out>/<id>.npy`` -- ViT-B/16 patch tokens, shape ``[T, 196, 768]``

where ``T`` one-second cues are sampled across the clip (default 60, matching
the dataset's 60 fps-1 sampling). Audio is decoded at 32 kHz (Section 4.2).

Usage:
    python feat_script/extract_features.py \
        --video-dir /path/to/MUSIC-AVQA-videos-Real \
        --audio-out data/feats/panns --visual-out data/feats/vit_14x14 \
        [--ids ids.txt] [--num-cues 60] [--limit N]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import numpy as np
import torch


VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv")


def find_videos(video_dir: str) -> dict[str, str]:
    """Map video_id (filename stem) -> path."""
    mapping = {}
    for root, dirs, files in os.walk(video_dir):
        dirs[:] = [d for d in dirs if d != "__MACOSX"]
        for fn in files:
            if fn.startswith("._"):
                continue  # skip macOS resource-fork files
            stem, ext = os.path.splitext(fn)
            if ext.lower() in VIDEO_EXTS:
                mapping[stem] = os.path.join(root, fn)
    return mapping


# ----------------------------- visual (ViT) -----------------------------
def build_vit(device):
    import timm
    model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    model.eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**cfg)
    return model, transform


def sample_frames(path: str, num: int):
    """Return ``num`` evenly-spaced RGB frames (PIL Images) from the video.

    Reads sequentially (cheap) and keeps only the target indices, which is much
    faster than per-frame seeking for short clips.
    """
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total > 0:
        wanted = set(np.linspace(0, total - 1, num).astype(int).tolist())
        out, i = [], 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in wanted:
                out.append(Image.fromarray(fr[:, :, ::-1]))
            i += 1
        cap.release()
        return out
    # unknown length: read all, then subsample
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        return []
    idxs = np.linspace(0, len(frames) - 1, num).astype(int)
    return [Image.fromarray(frames[i][:, :, ::-1]) for i in idxs]


@torch.no_grad()
def extract_visual(path, num_cues, model, transform, device):
    frames = sample_frames(path, num_cues)
    if not frames:
        return None
    batch = torch.stack([transform(f) for f in frames]).to(device)
    feats = model.forward_features(batch)        # [T, 197, 768]
    feats = feats[:, 1:, :]                       # drop CLS -> [T, 196, 768]
    return feats.float().cpu().numpy()


# ----------------------------- audio (PANNs) ----------------------------
def decode_audio(path: str, sr: int = 32000):
    import librosa

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = ["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", str(sr), tmp.name]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode != 0 or os.path.getsize(tmp.name) == 0:
            return None, sr
        wav, _ = librosa.load(tmp.name, sr=sr, mono=True)
    return wav, sr


@torch.no_grad()
def extract_audio(path, num_cues, tagger, sr=32000):
    wav, sr = decode_audio(path, sr)
    if wav is None or len(wav) < sr:
        return None
    seg = max(1, len(wav) // num_cues)
    chunks = np.zeros((num_cues, sr), dtype="float32")
    for i in range(num_cues):
        chunk = wav[i * seg:(i + 1) * seg][:sr]
        chunks[i, : len(chunk)] = chunk
    # single batched PANNs inference over all cues -> embedding [T, 2048]
    _clip, emb = tagger.inference(chunks)
    return np.asarray(emb, dtype="float32")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract PANNs + ViT features")
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--audio-out", default="data/feats/panns")
    parser.add_argument("--visual-out", default="data/feats/vit_14x14")
    parser.add_argument("--ids", default="", help="optional file with one video_id per line")
    parser.add_argument("--num-cues", type=int, default=60)
    parser.add_argument("--limit", type=int, default=0, help="cap number of videos (0=all)")
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-visual", action="store_true")
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.audio_out, exist_ok=True)
    os.makedirs(args.visual_out, exist_ok=True)

    videos = find_videos(args.video_dir)
    ids = list(videos)
    if args.ids and os.path.isfile(args.ids):
        wanted = [l.strip() for l in open(args.ids) if l.strip()]
        ids = [i for i in wanted if i in videos]
    ids.sort()
    if args.limit:
        ids = ids[: args.limit]
    print(f"[extract] {len(ids)} videos -> audio={args.audio_out} visual={args.visual_out}")

    model = transform = tagger = None
    if not args.skip_visual:
        model, transform = build_vit(device)
    if not args.skip_audio:
        from panns_inference import AudioTagging
        tagger = AudioTagging(checkpoint_path=None, device=device)

    ok, fail = 0, 0
    for n, vid in enumerate(ids, 1):
        path = videos[vid]
        try:
            if not args.skip_visual:
                vp = os.path.join(args.visual_out, vid + ".npy")
                if not os.path.exists(vp):
                    fv = extract_visual(path, args.num_cues, model, transform, device)
                    if fv is None:
                        raise RuntimeError("no frames")
                    np.save(vp, fv)
            if not args.skip_audio:
                ap = os.path.join(args.audio_out, vid + ".npy")
                if not os.path.exists(ap):
                    fa = extract_audio(path, args.num_cues, tagger)
                    if fa is None:
                        raise RuntimeError("no audio")
                    np.save(ap, fa)
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"  [skip] {vid}: {e}")
        if n % 50 == 0:
            print(f"  {n}/{len(ids)} done (ok={ok} fail={fail})")
    print(f"[extract] finished: ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
