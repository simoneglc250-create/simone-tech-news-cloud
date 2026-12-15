import base64
import json
import math
import os
import struct
import subprocess
import wave
from pathlib import Path
import requests
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types

ROOT = Path(__file__).parent
BUILD = ROOT / "build"
EPISODE_JSON = BUILD / "current_episode.json"
OUT_MP4 = BUILD / "episode_1080p.mp4"

W, H, FPS = 1920, 1080, 30


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def write_pcm_wav(pcm_bytes: bytes, path: Path, sample_rate: int = 24000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def generate_gemini_tts(client: genai.Client, text: str, out_wav: Path, voice: str = "Charon"):
    prompt = (
        "Leggi in italiano con voce calda, naturale, ritmata ed espressiva da YouTuber tech moderno "
        "(nessun tono robotico, pronuncia italiana perfetta): " + text
    )
    resp = client.models.generate_content(
        model="gemini-2.5-flash-preview-tts",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )
    part = resp.candidates[0].content.parts[0]
    raw = part.inline_data.data
    pcm = base64.b64decode(raw) if isinstance(raw, str) else raw
    write_pcm_wav(pcm, out_wav, sample_rate=24000)


def generate_nocopyright_music(out_wav: Path, duration_sec: int = 64):
    sr = 24000
    n = sr * duration_sec
    chords = [
        (220.00, 261.63, 329.63, 392.00),
        (174.61, 220.00, 261.63, 329.63),
        (130.81, 196.00, 246.94, 329.63),
        (196.00, 246.94, 293.66, 329.63),
    ]
    arp = [440.0, 523.25, 659.25, 523.25, 349.23, 440.0, 523.25, 440.0,
           392.0, 493.88, 659.25, 493.88, 392.0, 440.0, 587.33, 493.88]
    two_pi = 2.0 * math.pi
    buf = bytearray(n * 2)
    for i in range(n):
        t = i / sr
        bar_pos = t % 16.0
        cidx = int(bar_pos // 4.0)
        chord = chords[cidx]
        in_bar = bar_pos - cidx * 4.0
        pad_env = min(1.0, in_bar / 0.35) if in_bar < 0.35 else (min(1.0, (4.0 - in_bar) / 0.35) if in_bar > 3.65 else 1.0)
        pad = (
            0.30 * math.sin(two_pi * chord[0] * t)
            + 0.24 * math.sin(two_pi * chord[1] * t)
            + 0.20 * math.sin(two_pi * chord[2] * t)
            + 0.16 * math.sin(two_pi * chord[3] * t)
        ) * pad_env
        step_t = t % 0.5
        pluck = 0.22 * math.sin(two_pi * arp[int((t % 8.0) // 0.5)] * t) * math.exp(-step_t * 7.5)
        bass = 0.22 * math.sin(two_pi * (chord[0] * 0.5) * t) * (0.4 + 0.6 * math.exp(-step_t * 18.0))
        mix = pad * 0.55 + pluck * 0.30 + bass * 0.30
        if t < 1.0:
            mix *= t
        elif t > duration_sec - 1.0:
            mix *= (duration_sec - t)
        val = max(-30000, min(30000, int(mix * 18000)))
        struct.pack_into("<h", buf, i * 2, val)
    write_pcm_wav(bytes(buf), out_wav, sample_rate=sr)


def generate_bell_sfx(out_wav: Path):
    sr = 24000
    n = int(sr * 1.1)
    two_pi = 2.0 * math.pi
    buf = bytearray(n * 2)
    for i in range(n):
        t = i / sr
        if t < 0.14:
            env = math.exp(-t * 10.0)
            sig = 0.55 * math.sin(two_pi * 1046.5 * t) + 0.25 * math.sin(two_pi * 2093.0 * t)
        else:
            t2 = t - 0.14
            env = math.exp(-t2 * 4.2)
            sig = 0.60 * math.sin(two_pi * 1567.98 * t2) + 0.28 * math.sin(two_pi * 3135.96 * t2)
        val = max(-30000, min(30000, int(sig * env * 22000)))
        struct.pack_into("<h", buf, i * 2, val)
    write_pcm_wav(bytes(buf), out_wav, sample_rate=sr)


def generate_scene_backdrop(client: genai.Client, query: str, out_jpg: Path) -> bool:
    try:
        prompt = (
            f"Cinematic 16:9 dark futuristic tech background photo of {query}, "
            "sleek studio lighting, deep navy blue and cyan neon rim accents, soft bokeh, no text, no watermark"
        )
        resp = client.models.generate_images(
            model="imagen-3.0-generate-002",
            prompt=prompt,
            config=types.GenerateImagesConfig(aspect_ratio="16:9", output_mime_type="image/jpeg"),
        )
        out_jpg.write_bytes(resp.generated_images[0].image.image_bytes)
        return True
    except Exception as exc:
        print(f"[Imagen backdrop fallback] {query}: {exc}")
        return False


def draw_watermark(draw: ImageDraw.ImageDraw):
    draw.rounded_rectangle([54, 42, 410, 100], radius=12, fill=(17, 24, 39, 235), outline=(0, 229, 255, 255), width=2)
    draw.text((78, 57), "SIMONE TECH NEWS", font=load_font(26, bold=True), fill=(255, 255, 255, 255))


def render_intro_overlay(subtitle: str, out_png: Path):
    img = Image.new("RGBA", (W, H), (11, 15, 25, 215))
    d = ImageDraw.Draw(img)
    draw_watermark(d)
    f_big = load_font(84, bold=True)
    f_sub = load_font(36, bold=False)
    d.text((W // 2, H // 2 - 120), "BENVENUTI SU", font=f_big, fill=(255, 255, 255, 255), anchor="mm")
    d.text((W // 2, H // 2 - 20), "SIMONE TECH NEWS", font=f_big, fill=(0, 229, 255, 255), anchor="mm")
    d.text((W // 2, H // 2 + 100), subtitle[:72], font=f_sub, fill=(226, 232, 240, 255), anchor="mm")
    img.save(out_png)


def render_slide_overlay(slide: dict, out_png: Path):
    img = Image.new("RGBA", (W, H), (7, 11, 20, 150))
    d = ImageDraw.Draw(img)
    draw_watermark(d)

    # Main dark glass card
    d.rounded_rectangle([180, 165, 1740, 885], radius=24, fill=(15, 23, 42, 235), outline=(30, 41, 59, 255), width=3)

    d.text((W // 2, 215), slide["badge"], font=load_font(24, bold=True), fill=(0, 229, 255, 255), anchor="mm")
    d.text((W // 2, 285), slide["title"], font=load_font(54, bold=True), fill=(255, 255, 255, 255), anchor="mm")
    d.text((W // 2, 352), slide["price_or_score"], font=load_font(28, bold=True), fill=(250, 204, 21, 255), anchor="mm")

    y_spec = 430
    f_spec = load_font(30, bold=False)
    for line in slide.get("specs", [])[:3]:
        d.text((250, y_spec), line[:78], font=f_spec, fill=(241, 245, 249, 255))
        y_spec += 58

    # PRO & CON boxes
    d.rounded_rectangle([230, 635, 940, 745], radius=16, fill=(6, 78, 59, 230), outline=(16, 185, 129, 255), width=2)
    d.text((585, 690), slide["pro"][:62], font=load_font(22, bold=True), fill=(167, 243, 208, 255), anchor="mm")

    d.rounded_rectangle([980, 635, 1690, 745], radius=16, fill=(69, 10, 10, 230), outline=(248, 113, 113, 255), width=2)
    d.text((1335, 690), slide["con"][:62], font=load_font(22, bold=True), fill=(254, 202, 202, 255), anchor="mm")

    d.text((W // 2, 815), slide["verdict"][:78], font=load_font(26, bold=True), fill=(56, 189, 248, 255), anchor="mm")
    img.save(out_png)


def render_outro_overlay(out_png: Path):
    img = Image.new("RGBA", (W, H), (7, 11, 20, 190))
    d = ImageDraw.Draw(img)
    draw_watermark(d)
    d.rounded_rectangle([250, 320, 1670, 760], radius=24, fill=(15, 23, 42, 242), outline=(0, 229, 255, 255), width=3)
    d.text((W // 2, 445), "QUALE PRODOTTO SCEGLIERESTI?", font=load_font(48, bold=True), fill=(255, 255, 255, 255), anchor="mm")
    d.text((W // 2, 525), "Scrivimi la tua scelta nei commenti qui sotto!", font=load_font(34, bold=False), fill=(226, 232, 240, 255), anchor="mm")
    d.text((W // 2, 645), "ISCRIVITI A SIMONE TECH NEWS PER LE PROSSIME CLASSIFICHE", font=load_font(32, bold=True), fill=(0, 229, 255, 255), anchor="mm")
    img.save(out_png)


def render_cta_banner(out_png: Path):
    img = Image.new("RGBA", (1120, 130), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([4, 4, 1116, 126], radius=22, fill=(15, 23, 42, 248), outline=(239, 68, 68, 255), width=4)
    d.text((560, 44), "ISCRIVITI A SIMONE TECH NEWS", font=load_font(32, bold=True), fill=(239, 68, 68, 255), anchor="mm")
    d.text((560, 88), "Attiva la campanella per non perdere tutte le news tech!", font=load_font(26, bold=True), fill=(255, 255, 255, 255), anchor="mm")
    img.save(out_png)


def build_segment_video(bg_img: Path | None, overlay_png: Path, duration: int, out_seg: Path):
    total_frames = duration * FPS
    if bg_img and bg_img.exists():
        cmd = [
            "ffmpeg", "-y", "-loop", "1", "-i", str(bg_img),
            "-loop", "1", "-i", str(overlay_png),
            "-filter_complex",
            f"[0:v]scale=2112:1188,zoompan=z='min(zoom+0.0005,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={total_frames}:s={W}x{H}:fps={FPS}[bg];"
            f"[bg][1:v]overlay=0:0,fade=t=in:st=0:d=0.4,fade=t=out:st={duration - 0.4}:d=0.4[v]",
            "-map", "[v]", "-t", str(duration), "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            str(out_seg),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=#0B0F19:s={W}x{H}:r={FPS}:d={duration}",
            "-loop", "1", "-i", str(overlay_png),
            "-filter_complex",
            f"[0:v][1:v]overlay=0:0,fade=t=in:st=0:d=0.4,fade=t=out:st={duration - 0.4}:d=0.4[v]",
            "-map", "[v]", "-t", str(duration), "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            str(out_seg),
        ]
    subprocess.run(cmd, check=True)


def main():
    ep = json.loads(EPISODE_JSON.read_text(encoding="utf-8"))
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    assets_dir = BUILD / "assets"
    segs_dir = BUILD / "segments"
    assets_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)

    # 1) Generate 100% copyright-free original music + bell SFX
    music_wav = assets_dir / "music_nocopyright.wav"
    bell_wav = assets_dir / "bell_chime.wav"
    generate_nocopyright_music(music_wav, duration_sec=64)
    generate_bell_sfx(bell_wav)

    # 2) Generate Gemini Neural TTS voice hooks + track timestamps
    audio_events: list[tuple[float, Path, float]] = []
    intro_wav = assets_dir / "hook_intro.wav"
    generate_gemini_tts(client, ep["intro_voice"], intro_wav)
    audio_events.append((0.6, intro_wav, 1.35))

    cta_wav = assets_dir / "hook_cta_60s.wav"
    generate_gemini_tts(client, ep["cta_voice_60s"], cta_wav)
    audio_events.append((60.0, bell_wav, 0.70))
    audio_events.append((60.8, cta_wav, 1.35))

    # 3) Build video segments (Intro + 9 Slides + Outro) using Gemini Imagen backdrops + Ken Burns motion
    seg_files: list[Path] = []
    intro_bg = assets_dir / "bg_intro.jpg"
    has_intro_bg = generate_scene_backdrop(client, "futuristic technology neon dark desk", intro_bg)
    intro_png = assets_dir / "intro.png"
    render_intro_overlay(ep["subtitle"], intro_png)
    seg_intro = segs_dir / "seg_00_intro.mp4"
    build_segment_video(intro_bg if has_intro_bg else None, intro_png, 8, seg_intro)
    seg_files.append(seg_intro)

    cursor = 8
    for idx, slide in enumerate(ep["slides"], start=1):
        dur = int(slide.get("duration_sec", 26))
        bg_img = assets_dir / f"bg_{idx:02d}.jpg"
        ok_bg = generate_scene_backdrop(client, slide.get("pexels_query", "modern technology"), bg_img)
        png_path = assets_dir / f"slide_{idx:02d}.png"
        render_slide_overlay(slide, png_path)
        seg_path = segs_dir / f"seg_{idx:02d}.mp4"
        build_segment_video(bg_img if ok_bg else (intro_bg if has_intro_bg else None), png_path, dur, seg_path)
        seg_files.append(seg_path)

        vh_text = (slide.get("voice_hook") or "").strip()
        if vh_text:
            vh_wav = assets_dir / f"hook_slide_{idx:02d}.wav"
            generate_gemini_tts(client, vh_text, vh_wav)
            audio_events.append((cursor + 0.8, vh_wav, 1.35))

        cursor += dur

    outro_png = assets_dir / "outro.png"
    render_outro_overlay(outro_png)
    seg_outro = segs_dir / "seg_99_outro.mp4"
    build_segment_video(intro_bg if has_intro_bg else None, outro_png, 10, seg_outro)
    seg_files.append(seg_outro)
    total_dur = cursor + 10

    # 4) Concat video segments
    concat_txt = BUILD / "concat.txt"
    concat_txt.write_text("\n".join([f"file '{p.as_posix()}'" for p in seg_files]), encoding="utf-8")
    raw_video = BUILD / "video_concat.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(raw_video)],
        check=True,
    )

    # 5) Overlay 01:00 Subscribe CTA Banner + Mix soft copyright-free music + neural voice hooks + bell SFX
    cta_png = assets_dir / "cta_banner.png"
    render_cta_banner(cta_png)

    inputs = ["-i", str(raw_video), "-loop", "1", "-i", str(cta_png), "-stream_loop", "-1", "-i", str(music_wav)]
    filter_parts = [
        f"[0:v][1:v]overlay=(W-w)/2:H-h-24:enable='between(t,60,70)'[vout]",
        f"[2:a]atrim=0:{total_dur},volume=0.22,afade=t=in:st=0:d=1.5,afade=t=out:st={total_dur - 3}:d=3[music]",
    ]
    mix_labels = ["[music]"]
    for i, (start_s, wav_path, vol) in enumerate(audio_events, start=3):
        inputs.extend(["-i", str(wav_path)])
        delay_ms = int(start_s * 1000)
        lbl = f"[a{i}]"
        filter_parts.append(f"[{i}:a]volume={vol},adelay={delay_ms}|{delay_ms}{lbl}")
        mix_labels.append(lbl)

    filter_parts.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[aout]")

    cmd = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-map", "[aout]",
        "-t", str(total_dur),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        str(OUT_MP4),
    ]
    subprocess.run(cmd, check=True)
    print(f"[Step 2 OK] Video 1080p pronto: {OUT_MP4} ({total_dur}s)")


if __name__ == "__main__":
    main()
