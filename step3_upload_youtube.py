import json
import os
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

ROOT = Path(__file__).parent
BUILD = ROOT / "build"
LEDGER_PATH = ROOT / "episodes_ledger.json"
EPISODE_JSON = BUILD / "current_episode.json"
VIDEO_MP4 = BUILD / "episode_1080p.mp4"
THUMB_JPG = BUILD / "thumbnail.jpg"


def get_youtube_client():
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube"],
    )
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds)


def generate_thumbnail(ep: dict, out_jpg: Path):
    try:
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        prompt = (
            f"16:9 YouTube tech thumbnail, dark navy blue and black futuristic background with cyan neon glow, "
            f"photorealistic {ep.get('thumbnail_subject', 'modern tech gadget')} sharp on the right side, "
            f"small sleek top-left badge 'SIMONE TECH NEWS', bold giant high-contrast sans-serif text on the left: "
            f"'{ep.get('thumbnail_headline_top', 'TECH NEWS')}' in white and '{ep.get('thumbnail_headline_bottom', 'TOP 3 2026')}' in bright yellow and cyan."
        )
        resp = client.models.generate_images(
            model="imagen-3.0-generate-002",
            prompt=prompt,
            config=types.GenerateImagesConfig(aspect_ratio="16:9", output_mime_type="image/jpeg"),
        )
        img_bytes = resp.generated_images[0].image.image_bytes
        out_jpg.write_bytes(img_bytes)
        return
    except Exception as exc:
        print(f"[Thumbnail Imagen fallback -> Pillow] {exc}")

    # Crisp guaranteed fallback thumbnail 1280x720
    img = Image.new("RGB", (1280, 720), (10, 16, 30))
    d = ImageDraw.Draw(img)
    font_b = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    f_badge = ImageFont.truetype(font_b, 26) if os.path.exists(font_b) else ImageFont.load_default()
    f_big = ImageFont.truetype(font_b, 92) if os.path.exists(font_b) else ImageFont.load_default()
    d.rounded_rectangle([54, 48, 390, 108], radius=14, fill=(17, 24, 39), outline=(0, 229, 255), width=3)
    d.text((78, 63), "SIMONE TECH NEWS", font=f_badge, fill=(255, 255, 255))
    d.text((64, 240), ep.get("thumbnail_headline_top", "TECH NEWS"), font=f_big, fill=(255, 255, 255))
    d.text((64, 370), ep.get("thumbnail_headline_bottom", "TOP 3 2026"), font=f_big, fill=(250, 204, 21))
    img.save(out_jpg, format="JPEG", quality=92)


def main():
    ep = json.loads(EPISODE_JSON.read_text(encoding="utf-8"))
    yt = get_youtube_client()

    body = {
        "snippet": {
            "title": ep["title"][:95],
            "description": ep["description"],
            "tags": ep.get("tags", []),
            "categoryId": "28",
            "defaultLanguage": "it",
            "defaultAudioLanguage": "it",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(VIDEO_MP4), mimetype="video/mp4", resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media, notifySubscribers=False)
    response = None
    while response is None:
        _, response = req.next_chunk()

    video_id = response["id"]
    print(f"[Step 3 OK] Caricato su YouTube (Privato): https://www.youtube.com/watch?v={video_id}")

    # Generate & upload custom 16:9 thumbnail
    generate_thumbnail(ep, THUMB_JPG)
    try:
        yt.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(str(THUMB_JPG), mimetype="image/jpeg"),
        ).execute()
        print("[Step 3 OK] Copertina personalizzata 16:9 applicata!")
    except Exception as exc:
        print(f"[Avviso Copertina] Impossibile applicare thumbnail (verifica telefono canale?): {exc}")

    # Update anti-duplicate ledger
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {"episodes": []}
    ledger["episodes"].append({
        "date": ep["date"],
        "slug": ep["slug"],
        "title": ep["title"],
        "youtube_video_id": video_id,
        "status": "uploaded_private",
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
