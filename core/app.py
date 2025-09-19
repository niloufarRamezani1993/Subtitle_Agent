# core/app.py — Core logic (importable by FastAPI & Bot)
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ===== Defaults =====
DEFAULT_MODEL = "small"

# از ENV بخوان تا بتوانی با .env کنترل کنی (cpu/cuda)
DEFAULT_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
DEFAULT_FORCE_LANG: Optional[str] = None
DEFAULT_TARGET_LANG = "fa"
DEFAULT_EMBED = "soft"  # اطلاع‌رسانی؛ بات/API ما hard می‌دهند
OUTPUT_DIR = "outputs"
MAX_COMPAT_REENCODE = True

# ===== Whisper runtime tuning via ENV =====
_default_compute = "int8" if DEFAULT_DEVICE == "cpu" else "int8_float16"
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", _default_compute)
WHISPER_BEAM = int(os.getenv("WHISPER_BEAM", "3"))
WHISPER_VAD = os.getenv("WHISPER_VAD", "true").lower() == "true"


# ===== Utils =====
def ensure_outputs_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def is_url(s: str) -> bool:
    return isinstance(s, str) and (s.startswith("http://") or s.startswith("https://"))


def _check_ffmpeg() -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return True
    except Exception:
        return False


def _srt_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_seconds = total_ms // 1000
    h = total_seconds // 3600
    m = (total_seconds % 3600) // 60
    s = total_seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def reflow_lines(text: str, max_len: int = 42) -> str:
    words = text.split()
    lines: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for w in words:
        add = (1 if cur else 0) + len(w)
        if cur_len + add > max_len:
            lines.append(" ".join(cur))
            cur, cur_len = [w], len(w)
        else:
            cur.append(w)
            cur_len += add
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


# ===== Downloaders (yt-dlp/direct) =====
def download_with_ytdlp(url: str, prefer_audio: bool = False) -> Optional[str]:
    try:
        from yt_dlp import YoutubeDL
    except Exception:
        return None
    ensure_outputs_dir()
    ydl_opts: Dict[str, Any] = {
        "outtmpl": str(Path(OUTPUT_DIR) / "%(title)s.%(ext)s"),
        "quiet": True,
        "nocheckcertificate": True,
    }
    if prefer_audio:
        ydl_opts.update(
            {
                "format": "bestaudio/best",
                "postprocessors": [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "mp3",
                        "preferredquality": "192",
                    }
                ],
            }
        )
    else:
        ydl_opts.update({"format": "bv*+ba/b", "merge_output_format": "mp4"})
    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            out = info.get("_filename")
            return out if out else None
    except Exception:
        return None


def download_direct(url: str) -> Optional[str]:
    try:
        import requests
    except Exception:
        return None
    ensure_outputs_dir()
    try:
        name = Path(url).name or "download.bin"
        out_path = str(Path(OUTPUT_DIR) / name)
        with requests.get(url, stream=True, timeout=30) as r:
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
        return out_path
    except Exception:
        return None


def fetch_any_source(
    file_obj: Any, url: str, prefer_audio: bool = False
) -> Optional[str]:
    if file_obj is not None:
        return str(Path(file_obj.name))
    if url and is_url(url):
        p = download_with_ytdlp(url, prefer_audio=prefer_audio)
        if p:
            return p
        return download_direct(url)
    return None


# ===== Media helpers =====
def convert_video_to_audio(video_path: str, output_path: str) -> None:
    from moviepy.editor import VideoFileClip  # lazy import

    ensure_outputs_dir()
    v = VideoFileClip(video_path)
    try:
        if v.audio is None:
            raise RuntimeError("This video has no audio track.")
        v.audio.write_audiofile(output_path, verbose=False, logger=None)
    finally:
        v.close()


def normalize_srt_utf8(src: str) -> str:
    p = Path(src)
    text = p.read_text(encoding="utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out = str(p.with_suffix(".utf8.srt"))
    Path(out).write_text(text, encoding="utf-8")
    return out


def make_softsub_mp4(
    video_path: str,
    srt_path: str,
    out_path: str,
    lang: str = "fa",
    reencode: bool = MAX_COMPAT_REENCODE,
) -> None:
    srt_utf8 = normalize_srt_utf8(srt_path)
    if reencode:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-i",
            srt_utf8,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "main",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-c:s",
            "mov_text",
            "-disposition:s:0",
            "default",
            "-metadata:s:s:0",
            f"language={lang}",
            "-movflags",
            "+faststart",
            out_path,
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-i",
            srt_utf8,
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-c:s",
            "mov_text",
            "-disposition:s:0",
            "default",
            "-metadata:s:s:0",
            f"language={lang}",
            "-movflags",
            "+faststart",
            out_path,
        ]
    subprocess.run(cmd, check=True)


def burn_subs_to_video(
    video_path: str,
    srt_path: str,
    out_path: str,
    style: Optional[Dict[str, Any]] = None,
    fonts_dir: Optional[str] = None,
) -> None:
    """
    ریسپانسیو واقعی: SRT → ASS با PlayResX/Y مساوی رزولوشن ویدیو، سپس ffmpeg -vf ass='...'
    مسیر .ass روی ویندوز امن‌سازی می‌شود تا libass دقیقاً فایل را بخواند.
    """
    from subprocess import check_output

    import pysubs2

    # 1) ابعاد ویدیو
    probe = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        video_path,
    ]
    info = json.loads(check_output(probe, text=True))
    w = int(info["streams"][0]["width"])
    h = int(info["streams"][0]["height"])

    # 2) SRT → ASS با استایل نسبتی
    subs = pysubs2.load(srt_path, encoding="utf-8")
    st = style or {}
    base_style: Dict[str, Any] = {
        "Name": "Default",
        "Fontname": st.get("FontName", "Tahoma"),
        "Fontsize": max(16, int(round(h * 0.042))),  # ~4.2% ارتفاع
        "PrimaryColour": "&H00FFFFFF&",
        "OutlineColour": "&H00111111&",
        "BackColour": "&H00000000&",
        "Bold": st.get("Bold", False),
        "Italic": st.get("Italic", False),
        "Underline": False,
        "StrikeOut": False,
        "ScaleX": 100,
        "ScaleY": 100,
        "Spacing": 0,
        "Angle": 0,
        "BorderStyle": 1,  # 1:outline  3:box
        "Outline": int(st.get("Outline", 3)),
        "Shadow": int(st.get("Shadow", 0)),
        "Alignment": int(st.get("Alignment", 2)),  # 2: پایین-مرکز
        "MarginL": 20,
        "MarginR": 20,
        "MarginV": max(24, int(round(h * 0.045))),  # ~4.5% ارتفاع
        "Encoding": 1,
    }
    subs.styles.clear()
    subs.styles["Default"] = pysubs2.SSAStyle.from_dict(base_style)

    subs.info["PlayResX"] = w
    subs.info["PlayResY"] = h
    subs.info["WrapStyle"] = 2  # smart wrap
    subs.info["ScaledBorderAndShadow"] = "yes"  # اسکیل اوت‌لاین/سایه

    # شکست خطوط (اگر قبلاً reflow کردی می‌تونی حذفش کنی)
    for ev in subs.events:
        ev.text = "\\N".join(
            line.strip() for line in str(ev.text).splitlines() if line.strip()
        )

    ass_path = Path(srt_path).with_suffix(".responsive.ass").resolve()
    subs.save(str(ass_path), encoding="utf-8")

    # 3) فیلتر ass با مسیر امن (POSIX + quoting برای ویندوز)
    ass_posix = ass_path.as_posix()
    ass_quoted = "'" + ass_posix.replace("'", r"'\''") + "'"
    vf = f"ass={ass_quoted}"

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(Path(video_path).resolve()),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(Path(out_path).resolve()),
    ]
    subprocess.run(cmd, check=True)


# ===== Translation (placeholder providers) =====
def _translate_lines(lines: List[str], target_lang: Optional[str]) -> List[str]:
    if not target_lang:
        return lines
    providers: List[Any] = []
    try:
        from deep_translator import LibreTranslator

        providers.append(("LibreTranslate", LibreTranslator))
    except Exception:
        pass
    try:
        from deep_translator import GoogleTranslator

        providers.append(("Google", GoogleTranslator))
    except Exception:
        pass
    try:
        from deep_translator import MyMemoryTranslator

        providers.append(("MyMemory", MyMemoryTranslator))
    except Exception:
        pass
    if not providers:
        return lines

    def try_provider(cls: Any) -> Optional[List[str]]:
        try:
            tr = cls(source="auto", target=target_lang)  # type: ignore
            out: List[str] = []
            for t in lines:
                t = t.strip()
                if not t:
                    out.append(t)
                    continue
                try:
                    out.append(tr.translate(t))  # type: ignore
                except Exception:
                    out.append(t)
            return out
        except Exception:
            return None

    for _, cl in providers:
        res = try_provider(cl)
        if res is not None:
            return res
    return lines


# ===== ASR =====
@lru_cache(maxsize=1)
def _get_whisper(model_size: str, device: str, compute_type: str):
    """
    اگر compute_type ناسازگار بود، خودکار به گزینه‌های امن‌تر fallback می‌کند.
    """
    from faster_whisper import WhisperModel

    if device == "cuda":
        candidates = [compute_type, "int8_float16", "float16", "int8_float32", "int8"]
    else:
        candidates = [compute_type, "int8", "int8_float32", "float32"]

    last_err: Optional[Exception] = None
    for ct in candidates:
        try:
            return WhisperModel(model_size, device=device, compute_type=ct)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(
        f"Failed to init WhisperModel on device={device}. Last error: {last_err}"
    )


def transcribe_to_text_and_srt(
    audio_path: str,
    model_size: str,
    device: str,
    force_language: Optional[str],
    out_prefix: str,
    target_sub_lang: Optional[str],
) -> Tuple[Path, Path, Optional[str]]:
    ensure_outputs_dir()
    model = _get_whisper(model_size, device, WHISPER_COMPUTE)
    segments_gen, info = model.transcribe(
        audio_path,
        beam_size=WHISPER_BEAM,
        vad_filter=WHISPER_VAD,
        language=force_language,
    )
    segments = list(segments_gen)
    original = [seg.text.strip() for seg in segments]
    lines = _translate_lines(original, target_sub_lang)
    lines = [reflow_lines(line) for line in lines]

    txt_path = Path(f"{out_prefix}.txt")
    with txt_path.open("w", encoding="utf-8") as ftxt:
        for line in lines:
            ftxt.write(line.replace("\n", " ") + "\n")

    srt_path = Path(f"{out_prefix}.srt")
    with srt_path.open("w", encoding="utf-8") as fsrt:
        for idx, (seg, line) in enumerate(zip(segments, lines), start=1):
            fsrt.write(
                f"{idx}\n{_srt_timestamp(seg.start)} --> {_srt_timestamp(seg.end)}\n{line}\n\n"
            )

    det_lang = getattr(info, "language", None)
    return txt_path, srt_path, det_lang


# ===== Source picking =====
def pick_local_source(
    video_in: Any, audio_in: Any, file_obj: Any, url: str, prefer_audio: bool
) -> Optional[str]:
    if isinstance(video_in, str) and os.path.exists(video_in):
        return video_in
    if isinstance(audio_in, str) and os.path.exists(audio_in):
        return audio_in
    if file_obj is not None:
        return str(Path(file_obj.name))
    if url and is_url(url):
        p = download_with_ytdlp(url, prefer_audio=prefer_audio)
        if p:
            return p
        return download_direct(url)
    return None


# ===== Core UI Logic =====
def ui_process(
    video_in: Any,
    audio_in: Any,
    file_obj: Any,
    url: str,
    target_lang: Optional[str],
    force_lang: Optional[str],
    embed_mode: str,
    prefer_audio: bool,
):
    try:
        ensure_outputs_dir()
        local_path = pick_local_source(video_in, audio_in, file_obj, url, prefer_audio)
        if not local_path:
            return (
                "⛔ ورودی پیدا نشد. لطفاً ویدیو/صوت یا لینک بدهید.",
                None,
                None,
                None,
                None,
            )

        p = Path(local_path)
        base, ext = p.stem, p.suffix.lower()
        lang_tag = f".{target_lang}" if target_lang else ""
        out_prefix = f"{OUTPUT_DIR}/{base}{lang_tag}"

        video_exts = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
        audio_exts = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".opus"}

        if ext in audio_exts:
            txt_path, srt_path, detected = transcribe_to_text_and_srt(
                str(p),
                model_size=DEFAULT_MODEL,
                device=DEFAULT_DEVICE,
                force_language=(force_lang or DEFAULT_FORCE_LANG),
                out_prefix=out_prefix,
                target_sub_lang=(target_lang or DEFAULT_TARGET_LANG),
            )
            return (
                "✅ متن و زیرنویس ساخته شد.",
                str(txt_path),
                str(srt_path),
                None,
                detected,
            )

        if ext in video_exts:
            mp3_out = f"{OUTPUT_DIR}/{base}.audio.mp3"
            convert_video_to_audio(str(p), mp3_out)
            txt_path, srt_path, detected = transcribe_to_text_and_srt(
                mp3_out,
                model_size=DEFAULT_MODEL,
                device=DEFAULT_DEVICE,
                force_language=(force_lang or DEFAULT_FORCE_LANG),
                out_prefix=out_prefix,
                target_sub_lang=(target_lang or DEFAULT_TARGET_LANG),
            )
            if embed_mode == "none":
                return (
                    "✅ متن و SRT آماده شد (بدون چسباندن).",
                    str(txt_path),
                    str(srt_path),
                    None,
                    detected,
                )
            if not _check_ffmpeg():
                return (
                    "⚠️ ffmpeg در دسترس نیست؛ چسباندن ممکن نیست.",
                    str(txt_path),
                    str(srt_path),
                    None,
                    detected,
                )

            lang_code = target_lang or (detected or "und")
            try:
                soft_out = f"{OUTPUT_DIR}/{base}.{lang_code}.mp4"
                make_softsub_mp4(
                    str(p),
                    str(srt_path),
                    soft_out,
                    lang=lang_code,
                    reencode=MAX_COMPAT_REENCODE,
                )
                if embed_mode == "hard":
                    hard_out = f"{OUTPUT_DIR}/{base}.{lang_code}.hard.mp4"
                    burn_subs_to_video(
                        str(p),
                        str(srt_path),
                        hard_out,
                        style={"FontName": "Tahoma"},
                        fonts_dir=None,
                    )
                    return (
                        "✅ آماده شد (HardSub + SRT).",
                        str(txt_path),
                        str(srt_path),
                        hard_out,
                        detected,
                    )
                else:
                    return (
                        "✅ آماده شد (SoftSub + SRT).",
                        str(txt_path),
                        str(srt_path),
                        soft_out,
                        detected,
                    )
            except subprocess.CalledProcessError as e:
                try:
                    hard_out = f"{OUTPUT_DIR}/{base}.{lang_code}.hard.fallback.mp4"
                    burn_subs_to_video(str(p), str(srt_path), hard_out)
                    return (
                        "✅ SoftSub شکست خورد؛ HardSub ساخته شد.",
                        str(txt_path),
                        str(srt_path),
                        hard_out,
                        detected,
                    )
                except Exception as ee:
                    return (
                        f"⛔ چسباندن زیرنویس ناموفق: {e} / {ee} ",
                        str(txt_path),
                        str(srt_path),
                        None,
                        detected,
                    )

        # ناشناخته → تبدیل موقت
        if _check_ffmpeg():
            tmp_wav = f"{OUTPUT_DIR}/{base}.tmp.wav"
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(p), "-ar", "16000", "-ac", "1", tmp_wav],
                    check=True,
                )
                txt_path, srt_path, detected = transcribe_to_text_and_srt(
                    tmp_wav,
                    model_size=DEFAULT_MODEL,
                    device=DEFAULT_DEVICE,
                    force_language=(force_lang or DEFAULT_FORCE_LANG),
                    out_prefix=out_prefix,
                    target_sub_lang=(target_lang or DEFAULT_TARGET_LANG),
                )
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass
                return (
                    "✅ انجام شد (تبدیل موقت).",
                    str(txt_path),
                    str(srt_path),
                    None,
                    detected,
                )
            except Exception as e:
                return (f"⛔ تبدیل/پردازش ناموفق: {e}", None, None, None, None)

        return ("⛔ نوع ورودی پشتیبانی نمی‌شود.", None, None, None, None)

    except Exception as e:
        return (f"⛔ خطا: {e}", None, None, None, None)


# ===== Gradio (optional local UI) =====
if __name__ == "__main__":
    import gradio as gr

    with gr.Blocks(title="Subtitle Agent") as demo:
        gr.Markdown(
            "## 🎬 Subtitle Agent — فایل/لینک بده، متن/SRT بگیر، ویدیو با زیرنویس تحویل بگیر"
        )
        with gr.Row():
            video_in = gr.Video(sources=["upload"], label="آپلود ویدیو")
            audio_in = gr.Audio(sources=["upload"], type="filepath", label="آپلود صوت")
        with gr.Row():
            file_in = gr.File(
                label="آپلود فایل (ویدیو/صوت)",
                file_types=["video", "audio"],
                file_count="single",
            )
            url_in = gr.Textbox(label="یا لینک بده", placeholder="https://...")
        with gr.Row():
            target_lang = gr.Dropdown(
                choices=[
                    "fa",
                    "en",
                    "ar",
                    "fr",
                    "de",
                    "es",
                    "it",
                    "ru",
                    "tr",
                    "hi",
                    "ja",
                    "zh",
                ],
                value="fa",
                label="زبان خروجی (ترجمه)",
            )
            force_lang = gr.Textbox(
                label="اجبار زبان ورودی (اختیاری)",
                placeholder="خالی = تشخیص خودکار",
                value="",
            )
            embed_mode = gr.Radio(
                choices=["soft", "hard", "none"],
                value="soft",
                label="چسباندن زیرنویس روی ویدیو",
            )
            prefer_audio = gr.Checkbox(
                label="برای لینک‌ها: فقط صوت دانلود شود", value=False
            )
        go = gr.Button("🚀 اجرا")
        status = gr.Textbox(label="وضعیت", interactive=False)
        txt_out = gr.File(label="دانلود TXT")
        srt_out = gr.File(label="دانلود SRT")
        video_out = gr.File(label="دانلود ویدیو (اگر soft/hard)")
        go.click(
            fn=ui_process,
            inputs=[
                video_in,
                audio_in,
                file_in,
                url_in,
                target_lang,
                force_lang,
                embed_mode,
                prefer_audio,
            ],
            outputs=[status, txt_out, srt_out, video_out],
        )
    demo.queue().launch()
