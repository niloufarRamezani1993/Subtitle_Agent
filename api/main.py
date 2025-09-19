import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

print(">>> api.main loaded: ROBUST _run_core_process (5-tuple adapter) <<<")

# هسته
try:
    from core import app as core
except Exception as e:
    raise RuntimeError(
        "Importing app.py failed. If error mentions 'gradio', install it or "
        "move the Gradio UI under if __name__ == '__main__' in app.py"
    ) from e

OUTPUT_DIR = getattr(core, "OUTPUT_DIR", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(
    title="Subtitle Agent API",
    version="1.4.0",
    description="Upload/URL → TXT/SRT/Video (soft/hard) + detected language.",
)

app.mount("/files", StaticFiles(directory=OUTPUT_DIR), name="files")


# --------- Schemas ---------
class ProcessRequest(BaseModel):
    url: Optional[str] = None
    target_lang: Optional[str] = "fa"
    force_lang: Optional[str] = ""
    embed_mode: str = "hard"  # soft | hard | none (پیش‌فرض hard)
    prefer_audio: bool = False

    @field_validator("embed_mode")
    @classmethod
    def _valid_embed(cls, v: str):
        if v not in {"soft", "hard", "none"}:
            raise ValueError("embed_mode must be one of: soft|hard|none")
        return v


class ProcessResponse(BaseModel):
    status: str
    txt_url: Optional[str] = None
    srt_url: Optional[str] = None
    video_url: Optional[str] = None
    detected_language: Optional[str] = None
    # مسیرهای محلی برای استفادهٔ Bot روی همان سرور:
    txt_path_local: Optional[str] = None
    srt_path_local: Optional[str] = None
    video_path_local: Optional[str] = None


# --------- Helpers ---------
def _save_upload_to_disk(upload: UploadFile, subdir: str = "uploads") -> str:
    safe_name = f"{uuid.uuid4().hex}_{Path(upload.filename or 'file.bin').name}"
    target_dir = Path(OUTPUT_DIR) / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / safe_name
    with out_path.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return str(out_path)


def _to_public_url(local_path: Optional[str]) -> Optional[str]:
    if not local_path:
        return None
    try:
        p = Path(local_path).resolve()
        base = Path(OUTPUT_DIR).resolve()
        rel = p.relative_to(base)
        return f"/files/{rel.as_posix()}"
    except Exception:
        return None


# --- Adapter: همیشه خروجی ui_process را ۵تایی می‌کند ---
def _ui5(*args, **kwargs):
    out = core.ui_process(*args, **kwargs)
    if not isinstance(out, (tuple, list)):
        raise RuntimeError(f"ui_process returned non-tuple: {type(out)}")
    if len(out) == 4:
        status, txt, srt, vid = out
        return status, txt, srt, vid, None
    elif len(out) >= 5:
        return out[0], out[1], out[2], out[3], out[4]
    else:
        raise RuntimeError(f"Unexpected ui_process tuple size: {len(out)}")


def _run_core_process(
    *,
    video_path: Optional[str],
    audio_path: Optional[str],
    file_path: Optional[str],
    url: Optional[str],
    target_lang: Optional[str],
    force_lang: Optional[str],
    embed_mode: str,
    prefer_audio: bool,
) -> ProcessResponse:
    status, txt_path, srt_path, video_path_out, detected = _ui5(
        video_path,
        audio_path,
        file_path,
        url,
        target_lang,
        (force_lang or "").strip(),
        embed_mode,
        prefer_audio,
    )
    return ProcessResponse(
        status=status,
        txt_url=_to_public_url(txt_path),
        srt_url=_to_public_url(srt_path),
        video_url=_to_public_url(video_path_out),
        detected_language=detected,
        txt_path_local=txt_path,
        srt_path_local=srt_path,
        video_path_local=video_path_out,
    )


# --------- Endpoints ---------
@app.get("/", summary="Ping")
def root():
    return {"message": "Subtitle Agent API is up.", "outputs_dir": OUTPUT_DIR}


@app.get("/defaults", summary="Defaults")
def defaults():
    return {
        "DEFAULT_MODEL": getattr(core, "DEFAULT_MODEL", "small"),
        "DEFAULT_DEVICE": getattr(core, "DEFAULT_DEVICE", "cpu"),
        "DEFAULT_FORCE_LANG": getattr(core, "DEFAULT_FORCE_LANG", None),
        "DEFAULT_TARGET_LANG": getattr(core, "DEFAULT_TARGET_LANG", "fa"),
        "DEFAULT_EMBED": getattr(core, "DEFAULT_EMBED", "soft"),
        "OUTPUT_DIR": getattr(core, "OUTPUT_DIR", "outputs"),
    }


@app.post("/process", response_model=ProcessResponse, summary="Process via URL")
def process_via_url(body: ProcessRequest):
    if not body.url:
        raise HTTPException(
            status_code=400, detail="url لازم است یا از /process-upload استفاده کنید."
        )
    return _run_core_process(
        video_path=None,
        audio_path=None,
        file_path=None,
        url=body.url,
        target_lang=body.target_lang,
        force_lang=body.force_lang,
        embed_mode=body.embed_mode,
        prefer_audio=body.prefer_audio,
    )


@app.post(
    "/process-upload", response_model=ProcessResponse, summary="Process via Upload"
)
async def process_via_upload(
    file: UploadFile = File(None, description="فایل ویدیو/صوت (اختیاری)"),
    video: UploadFile = File(None, description="آپلود ویدیو (اختیاری)"),
    audio: UploadFile = File(None, description="آپلود صوت (اختیاری)"),
    url: Optional[str] = Form(None, description="می‌توانی به‌جای آپلود لینک بدهی"),
    target_lang: Optional[str] = Form("fa"),
    force_lang: Optional[str] = Form(""),
    embed_mode: str = Form("hard"),  # پیش‌فرض hard
    prefer_audio: bool = Form(False),
):
    video_path = _save_upload_to_disk(video) if video and video.filename else None
    audio_path = _save_upload_to_disk(audio) if audio and audio.filename else None
    file_path = _save_upload_to_disk(file) if file and file.filename else None

    return _run_core_process(
        video_path=video_path,
        audio_path=audio_path,
        file_path=file_path,
        url=url,
        target_lang=target_lang,
        force_lang=force_lang,
        embed_mode=embed_mode,
        prefer_audio=prefer_audio,
    )


@app.get("/download", response_class=FileResponse, summary="دانلود از outputs")
def download(
    path: str = Query(..., description="مسیر نسبی داخل outputs، مثل myvideo.fa.srt")
):
    full = (Path(OUTPUT_DIR) / path).resolve()
    base = Path(OUTPUT_DIR).resolve()
    try:
        full.relative_to(base)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid path.")
    if not full.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(str(full), filename=full.name)
