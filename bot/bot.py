# bot/bot.py
import logging
import mimetypes
import os
from pathlib import Path
from typing import Optional

import aiohttp
from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ---------- Init ----------
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

STATE = {
    "target_language": "fa",  # مقصد
    "source_language": "auto",  # مبدأ: auto = تشخیص خودکار
    "prefer_audio": False,  # /mode audio|video
}


# ---------- Helpers ----------
def _is_url(text: str) -> bool:
    return text.startswith("http://") or text.startswith("https://")


async def _post_json_to_api(endpoint: str, payload: dict) -> dict:
    url = f"{API_BASE_URL}{endpoint}"
    async with aiohttp.ClientSession() as sess:
        async with sess.post(url, json=payload, timeout=None) as resp:
            resp.raise_for_status()
            return await resp.json()


async def _download_to_temp_and_send(
    url_path: Optional[str],
    update: Update,
    kind: str = "document",  # "document" | "video"
    filename_hint: Optional[str] = None,
):
    """دانلود از API و آپلود به کاربر (fallback زمانی که فایل لوکال نداریم)."""
    if not url_path:
        return
    full_url = f"{API_BASE_URL}{url_path}"
    tmp_dir = Path("outputs/bot_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    name_guess = filename_hint or Path(url_path).name
    tmp_path = tmp_dir / name_guess

    try:
        async with aiohttp.ClientSession() as sess:
            async with sess.get(full_url, timeout=None) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as f:
                    async for chunk in resp.content.iter_chunked(1024 * 256):
                        if chunk:
                            f.write(chunk)
        if kind == "video":
            async with tmp_path.open("rb") as f:
                await update.message.reply_video(video=f, supports_streaming=True)
        else:
            mime, _ = mimetypes.guess_type(tmp_path.name)
            async with tmp_path.open("rb") as f:
                await update.message.reply_document(
                    document=f,
                    filename=tmp_path.name,
                    mime_type=mime or "application/octet-stream",
                )
    except Exception as e:
        logging.exception("download/send failed")
        await update.message.reply_text(
            f"🔗 لینک: {full_url}\n(دانلود مستقیم ناموفق بود: {e})"
        )
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


async def _send_local_or_url(
    update: Update,
    local_path: Optional[str],
    url_path: Optional[str],
    kind: str,
    filename_hint: Optional[str] = None,
):
    """اول تلاش می‌کند فایل محلی روی همین سرور را آپلود کند؛ اگر نبود، از URL دانلود می‌کند."""
    if local_path and Path(local_path).exists():
        if kind == "video":
            async with open(local_path, "rb") as f:
                await update.message.reply_video(video=f, supports_streaming=True)
        else:
            mime, _ = mimetypes.guess_type(local_path)
            async with open(local_path, "rb") as f:
                await update.message.reply_document(
                    document=f,
                    filename=filename_hint or Path(local_path).name,
                    mime_type=mime or "application/octet-stream",
                )
        return
    await _download_to_temp_and_send(
        url_path, update, kind=kind, filename_hint=filename_hint
    )


# ---------- Commands ----------
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "سلام 👋\n\n"
        "من می‌تونم برای فایل‌های ویدیویی یا صوتی شما *ترجمه و زیرنویس* بسازم و نتیجه را به‌صورت "
        "*ویدئوی دارای زیرنویس چسبیده* برگردونم. در کنار آن، فایل زیرنویس (.srt) هم جداگانه ارسال می‌شود.\n\n"
        "یک ویدیو یا فایل صوتی بفرست، یا لینک ویدیوی خودت رو ارسال کن.\n"
        "برای راهنما: /help"
    )
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "📖 *راهنمای استفاده*\n\n"
        "🔤 *زبان مقصد*\n"
        "`/language fa` → خروجی فارسی\n"
        "`/language en` → خروجی انگلیسی\n\n"
        "🔎 *زبان مبدأ*\n"
        "`/source auto` → تشخیص خودکار (پیش‌فرض)\n"
        "`/source en` → اجبار مبدأ به انگلیسی (نمونه)\n\n"
        "🎧 *انتخاب حالت ورودی*\n"
        "`/mode video` → پردازش ویدیو (پیش‌فرض)\n"
        "`/mode audio` → پردازش فایل صوتی\n\n"
        "📥 *ورودی‌ها*: ارسال فایل ویدیو/صوت یا لینک (http/https)\n"
        "📤 *خروجی‌ها*: 🎬 ویدئو Hard-Sub + 📄 SRT + 📝 متن"
    )
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)


async def cmd_language(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        return await update.message.reply_text(
            f"🌐 زبان مقصد فعلی: *{STATE['target_language']}*\n"
            "نمونه: `/language fa` یا `/language en`",
            parse_mode=ParseMode.MARKDOWN,
        )
    STATE["target_language"] = context.args[0].lower()
    await update.message.reply_text(
        f"✅ زبان مقصد روی *{STATE['target_language']}* تنظیم شد.",
        parse_mode=ParseMode.MARKDOWN,
    )


async def cmd_source(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        return await update.message.reply_text(
            f"🔎 مبدأ فعلی: *{STATE['source_language']}*\n"
            "نمونه‌ها: `/source auto` یا `/source en` یا `/source fr`",
            parse_mode=ParseMode.MARKDOWN,
        )
    STATE["source_language"] = context.args[0].lower()
    await update.message.reply_text(
        f"✅ زبان مبدأ روی *{STATE['source_language']}* تنظیم شد. (auto = تشخیص خودکار)",
        parse_mode=ParseMode.MARKDOWN,
    )


async def cmd_mode(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args or context.args[0].lower() not in {"audio", "video"}:
        return await update.message.reply_text(
            f"حالت فعلی: *{'audio' if STATE['prefer_audio'] else 'video'}*\n"
            "نمونه: `/mode audio` یا `/mode video`",
            parse_mode=ParseMode.MARKDOWN,
        )
    STATE["prefer_audio"] = context.args[0].lower() == "audio"
    await update.message.reply_text(
        f"✅ حالت پردازش روی *{'audio' if STATE['prefer_audio'] else 'video'}* تنظیم شد.",
        parse_mode=ParseMode.MARKDOWN,
    )


# ---------- Handlers ----------
async def handle_media(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    file_obj = msg.video or msg.document or msg.audio or msg.voice
    if not file_obj:
        return await msg.reply_text(
            "⛔ لطفاً یک فایل ویدیویی یا صوتی ارسال کن، یا لینک بفرست."
        )

    status = await msg.reply_text("🔧 فایل دریافت شد. در حال آپلود و پردازش…")

    try:
        tg_file = await file_obj.get_file()
        tmp_dir = Path("outputs/uploads")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = (
            tmp_dir
            / f"{tg_file.file_unique_id}_{getattr(file_obj, 'file_name', 'upload.bin')}"
        )
        await tg_file.download_to_drive(custom_path=str(tmp_path))

        # فرم برای API
        form = {
            "target_lang": STATE["target_language"],
            "force_lang": (
                "" if STATE["source_language"] == "auto" else STATE["source_language"]
            ),
            "embed_mode": "hard",
            "prefer_audio": STATE["prefer_audio"],
        }

        data = aiohttp.FormData()
        for k, v in form.items():
            data.add_field(k, str(v))

        mime, _ = mimetypes.guess_type(tmp_path.name)
        mime = mime or "application/octet-stream"

        with open(tmp_path, "rb") as f:
            field_name = "audio" if STATE["prefer_audio"] else "video"
            data.add_field(field_name, f, filename=tmp_path.name, content_type=mime)
            async with aiohttp.ClientSession() as sess:
                async with sess.post(
                    f"{API_BASE_URL}/process-upload", data=data, timeout=None
                ) as resp:
                    resp.raise_for_status()
                    result = await resp.json()
    except Exception as e:
        logging.exception("upload/process failed")
        return await status.edit_text(f"❌ خطا در پردازش فایل: {e}")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    det = result.get("detected_language")
    base_status = result.get("status", "✅ پردازش تمام شد.")
    if det:
        await status.edit_text(
            f"{base_status}\n🌍 زبان تشخیص‌شده: *{det}*", parse_mode=ParseMode.MARKDOWN
        )
    else:
        await status.edit_text(base_status)

    # اولویت با مسیر لوکال (اگر Bot و API روی یک VPS هستند)
    await _send_local_or_url(
        update, result.get("video_path_local"), result.get("video_url"), kind="video"
    )
    await _send_local_or_url(
        update, result.get("srt_path_local"), result.get("srt_url"), kind="document"
    )
    await _send_local_or_url(
        update, result.get("txt_path_local"), result.get("txt_url"), kind="document"
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.message.text or "").strip()
    if not _is_url(text):
        return await update.message.reply_text(
            "اگر لینک داری با http/https بفرست. برای فایل، ویدیو/صوت را ارسال کن."
        )

    status = await update.message.reply_text("🔗 لینک دریافت شد. در حال پردازش…")
    payload = {
        "url": text,
        "target_lang": STATE["target_language"],
        "force_lang": (
            "" if STATE["source_language"] == "auto" else STATE["source_language"]
        ),
        "embed_mode": "hard",
        "prefer_audio": STATE["prefer_audio"],
    }
    try:
        result = await _post_json_to_api("/process", payload)
    except Exception as e:
        return await status.edit_text(f"❌ خطا در پردازش لینک: {e}")

    det = result.get("detected_language")
    base_status = result.get("status", "✅ پردازش تمام شد.")
    if det:
        await status.edit_text(
            f"{base_status}\n🌍 زبان تشخیص‌شده: *{det}*", parse_mode=ParseMode.MARKDOWN
        )
    else:
        await status.edit_text(base_status)

    await _send_local_or_url(
        update, result.get("video_path_local"), result.get("video_url"), kind="video"
    )
    await _send_local_or_url(
        update, result.get("srt_path_local"), result.get("srt_url"), kind="document"
    )
    await _send_local_or_url(
        update, result.get("txt_path_local"), result.get("txt_url"), kind="document"
    )


def main():
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN در .env تنظیم نشده است.")
    print("API_BASE_URL =", API_BASE_URL)
    app = Application.builder().token(BOT_TOKEN).concurrent_updates(True).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("language", cmd_language))
    app.add_handler(CommandHandler("source", cmd_source))
    app.add_handler(CommandHandler("mode", cmd_mode))
    app.add_handler(
        MessageHandler(
            filters.VIDEO | filters.Document.VIDEO | filters.AUDIO | filters.VOICE,
            handle_media,
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_text))

    print("✅ Bot is starting… Press Ctrl+C to stop.")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
