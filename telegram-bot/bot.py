"""Standalone Okala Telegram bot with Redis-backed candidate invitation flow."""
from __future__ import annotations

import asyncio
import json
import io
import hashlib
import hmac
import logging
import os
import re
import uuid
from urllib.parse import urlsplit
from dataclasses import dataclass
from typing import Any

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import CallbackQuery, ErrorEvent, InlineKeyboardButton, InlineKeyboardMarkup, Message
from redis.asyncio import Redis

logger = logging.getLogger(__name__)
STATE_TTL_SECONDS = 30 * 60
REPORT_STATE_TTL_SECONDS = 15 * 60


@dataclass(frozen=True)
class Settings:
    token: str
    backend_url: str
    shared_secret: str
    speech_api_key: str = ""
    redis_url: str = "redis://redis:6379/0"
    frontend_url: str = ""
    diagnostic_fingerprint_key: str = ""


def load_settings() -> Settings:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    backend_url = os.getenv("BACKEND_URL", "http://backend:8000").strip().rstrip("/")
    shared_secret = os.getenv("TELEGRAM_BOT_SHARED_SECRET", "").strip()
    redis_url = os.getenv("REDIS_URL", "redis://redis:6379/0").strip()
    frontend_url = os.getenv("FRONTEND_URL", "").strip().rstrip("/")
    diagnostic_fingerprint_key = os.getenv("TELEGRAM_DIAGNOSTIC_FINGERPRINT_KEY", "").strip()
    speech_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN must be set")
    if not shared_secret:
        raise RuntimeError("TELEGRAM_BOT_SHARED_SECRET must be set")
    if not backend_url.startswith(("http://", "https://")):
        raise RuntimeError("BACKEND_URL must be an HTTP(S) URL")
    if not redis_url.startswith(("redis://", "rediss://")):
        raise RuntimeError("REDIS_URL must be a Redis URL")
    if diagnostic_fingerprint_key and len(diagnostic_fingerprint_key.encode()) < 32:
        raise RuntimeError("TELEGRAM_DIAGNOSTIC_FINGERPRINT_KEY must be at least 32 bytes")
    return Settings(token, backend_url, shared_secret, speech_api_key, redis_url, frontend_url, diagnostic_fingerprint_key)


def redis_endpoint_fingerprint(url: str, key: str = "") -> str:
    parsed = urlsplit(url)
    try:
        database = int((parsed.path or "/0").lstrip("/") or "0")
        port = parsed.port or (6380 if parsed.scheme == "rediss" else 6379)
    except ValueError:
        database, port = -1, -1
    endpoint = f"{parsed.scheme.lower()}://{(parsed.hostname or '').lower()}:{port}/db:{database}"
    digest = hmac.new(key.encode(), endpoint.encode(), hashlib.sha256).hexdigest() if len(key.encode()) >= 32 else hashlib.sha256(endpoint.encode()).hexdigest()
    return f"sha256:{digest[:16]} db:{database}"


def _state_key(telegram_user_id: int) -> str:
    return f"okala:telegram:assessment-flow:{telegram_user_id}"


def _report_state_key(chat_id: int, telegram_user_id: int) -> str:
    return f"okala:telegram:report-flow:{chat_id}:{telegram_user_id}"


def _agent_state_key(telegram_user_id: int) -> str:
    return f"okala:telegram:agent-flow:{telegram_user_id}"


def _parse_candidate_name(message: str) -> str | None:
    normalized = re.sub(r"\s+", " ", message.strip())
    patterns = (
        r"(?:برای|واسه)\s+(.+?)\s+(?:لینک|آزمون|امتحان)",
        r"(?:لینک|آزمون)\s+(?:برای|واسه)\s+(.+?)(?:\s+بساز|\s+ایجاد کن|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            name = match.group(1).strip(" ،,.:؛")
            if 2 <= len(name) <= 200:
                return name
    return None


def _split_name(full_name: str) -> tuple[str, str]:
    parts = full_name.strip().split()
    if len(parts) < 2:
        return (parts[0], "") if parts else ("", "")
    return parts[0], " ".join(parts[1:])


def _parse_contact(value: str) -> dict[str, str] | None:
    value = value.strip()
    email_match = re.search(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", value)
    if email_match:
        return {"email": email_match.group(0)}
    phone_match = re.search(r"\+?[0-9۰-۹٠-٩][0-9۰-۹٠-٩ ()-]{7,20}", value)
    if phone_match:
        raw_phone = phone_match.group(0).translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
        return {"phone": raw_phone, **({} if raw_phone.startswith("+") else {"phone_region": "IR"})}
    return None


def create_dispatcher(settings: Settings) -> Dispatcher:
    dispatcher = Dispatcher()
    client = httpx.AsyncClient(
        base_url=settings.backend_url,
        timeout=httpx.Timeout(15.0, connect=3.0),
        headers={"X-Telegram-Service-Secret": settings.shared_secret},
    )
    redis = Redis.from_url(settings.redis_url, decode_responses=True, socket_connect_timeout=2, socket_timeout=2)
    logger.info("telegram_redis_config redis_fingerprint=%s", redis_endpoint_fingerprint(settings.redis_url, settings.diagnostic_fingerprint_key))

    async def get_state(key: str) -> dict[str, Any] | None:
        try:
            raw = await redis.get(key)
        except Exception as error:
            logger.warning("Telegram Redis read failed (%s)", type(error).__name__)
            raise RuntimeError("Telegram state unavailable") from None
        if not raw:
            return None
        try:
            value = json.loads(raw)
            return value if isinstance(value, dict) else None
        except (TypeError, ValueError):
            await redis.delete(key)
            return None

    async def set_state(key: str, value: dict[str, Any], ttl: int = STATE_TTL_SECONDS) -> None:
        await redis.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)

    async def clear_state(key: str) -> None:
        await redis.delete(key, f"{key}:claim")

    async def claim_report(key: str) -> bool:
        return bool(await redis.set(f"{key}:claim", "1", ex=REPORT_STATE_TTL_SECONDS, nx=True))

    @dispatcher.shutdown()
    async def close_clients() -> None:
        await client.aclose()
        await redis.aclose()

    @dispatcher.message(Command("start"))
    async def start(message: Message) -> None:
        await message.answer("سلام! برای اتصال حساب کارمندی Okala از /link استفاده کنید.\n/help")

    @dispatcher.message(Command("help"))
    async def help_command(message: Message) -> None:
        await message.answer(
            "راهنمای ربات Okala\n/start - شروع\n/link - دریافت کد اتصال حساب\n"
            "/new_exam - ساخت لینک آزمون برای داوطلب\n/cancel - لغو فرایند جاری\n"
            "/templates - مشاهده قالب‌های آزمون\n/ask <متن> - پرسش از دستیار HR\n"
            "/ask --template <شناسه> <متن> - گزارش نمره یک قالب\n"
            "/about - درباره ربات\n/support - پشتیبانی"
        )

    @dispatcher.message(Command("link"))
    async def link(message: Message) -> None:
        if message.from_user is None:
            await message.answer("شناسه تلگرام شما قابل شناسایی نیست.")
            return
        try:
            correlation_id = uuid.uuid4().hex
            logger.info("telegram_challenge_request correlation_id=%s", correlation_id)
            response = await client.post("/api/v1/telegram/challenge", json={"telegram_user_id": message.from_user.id}, headers={"X-Correlation-ID": correlation_id})
            response.raise_for_status()
            code = response.json()["code"]
        except (httpx.HTTPError, ValueError, KeyError):
            await message.answer("فعلاً امکان ساخت کد اتصال وجود ندارد. کمی بعد دوباره تلاش کنید.")
            return
        await message.answer(
            f"کد اتصال شما: {code}\nشناسه پیگیری: {correlation_id}\nاین کد ۵ دقیقه اعتبار دارد و فقط یک‌بار قابل استفاده است. "
            "آن را در پنل Okala وارد کنید."
        )

    @dispatcher.message(Command("status"))
    async def status_command(message: Message) -> None:
        if message.from_user is None:
            await message.answer("شناسه تلگرام شما قابل شناسایی نیست.")
            return
        try:
            response = await client.post("/api/v1/telegram/resolve", json={"telegram_user_id": message.from_user.id})
            if response.status_code == 404:
                await message.answer("حسابی متصل نیست. ابتدا /link را انجام دهید.")
                return
            response.raise_for_status()
        except httpx.HTTPError:
            await message.answer("فعلاً امکان بررسی وضعیت اتصال وجود ندارد.")
            return
        await message.answer("حساب تلگرام شما به حساب کارمندی Okala متصل است.")

    @dispatcher.message(Command("templates"))
    async def templates_command(message: Message) -> None:
        if message.from_user is None:
            await message.answer("شناسه تلگرام شما قابل شناسایی نیست.")
            return
        try:
            response = await client.post(
                "/api/v1/assistant/telegram-templates",
                json={"telegram_user_id": message.from_user.id},
            )
            if response.status_code == 401:
                await message.answer("حساب شما متصل نیست یا دسترسی HR ندارید. ابتدا /link را انجام دهید.")
                return
            response.raise_for_status()
            data = response.json()
            items = data.get("items", [])
            if not items:
                await message.answer("قالب آزمونی برای نمایش وجود ندارد.")
                return
            lines = ["قالب‌های آزمون (برای گزارش نمره از شناسه استفاده کنید):"]
            lines.extend(f"{item['id']} — {item['name']} ({item['question_count']} سؤال)" for item in items)
            await message.answer("\n".join(lines))
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            await message.answer("فعلاً امکان دریافت فهرست قالب‌ها وجود ندارد.")


    async def show_template_keyboard(message: Message, prompt: str) -> bool:
        if message.from_user is None or message.chat is None:
            await message.answer("شناسه کاربر یا گفتگو قابل شناسایی نیست.")
            return False
        try:
            response = await client.post(
                "/api/v1/assistant/telegram-templates",
                json={"telegram_user_id": message.from_user.id},
            )
            if response.status_code == 401:
                await message.answer("حساب شما متصل نیست یا دسترسی HR ندارید. ابتدا /link را انجام دهید.")
                return False
            response.raise_for_status()
            items = response.json().get("items", [])
            templates = [
                {"id": int(item["id"]), "name": str(item["name"])}
                for item in items
            ]
            if not templates:
                await message.answer("قالب آزمونی برای انتخاب وجود ندارد.")
                return False
            key = _report_state_key(message.chat.id, message.from_user.id)
            await set_state(key, {
                "status": "pending",
                "telegram_user_id": message.from_user.id,
                "chat_id": message.chat.id,
                "question": prompt,
                "templates": templates,
            }, REPORT_STATE_TTL_SECONDS)
            keyboard = InlineKeyboardMarkup(inline_keyboard=[
                [InlineKeyboardButton(text=item["name"], callback_data=f"report:{item['id']}")]
                for item in templates
            ])
            await message.answer("برای تهیه گزارش، قالب آزمون را انتخاب کنید:", reply_markup=keyboard)
            return True
        except Exception as error:
            logger.warning("Telegram report template selection failed (%s)", type(error).__name__)
            await message.answer("فعلاً امکان دریافت قالب‌ها وجود ندارد. کمی بعد دوباره تلاش کنید.")
            return False

    @dispatcher.message(Command("new_exam"))
    async def new_exam(message: Message) -> None:
        if message.from_user is None:
            await message.answer("شناسه تلگرام شما قابل شناسایی نیست.")
            return
        await set_state(_state_key(message.from_user.id), {"step": "candidate_name"})
        await message.answer("نام و نام خانوادگی داوطلب را وارد کنید.")

    @dispatcher.message(Command("cancel"))
    async def cancel_flow(message: Message) -> None:
        if message.from_user is not None:
            await clear_state(_state_key(message.from_user.id))
            await clear_state(_agent_state_key(message.from_user.id))
            if message.chat is not None:
                await clear_state(_report_state_key(message.chat.id, message.from_user.id))
        await message.answer("فرایند ساخت لینک آزمون لغو شد.")

    # Match the Telegram command text explicitly as well as accepting the
    # group-chat form; this does not depend on Telegram supplying command entities.
    @dispatcher.message(F.text.regexp(r"^/agent(?:@[A-Za-z0-9_]+)?(?:\s|$)"))
    async def agent_command(message: Message) -> None:
        if message.from_user is None:
            await message.answer("شناسه تلگرام شما قابل شناسایی نیست.")
            return
        try:
            await set_state(
                _agent_state_key(message.from_user.id),
                {"status": "awaiting_message", "telegram_user_id": message.from_user.id},
            )
        except Exception as error:
            logger.warning("Telegram Agent state write failed (%s)", type(error).__name__)
            await message.answer("ذخیره وضعیت درخواست ممکن نشد. کمی بعد دوباره تلاش کنید.")
            return
        await message.answer("درخواست ساخت آزمون را در یک پیام متنی بنویسید. برای لغو /cancel را بزنید.")

    async def handle_agent_text(
        message: Message, user_id: int, prompt: str, state: dict[str, Any]
    ) -> None:
        key = _agent_state_key(user_id)
        if not prompt.strip():
            await message.answer("متن درخواست خالی است. لطفاً درخواست را بنویسید یا /cancel را بزنید.")
            return
        if state.get("status") == "awaiting_clarification":
            original = state.get("message")
            question = state.get("clarification_question")
            if not isinstance(original, str) or not isinstance(question, str):
                await clear_state(key)
                await message.answer("وضعیت درخواست معتبر نیست. لطفاً دوباره /agent را اجرا کنید.")
                return
            prompt = f"درخواست اولیه: {original}\nپاسخ به سؤال تکمیلی «{question}»: {prompt}"
        try:
            response = await client.post(
                "/api/v1/telegram/assessment/agent",
                json={"telegram_user_id": user_id, "message": prompt},
                timeout=httpx.Timeout(120.0, connect=3.0),
            )
            if response.status_code == 401:
                await clear_state(key)
                await message.answer("حساب شما متصل نیست یا دسترسی HR ندارید. ابتدا /link را انجام دهید.")
                return
            if response.status_code in {400, 422}:
                await clear_state(key)
                await message.answer("درخواست معتبر نیست. لطفاً آن را به صورت یک پیام متنی روشن ارسال کنید.")
                return
            if response.status_code == 409:
                await clear_state(key)
                await message.answer("ساخت آزمون با تعارض روبه‌رو شد و لینک جدیدی صادر نشد.")
                return
            if response.status_code == 404:
                await clear_state(key)
                await message.answer("قالب انتخاب‌شده دیگر در دسترس نیست. لطفاً درخواست را دوباره بررسی کنید.")
                return
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Invalid Telegram Agent response")
            if data.get("status") == "needs_clarification":
                question = data.get("clarification_question")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError("Invalid Telegram Agent clarification")
                await set_state(
                    key,
                    {
                        "status": "awaiting_clarification",
                        "telegram_user_id": user_id,
                        "message": prompt,
                        "clarification_question": question,
                    },
                )
                await message.answer(question)
                return
            if data.get("status") != "complete":
                raise ValueError("Invalid Telegram Agent status")
            candidate = data.get("candidate")
            template_id = data.get("exam_template_id")
            if (
                not isinstance(candidate, dict)
                or not isinstance(candidate.get("first_name"), str)
                or not candidate["first_name"].strip()
                or not isinstance(candidate.get("last_name"), str)
                or not candidate["last_name"].strip()
                or isinstance(template_id, bool)
                or not isinstance(template_id, int)
                or template_id <= 0
            ):
                raise ValueError("Invalid Telegram Agent details")
            phone, email = candidate.get("phone"), candidate.get("email")
            if not ((isinstance(phone, str) and phone.strip()) or (isinstance(email, str) and email.strip())):
                raise ValueError("Telegram Agent result has no contact")
            template_name = data.get("exam_template_name")
            invitation = data.get("invitation")
            invitation_url = invitation.get("invitation_url") if isinstance(invitation, dict) else None
            parsed_url = urlsplit(invitation_url) if isinstance(invitation_url, str) else None
            if (
                not isinstance(template_name, str)
                or not template_name.strip()
                or not isinstance(invitation, dict)
                or isinstance(invitation.get("exam_id"), bool)
                or not isinstance(invitation.get("exam_id"), int)
                or isinstance(invitation.get("invitation_id"), bool)
                or not isinstance(invitation.get("invitation_id"), int)
                or parsed_url is None
                or parsed_url.scheme not in {"http", "https"}
                or not parsed_url.netloc
                or parsed_url.username is not None
                or parsed_url.password is not None
                or not parsed_url.path.startswith("/exam/inv/")
            ):
                raise ValueError("Backend did not return a confirmed invitation")
            contact_lines = []
            if isinstance(phone, str) and phone.strip():
                contact_lines.append(f"شماره تلفن: {phone}")
            if isinstance(email, str) and email.strip():
                contact_lines.append(f"ایمیل: {email}")
            summary = (
                "آزمون و دعوت‌نامه با موفقیت ساخته شد.\n"
                f"داوطلب: {candidate['first_name'].strip()} {candidate['last_name'].strip()}\n"
                + "\n".join(contact_lines)
                + f"\nقالب آزمون: {template_name} (شناسه {template_id})\n"
                + f"لینک اختصاصی آزمون: {invitation_url}"
            )
            await clear_state(key)
            await message.answer(summary)
        except httpx.TimeoutException:
            logger.warning("Telegram Agent Backend request timed out")
            await clear_state(key)
            await message.answer("مهلت دریافت پاسخ به پایان رسید. لطفاً کمی بعد دوباره تلاش کنید.")
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            await clear_state(key)
            await message.answer("دریافت پاسخ از سرور ناموفق بود. کمی بعد دوباره تلاش کنید.")

    async def ask_assistant(message: Message, prompt: str, exam_template_id: int | None = None) -> None:
        if message.from_user is None:
            await message.answer("شناسه تلگرام شما قابل شناسایی نیست.")
            return
        if not prompt.strip():
            await message.answer("پرسش خود را پس از /ask بنویسید.")
            return
        try:
            response = await client.post(
                "/api/v1/assistant/telegram-chat",
                json={
                    "telegram_user_id": message.from_user.id,
                    "message": prompt,
                    "exam_template_id": exam_template_id,
                },
            )
            if response.status_code == 401:
                await message.answer("حساب شما متصل نیست یا دسترسی HR ندارید. ابتدا /link را انجام دهید.")
                return
            response.raise_for_status()
            data = response.json()
            answer = data.get("answer", "")
            if data.get("requires_exam_template_selection"):
                await show_template_keyboard(message, prompt.strip())
                return
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Invalid assistant response")
        except (httpx.HTTPError, ValueError, TypeError):
            await message.answer("دستیار فعلاً در دسترس نیست. کمی بعد دوباره تلاش کنید.")
            return
        for offset in range(0, len(answer), 4000):
            await message.answer(answer[offset:offset + 4000])

    @dispatcher.message(Command("ask"))
    async def ask_command(message: Message) -> None:
        text = message.text or ""
        _, _, prompt = text.partition(" ")
        template_id = None
        if prompt.startswith("--template "):
            _, _, remainder = prompt.partition(" ")
            raw_id, separator, prompt = remainder.partition(" ")
            try:
                template_id = int(raw_id)
            except ValueError:
                await message.answer("شناسه قالب نامعتبر است. نمونه: /ask --template 12 میانگین نمرات")
                return
            if not separator or template_id <= 0:
                await message.answer("متن گزارش را پس از شناسه قالب وارد کنید.")
                return
        await ask_assistant(message, prompt, template_id)

    async def natural_language_report(message: Message, prompt: str) -> None:
        try:
            response = await client.post(
                "/api/v1/assistant/telegram-chat",
                json={"telegram_user_id": message.from_user.id, "message": prompt, "exam_template_id": None},
            )
            if response.status_code == 401:
                await message.answer("حساب شما متصل نیست یا دسترسی HR ندارید. ابتدا /link را انجام دهید.")
                return
            response.raise_for_status()
            data = response.json()
            if data.get("requires_exam_template_selection"):
                await show_template_keyboard(message, prompt)
                return
            answer = data.get("answer", "")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Invalid assistant response")
        except (httpx.HTTPError, ValueError, TypeError):
            await message.answer("دستیار فعلاً در دسترس نیست. کمی بعد دوباره تلاش کنید.")
            return
        for offset in range(0, len(answer), 4000):
            await message.answer(answer[offset:offset + 4000])

    @dispatcher.callback_query(F.data.startswith("report:"))
    async def select_report_template(callback: CallbackQuery) -> None:
        if callback.from_user is None or callback.message is None:
            await callback.answer("این انتخاب معتبر نیست.", show_alert=True)
            return
        chat_id = callback.message.chat.id
        key = _report_state_key(chat_id, callback.from_user.id)
        try:
            raw_id = callback.data.partition(":")[2] if callback.data else ""
            template_id = int(raw_id)
            if template_id <= 0:
                raise ValueError
        except ValueError:
            await callback.answer("شناسه قالب نامعتبر است.", show_alert=True)
            return
        try:
            state = await get_state(key)
            if not state or state.get("status") != "pending":
                await callback.answer("این درخواست منقضی شده یا قبلاً انجام شده است.", show_alert=True)
                return
            if state.get("telegram_user_id") != callback.from_user.id or state.get("chat_id") != chat_id:
                await callback.answer("این انتخاب متعلق به شما نیست.", show_alert=True)
                return
            templates = state.get("templates", [])
            if not any(item.get("id") == template_id for item in templates if isinstance(item, dict)):
                await callback.answer("قالب انتخاب‌شده معتبر نیست.", show_alert=True)
                return
            if not await claim_report(key):
                await callback.answer("این گزارش قبلاً در حال اجرا یا تکمیل شده است.", show_alert=True)
                return
            state["status"] = "processing"
            await set_state(key, state, REPORT_STATE_TTL_SECONDS)
            await callback.answer("گزارش در حال آماده‌سازی است.")
            response = await client.post(
                "/api/v1/assistant/telegram-chat",
                json={"telegram_user_id": callback.from_user.id, "message": state["question"], "exam_template_id": template_id},
            )
            if response.status_code == 401:
                await callback.message.answer("حساب شما متصل نیست یا دسترسی HR ندارید. ابتدا /link را انجام دهید.")
                await clear_state(key)
                return
            response.raise_for_status()
            answer = response.json().get("answer", "")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Invalid assistant response")
            await clear_state(key)
            for offset in range(0, len(answer), 4000):
                await callback.message.answer(answer[offset:offset + 4000])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            await clear_state(key)
            await callback.message.answer("اجرای گزارش ناموفق بود. لطفاً درخواست را دوباره ارسال کنید.")
        except Exception as error:
            logger.warning("Telegram report callback failed (%s)", type(error).__name__)
            try:
                await clear_state(key)
            except Exception:
                pass
            await callback.message.answer("اجرای گزارش ناموفق بود. لطفاً کمی بعد دوباره تلاش کنید.")

    @dispatcher.message(Command("about"))
    async def about(message: Message) -> None:
        await message.answer("ربات رسمی اتصال و دسترسی تلگرامی Okala است.")

    @dispatcher.message(Command("support"))
    async def support(message: Message) -> None:
        await message.answer("برای پشتیبانی، لطفاً از مسیرهای رسمی ارتباطی Okala استفاده کنید.")

    async def handle_candidate_text(message: Message, user_id: int, text: str, state: dict[str, Any]) -> None:
        step = state.get("step")
        if step == "candidate_name":
            if len(text) < 2 or len(text) > 200:
                await message.answer("نام داوطلب معتبر نیست. نام و نام خانوادگی را دوباره وارد کنید.")
                return
            state["candidate_name"] = text
            state["step"] = "contact"
            await set_state(_state_key(user_id), state)
            await message.answer("ایمیل یا شماره تلفن داوطلب را وارد کنید.")
            return

        if step == "contact":
            contact = _parse_contact(text)
            if contact is None:
                await message.answer("لطفاً یک ایمیل معتبر یا شماره تلفن وارد کنید.")
                return
            state.update(contact)
            state["step"] = "template"
            try:
                response = await client.post("/api/v1/telegram/assessment/templates", json={"telegram_user_id": user_id})
                if response.status_code == 401:
                    await clear_state(_state_key(user_id))
                    await message.answer("حساب متصل نیست یا دسترسی HR ندارید. ابتدا /link را انجام دهید.")
                    return
                response.raise_for_status()
                items = response.json().get("items", [])
                if not items:
                    await clear_state(_state_key(user_id))
                    await message.answer("قالب آزمونی برای انتخاب وجود ندارد.")
                    return
                state["templates"] = [{"id": int(item["id"]), "name": str(item["name"]), "question_count": int(item["question_count"])} for item in items]
                await set_state(_state_key(user_id), state)
                lines = ["قالب آزمون موردنظر را با شماره انتخاب کنید:"]
                lines.extend(f"{i}. {item['name']} ({item['question_count']} سؤال)" for i, item in enumerate(state["templates"], 1))
                await message.answer("\n".join(lines))
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                await clear_state(_state_key(user_id))
                await message.answer("دریافت قالب‌ها ناموفق بود. دوباره /new_exam را اجرا کنید.")
            return

        if step == "template":
            try:
                index = int(text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")))
            except ValueError:
                index = 0
            templates = state.get("templates", [])
            if not 1 <= index <= len(templates):
                await message.answer("شماره قالب معتبر نیست. یکی از شماره‌های فهرست را ارسال کنید.")
                return
            selected = templates[index - 1]
            state["exam_template_id"] = selected["id"]
            state["template_name"] = selected["name"]
            state["step"] = "confirm"
            await set_state(_state_key(user_id), state)
            await message.answer(
                f"لطفاً اطلاعات را تأیید کنید:\nداوطلب: {state['candidate_name']}\n"
                f"قالب: {selected['name']}\nمدت آزمون: ۲۵ دقیقه\nاعتبار لینک: ۲۴ ساعت\n"
                "برای ساخت لینک «بله» و برای لغو /cancel را بفرستید."
            )
            return

        if step == "confirm":
            if text.casefold() not in {"بله", "بلی", "yes", "y", "تأیید", "تایید"}:
                if text.casefold() in {"خیر", "نه", "no", "n"}:
                    await clear_state(_state_key(user_id))
                    await message.answer("فرایند لغو شد.")
                else:
                    await message.answer("برای ساخت لینک «بله» را ارسال کنید یا /cancel را بزنید.")
                return
            first_name, last_name = _split_name(state.get("candidate_name", ""))
            if not last_name:
                state["step"] = "candidate_name"
                await set_state(_state_key(user_id), state)
                await message.answer("لطفاً نام و نام خانوادگی داوطلب را کامل وارد کنید.")
                return
            payload = {
                "telegram_user_id": user_id,
                "first_name": first_name,
                "last_name": last_name,
                "exam_template_id": state["exam_template_id"],
                **({"email": state["email"]} if state.get("email") else {}),
                **({"phone": state["phone"]} if state.get("phone") else {}),
                **({"phone_region": state["phone_region"]} if state.get("phone_region") else {}),
            }
            await clear_state(_state_key(user_id))
            try:
                response = await client.post("/api/v1/telegram/assessment/invitations", json=payload)
                if response.status_code == 401:
                    await message.answer("حساب متصل نیست یا دسترسی HR ندارید. ابتدا /link را انجام دهید.")
                    return
                if response.status_code == 422:
                    await message.answer("قالب انتخاب‌شده برای انتشار آماده نیست یا اطلاعات داوطلب معتبر نیست.")
                    return
                response.raise_for_status()
                data = response.json()
                await message.answer(
                    f"لینک آزمون برای {data['candidate_name']} ساخته شد.\n"
                    f"قالب: {data['template_name']}\nمدت آزمون: {data['duration_minutes']} دقیقه\n"
                    f"اعتبار تا: {data['available_until']}\n{data['invitation_url']}"
                )
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                await message.answer("ساخت لینک آزمون ناموفق بود. لطفاً وضعیت آزمون را در پنل بررسی کنید.")
            return

        await clear_state(_state_key(user_id))
        await message.answer("مرحله مکالمه معتبر نیست. لطفاً /new_exam را دوباره اجرا کنید.")


    async def transcribe_voice(message: Message) -> str | None:
        if not settings.speech_api_key:
            await message.answer("دریافت پیام صوتی فعال نیست؛ مدیر سیستم باید OPENAI_API_KEY را در تنظیمات محیطی بات قرار دهد.")
            return None
        voice = message.voice
        if voice is None or (voice.file_size is not None and voice.file_size > 20 * 1024 * 1024):
            await message.answer("حجم پیام صوتی بیش از حد مجاز است. لطفاً یک پیام کوتاه‌تر ارسال کنید.")
            return None
        try:
            telegram_file = await message.bot.get_file(voice.file_id)
            if not telegram_file.file_path:
                raise ValueError("Telegram voice file path is missing")
            audio_buffer = io.BytesIO()
            await message.bot.download_file(telegram_file.file_path, destination=audio_buffer)
            audio = audio_buffer.getvalue()
            if not audio or len(audio) > 20 * 1024 * 1024:
                await message.answer("فایل صوتی خالی یا بزرگ‌تر از حد مجاز است.")
                return None
            async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0)) as speech_client:
                response = await speech_client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {settings.speech_api_key}"},
                    data={"model": "gpt-4o-mini-transcribe", "language": "fa", "response_format": "json"},
                    files={"file": ("voice.ogg", audio, "audio/ogg")},
                )
                response.raise_for_status()
                transcript = response.json().get("text")
            if not isinstance(transcript, str) or not transcript.strip():
                await message.answer("متن قابل تشخیصی از پیام صوتی دریافت نشد. لطفاً دوباره واضح‌تر ارسال کنید.")
                return None
            return transcript.strip()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            logger.warning("Telegram voice transcription failed (%s)", type(error).__name__)
            await message.answer("تبدیل پیام صوتی به متن ناموفق بود. لطفاً کمی بعد دوباره تلاش کنید.")
            return None

    async def process_user_text(message: Message, text: str) -> None:
        if message.from_user is None:
            await message.answer("پیام قابل پردازش نیست.")
            return
        user_id = message.from_user.id
        try:
            state = await get_state(_state_key(user_id))
            if state is not None:
                await handle_candidate_text(message, user_id, text.strip(), state)
                return
            agent_state = await get_state(_agent_state_key(user_id))
            if agent_state is not None:
                await handle_agent_text(message, user_id, text.strip(), agent_state)
                return
            if not text.strip():
                await message.answer("پیام قابل پردازش نیست.")
                return
            await natural_language_report(message, text.strip())
        except Exception as error:
            logger.warning("Telegram text processing failed (%s)", type(error).__name__)
            await message.answer("دستیار فعلاً در دسترس نیست. کمی بعد دوباره تلاش کنید.")

    @dispatcher.message(F.voice)
    async def handle_voice_message(message: Message) -> None:
        transcript = await transcribe_voice(message)
        if transcript is None:
            return
        await message.answer(f"متن تشخیص‌داده‌شده: «{transcript}»")
        await process_user_text(message, transcript)

    @dispatcher.message(F.text & ~F.text.startswith("/"))
    async def handle_text_message(message: Message) -> None:
        if message.from_user is None or not message.text:
            await message.answer("پیام متنی معتبر نیست.")
            return
        await process_user_text(message, message.text.strip())

    @dispatcher.message()
    async def handle_unsupported_message(message: Message) -> None:
        await message.answer("این نوع پیام پشتیبانی نمی‌شود. /help")

    @dispatcher.errors()
    async def handle_update_error(event: ErrorEvent) -> bool:
        logger.warning("Telegram update handler failed (%s)", type(event.exception).__name__)
        return True

    return dispatcher


async def main() -> None:
    settings = load_settings()
    bot = Bot(token=settings.token)
    dispatcher = create_dispatcher(settings)
    try:
        logger.info("Starting Telegram long polling")
        await dispatcher.start_polling(bot, allowed_updates=dispatcher.resolve_used_update_types())
    except Exception as error:
        logger.error("Telegram polling stopped (%s)", type(error).__name__)
        raise SystemExit(1) from None
    finally:
        await bot.session.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    asyncio.run(main())
