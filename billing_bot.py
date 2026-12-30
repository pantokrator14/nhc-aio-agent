"""Telegram billing & expense reporting mixin absorbed into the unified NELHEALTHCOACH bot."""

from __future__ import annotations

import asyncio
import calendar
import html
import io
import logging
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from billing_gemini import (
    BatchInvoiceExtraction,
    ExtractedInvoice,
    GroupedInvoiceItem,
    MonthExpenseSummary,
    analyze_invoice_batch,
    analyze_invoice_file,
    compute_month_expense_summary,
    generate_monthly_expense_report,
)
from billing_service import (
    BILLING_CATEGORIES,
    CATEGORY_NAME_BY_KEY,
    BillingMonthStructure,
    collect_previous_month_expense_report,
    create_or_update_monthly_expense_doc,
    ensure_month_billing_structure,
    fetch_invoice_payload_for_ai,
    format_invoice_upload_filename,
    get_invoice_record,
    get_month_invoices,
    get_monthly_report_record,
    invoices_are_exact_duplicates,
    link_merged_invoice,
    list_all_billing_periods,
    list_month_pending_invoices,
    reconcile_exact_duplicate_invoices,
    resolve_category_from_text,
    save_invoice_record,
    save_invoice_telegram_messages,
    save_monthly_report_record,
    set_invoice_status,
    update_invoice_category_in_drive_and_state,
)
from drive_service import (
    PDF_MIME_TYPE,
    DriveStorageQuotaError,
    _extract_docx_text,
    _extract_pdf_text,
    upload_file_to_drive,
)

if TYPE_CHECKING:
    from config import Settings

logger = logging.getLogger(__name__)


def parse_billing_period_args(
    args: list[str] | None,
    reference_now: datetime,
) -> tuple[str, str]:
    """Resolve `(year_str, month_str)` from command args (`anterior`, `11`, `2026/11`, `11/2026`)."""
    raw = " ".join(args or []).strip().lower()
    if not raw:
        return reference_now.strftime("%Y"), reference_now.strftime("%m")

    if raw in {"anterior", "prev", "mes anterior"}:
        y = reference_now.year
        m = reference_now.month - 1
        if m < 1:
            m = 12
            y -= 1
        return f"{y:04d}", f"{m:02d}"

    m_ym = re.fullmatch(r"(20\d{2})[/\-](\d{1,2})", raw)
    if m_ym:
        month_num = int(m_ym.group(2))
        if 1 <= month_num <= 12:
            return m_ym.group(1), f"{month_num:02d}"

    m_my = re.fullmatch(r"(\d{1,2})[/\-](20\d{2})", raw)
    if m_my:
        month_num = int(m_my.group(1))
        if 1 <= month_num <= 12:
            return m_my.group(2), f"{month_num:02d}"

    m_only = re.fullmatch(r"(\d{1,2})", raw)
    if m_only:
        month_num = int(m_only.group(1))
        if 1 <= month_num <= 12:
            return reference_now.strftime("%Y"), f"{month_num:02d}"

    return reference_now.strftime("%Y"), reference_now.strftime("%m")


def is_billing_report_eligible(year_str: str, month_str: str, now: datetime) -> bool:
    """Allow automatic monthly expense report generation only at month-end or for past months."""
    try:
        target_ym = (int(year_str), int(month_str))
    except (TypeError, ValueError):
        return False
    current_ym = (now.year, now.month)
    if target_ym < current_ym:
        return True
    if target_ym == current_ym:
        last_day = calendar.monthrange(now.year, now.month)[1]
        return now.day == last_day
    return False


def apply_manual_invoice_edits(
    record: dict[str, Any],
    instruction: str,
) -> tuple[dict[str, Any], list[str]]:
    """Apply explicit key/value edits (`monto: 45.50`, `proveedor: X`, `fecha: YYYY-MM-DD`, etc.)."""
    updated = dict(record)
    changes: list[str] = []
    text = instruction.strip()

    m_amt = re.search(
        r"(?:monto|total|precio|valor|amount)\s*[:=]?\s*\$?\s*([0-9]+(?:[.,][0-9]{1,2})?)",
        text,
        re.IGNORECASE,
    )
    if m_amt:
        val = round(float(m_amt.group(1).replace(",", ".")), 2)
        updated["total_amount"] = val
        if str(updated.get("currency", "USD")).upper() == "USD":
            updated["usd_equivalent"] = val
        changes.append(f"total={val:.2f}")

    m_usd = re.search(
        r"(?:usd|equivalente|dolares|dólares)\s*[:=]?\s*\$?\s*([0-9]+(?:[.,][0-9]{1,2})?)",
        text,
        re.IGNORECASE,
    )
    if m_usd:
        usd_val = round(float(m_usd.group(1).replace(",", ".")), 2)
        updated["usd_equivalent"] = usd_val
        changes.append(f"usd_equivalent={usd_val:.2f}")

    m_curr = re.search(r"(?:moneda|currency)\s*[:=]\s*([A-Za-z]{3})", text, re.IGNORECASE)
    if m_curr:
        curr = m_curr.group(1).upper()
        updated["currency"] = curr
        if curr == "USD":
            updated["usd_equivalent"] = float(updated.get("total_amount", 0.0) or 0.0)
        changes.append(f"currency={curr}")

    m_date = re.search(r"(?:fecha|date)\s*[:=]?\s*(20\d{2}-\d{2}-\d{2})", text, re.IGNORECASE)
    if m_date:
        updated["invoice_date"] = m_date.group(1)
        changes.append(f"fecha={m_date.group(1)}")

    m_vendor = re.search(r"(?:proveedor|vendor|servicio)\s*[:=]\s*([^\n,;]+)", text, re.IGNORECASE)
    if m_vendor:
        v = m_vendor.group(1).strip()
        updated["vendor"] = v
        changes.append(f"proveedor={v}")

    m_concept = re.search(r"(?:concepto|descripcion|descripción)\s*[:=]\s*([^\n;]+)", text, re.IGNORECASE)
    if m_concept:
        c = m_concept.group(1).strip()
        updated["concept"] = c
        changes.append(f"concepto={c}")

    m_num = re.search(r"(?:factura|numero|número|invoice)\s*[:=#]\s*([^\n,;]+)", text, re.IGNORECASE)
    if m_num:
        n = m_num.group(1).strip()
        updated["invoice_number"] = n
        changes.append(f"factura={n}")

    if not changes:
        m_plain = re.fullmatch(r"\$?\s*([0-9]+(?:[.,][0-9]{1,2})?)\s*(?:usd)?", text, re.IGNORECASE)
        if m_plain:
            val = round(float(m_plain.group(1).replace(",", ".")), 2)
            updated["total_amount"] = val
            if str(updated.get("currency", "USD")).upper() == "USD":
                updated["usd_equivalent"] = val
            changes.append(f"total={val:.2f}")

    return updated, changes


_CATEGORY_SHORT_LABELS: dict[str, str] = {
    "infraestructura_ia": "01. Infraestructura/IA",
    "diseno_edicion": "02. Diseño y Edición",
    "pautas_marketing": "03. Pautas y Marketing",
    "operaciones_otros": "04. Operaciones/Otros",
    "honorarios_profesionales": "05. Honorarios Prof.",
    "compra_equipos": "06. Compra de Equipos",
}


@dataclass(slots=True)
class InvoiceUploadItem:
    """One photo or document queued from Telegram for consolidated invoice processing."""

    tg_file_id: str
    file_name: str
    mime_type: str
    caption: str = ""
    media_group_id: str | None = None
    raw_bytes: bytes | None = None


@dataclass(slots=True)
class InvoiceBatch:
    """Debounced per-chat batch uniting split screenshots of the same invoice."""

    batch_id: str
    chat_id: int
    year_str: str
    month_str: str
    forced_category_key: str = ""
    forced_category_name: str = ""
    captions: list[str] = field(default_factory=list)
    items: list[InvoiceUploadItem] = field(default_factory=list)
    status_message: Any | None = None
    last_status_edit: float = 0.0
    flush_task: asyncio.Task[None] | None = None


def parse_billing_period_from_caption(
    caption: str,
    reference_now: datetime,
) -> tuple[str, str, bool]:
    """Extract optional billing period `(YYYY, MM, has_explicit)` from a Telegram caption."""
    raw = (caption or "").strip().lower()
    if re.search(r"\b(?:mes\s+anterior|anterior)\b", raw):
        y = reference_now.year
        m = reference_now.month - 1
        if m < 1:
            m = 12
            y -= 1
        return f"{y:04d}", f"{m:02d}", True

    m_ym = re.search(r"\b(20\d{2})[/\-](0?[1-9]|1[0-2])\b", raw)
    if m_ym:
        return m_ym.group(1), f"{int(m_ym.group(2)):02d}", True

    m_my = re.search(r"\b(0?[1-9]|1[0-2])[/\-](20\d{2})\b", raw)
    if m_my:
        return m_my.group(2), f"{int(m_my.group(1)):02d}", True

    return reference_now.strftime("%Y"), reference_now.strftime("%m"), False


def _file_version_sig_from_drive(meta: dict[str, Any]) -> str:
    return (
        f"{str(meta.get('md5Checksum', '')).strip()}|"
        f"{str(meta.get('modifiedTime', '')).strip()}|"
        f"{str(meta.get('size', '')).strip()}"
    )


class BillingBotMixin:
    """Mixin providing invoice scanning, Telegram uploads, expense reporting, and finance commands."""

    settings: Settings
    application: Any
    awaiting_invoice_edit_by_chat: dict[int, str]
    billing_scan_callback: Any
    capture_batch_delay_seconds: float

    def _get_invoice_batches(self) -> dict[int, InvoiceBatch]:
        batches = getattr(self, "_invoice_batches", None)
        if batches is None:
            batches = {}
            self._invoice_batches = batches  # type: ignore[attr-defined]
        return batches

    def _billing_drive_creds(self) -> Path:
        return self.settings.google_oauth_credentials or self.settings.google_application_credentials

    def _should_auto_update_billing_report(self, year_str: str, month_str: str) -> bool:
        return is_billing_report_eligible(year_str, month_str, self._get_reference_now())  # type: ignore[attr-defined]

    def _format_invoice_added_short_html(
        self,
        rec: dict[str, Any],
        *,
        doc_url: str = "",
    ) -> str:
        """Compact confirmation message when a new invoice is added to Drive/Telegram."""
        curr = str(rec.get("currency", "USD")).upper()
        total = float(rec.get("total_amount", 0.0) or 0.0)
        usd_eq = float(rec.get("usd_equivalent", 0.0) or 0.0)
        amt_str = f"${total:,.2f} {curr}" if curr == "USD" else f"{total:,.2f} {curr}"
        if curr != "USD" and usd_eq > 0:
            amt_str += f" (≈ ${usd_eq:,.2f} USD)"
        cat_name = str(rec.get("category_name", "N/D"))
        cat_source = str(rec.get("category_source", "")).upper()
        cat_badge = " (IA)" if cat_source == "AI" else (" (manual)" if cat_source == "MANUAL" else "")
        additional_files = [
            f for f in (rec.get("additional_files") or []) if isinstance(f, dict) and f.get("file_id")
        ]
        extra_files = f" ({1 + len(additional_files)} capturas)" if additional_files else ""
        msg = (
            f"🧾 Se agregó una nueva factura a la carpeta <b>{html.escape(cat_name)}</b>{cat_badge} "
            f"por un monto de <b>{html.escape(amt_str)}</b>{extra_files}."
        )
        links: list[str] = []
        if rec.get("web_view_link"):
            links.append(f"<a href=\"{html.escape(str(rec['web_view_link']))}\">Ver en Drive</a>")
        if doc_url:
            links.append(f"<a href=\"{html.escape(doc_url)}\">Informe mensual</a>")
        if links:
            msg += "\n🔗 " + " | ".join(links)
        return msg

    @staticmethod
    def _build_invoice_keyboard(file_id: str) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Confirmar", callback_data=f"inv_confirm:{file_id}"),
                    InlineKeyboardButton("✏️ Corregir", callback_data=f"inv_edit:{file_id}"),
                ],
                [
                    InlineKeyboardButton("📂 Cambiar categoría", callback_data=f"inv_catmenu:{file_id}"),
                    InlineKeyboardButton("🗑️ Ignorar", callback_data=f"inv_ignore:{file_id}"),
                ],
            ]
        )

    @staticmethod
    def _build_category_picker_keyboard(
        file_id: str,
        current_category_key: str = "",
    ) -> InlineKeyboardMarkup:
        buttons: list[InlineKeyboardButton] = []
        for idx, (cat_key, canonical_name) in enumerate(BILLING_CATEGORIES):
            short = _CATEGORY_SHORT_LABELS.get(cat_key, canonical_name)
            label = f"✓ {short}" if cat_key == current_category_key else short
            # Index keeps callback_data safely under Telegram's 64-byte cap.
            buttons.append(
                InlineKeyboardButton(label, callback_data=f"inv_setcat:{idx}|{file_id}")
            )
        rows = [buttons[i : i + 2] for i in range(0, len(buttons), 2)]
        rows.append([InlineKeyboardButton("↩️ Volver", callback_data=f"inv_catback:{file_id}")])
        return InlineKeyboardMarkup(rows)

    @staticmethod
    def _format_invoice_html(
        rec: dict[str, Any],
        header: str = "🧾 Nueva factura detectada",
        *,
        doc_url: str = "",
    ) -> str:
        curr = str(rec.get("currency", "USD")).upper()
        total = float(rec.get("total_amount", 0.0) or 0.0)
        usd_eq = float(rec.get("usd_equivalent", 0.0) or 0.0)
        amt_str = f"{total:,.2f} {curr}"
        if curr != "USD" and usd_eq > 0:
            amt_str += f" (≈ ${usd_eq:,.2f} USD)"

        cat_name = str(rec.get("category_name", "N/D"))
        cat_source = str(rec.get("category_source", "")).upper()
        cat_badge = ""
        if cat_source == "AI":
            cat_badge = " (IA)"
        elif cat_source == "MANUAL":
            cat_badge = " (manual)"

        additional_files = [
            f for f in (rec.get("additional_files") or []) if isinstance(f, dict) and f.get("file_id")
        ]
        total_files = 1 + len(additional_files)
        primary_name = str(rec.get("file_name", rec.get("file_id", "")))

        lines = [
            f"<b>{html.escape(header)}</b>",
            f"📂 <b>Categoría:</b> {html.escape(cat_name)}{cat_badge}",
        ]
        cat_reason = str(rec.get("category_reasoning", "")).strip()
        if cat_reason and cat_source == "AI":
            lines.append(f"   <i>↳ {html.escape(cat_reason)}</i>")

        if total_files > 1:
            lines.append(
                f"📎 <b>Archivos:</b> <b>{total_files} capturas consolidadas</b> "
                f"(<code>{html.escape(primary_name)}</code> + {len(additional_files)})"
            )
        else:
            lines.append(f"📄 <b>Archivo:</b> <code>{html.escape(primary_name)}</code>")

        lines.extend(
            [
                f"🏢 <b>Proveedor:</b> {html.escape(str(rec.get('vendor') or 'No identificado'))}",
                f"📅 <b>Fecha:</b> <code>{html.escape(str(rec.get('invoice_date') or 'N/D'))}</code>",
                f"💵 <b>Monto:</b> <b>{html.escape(amt_str)}</b>",
                f"📝 <b>Concepto:</b> {html.escape(str(rec.get('concept') or 'N/D'))}",
            ]
        )
        if rec.get("invoice_number"):
            lines.append(f"🔢 <b>Factura #:</b> <code>{html.escape(str(rec['invoice_number']))}</code>")
        if rec.get("payment_method"):
            lines.append(f"💳 <b>Método:</b> {html.escape(str(rec['payment_method']))}")
        lines.append(
            f"🏷️ <b>Tipo:</b> {html.escape(str(rec.get('billing_type', 'OTRO')))} | "
            f"<b>Confianza:</b> {html.escape(str(rec.get('confidence', 'MEDIA')))}"
        )
        if rec.get("notes"):
            lines.append(f"💡 <i>{html.escape(str(rec['notes']))}</i>")

        links: list[str] = []
        if rec.get("web_view_link"):
            links.append(f"<a href=\"{html.escape(str(rec['web_view_link']))}\">Ver en Drive</a>")
        if doc_url:
            links.append(f"<a href=\"{html.escape(doc_url)}\">Informe mensual</a>")
        if links:
            lines.append("🔗 " + " | ".join(links))
        return "\n".join(lines)

    async def _edit_existing_invoice_card(
        self,
        rec: dict[str, Any],
        *,
        header: str,
        doc_url: str = "",
        keep_keyboard: bool = True,
    ) -> bool:
        """Try editing any stored Telegram card message(s) for `rec` in place."""
        if self.application is None:
            return False
        tg_msgs = rec.get("telegram_messages") or {}
        if not isinstance(tg_msgs, dict) or not tg_msgs:
            return False

        file_id = str(rec.get("file_id", ""))
        reply_markup = self._build_invoice_keyboard(file_id) if keep_keyboard and file_id else None
        text = self._format_invoice_html(rec, header=header, doc_url=doc_url)
        edited_any = False
        for raw_cid, raw_mid in tg_msgs.items():
            try:
                cid = int(raw_cid)
                mid = int(raw_mid)
                await self.application.bot.edit_message_text(
                    chat_id=cid,
                    message_id=mid,
                    text=text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=reply_markup,
                    disable_web_page_preview=True,
                )
                edited_any = True
            except Exception as exc:
                logger.debug(
                    "No se pudo editar tarjeta de factura %s en chat=%s msg=%s: %s",
                    file_id,
                    raw_cid,
                    raw_mid,
                    exc,
                )
        return edited_any

    async def _send_admin_invoice_card(
        self,
        file_id: str,
        rec: dict[str, Any],
        *,
        header: str = "🧾 Nueva factura detectada",
        doc_url: str = "",
        short: bool = False,
    ) -> None:
        """Send an invoice card to admins and persist `(chat_id -> message_id)` for in-place updates."""
        text = (
            self._format_invoice_added_short_html(rec, doc_url=doc_url)
            if short
            else self._format_invoice_html(rec, header=header, doc_url=doc_url)
        )
        markup = self._build_invoice_keyboard(file_id)
        if self.application is None:
            await self._send_admin_message(text=text, reply_markup=markup)  # type: ignore[attr-defined]
            return

        sent_map: dict[int, int] = {}
        for chat_id in self.settings.telegram_admin_chat_ids:
            try:
                sent = await self.application.bot.send_message(
                    chat_id=chat_id,
                    text=text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=markup,
                    disable_web_page_preview=True,
                )
                mid = getattr(sent, "message_id", None)
                if isinstance(mid, int):
                    sent_map[chat_id] = mid
            except Exception as exc:
                logger.warning("No se pudo enviar tarjeta de factura %s a chat=%s: %s", file_id, chat_id, exc)
        if sent_map:
            await asyncio.to_thread(
                save_invoice_telegram_messages,
                file_id,
                sent_map,
                self.settings.state_file_path,
            )

    async def process_billing_period(
        self,
        *,
        year_str: str | None = None,
        month_str: str | None = None,
        notify_always: bool = False,
        create_if_missing: bool = True,
    ) -> dict[str, Any]:
        """Scan `YYYY/MM/Finanzas` category folders, analyze new invoices with Gemini, and refresh Doc."""
        now = self._get_reference_now()  # type: ignore[attr-defined]
        target_year = (year_str or now.strftime("%Y")).strip()
        target_month = (month_str or now.strftime("%m")).strip().zfill(2)
        creds = self._billing_drive_creds()

        structure: BillingMonthStructure | None = await asyncio.to_thread(
            ensure_month_billing_structure,
            self.settings.drive_root_folder_id,
            target_year,
            target_month,
            creds,
            create_if_missing,
        )
        if structure is None:
            if notify_always:
                await self.notify_info(  # type: ignore[attr-defined]
                    f"ℹ️ No existe la carpeta <code>{target_year}/{target_month}/Finanzas</code> en Drive."
                )
            return {"processed": 0, "valid": 0, "total_in_drive": 0}

        if structure.created_finance or structure.created_categories:
            finance_url = f"https://drive.google.com/drive/folders/{structure.finance_folder_id}"
            cats_list = "\n".join(f"• {html.escape(name)}" for _, name in BILLING_CATEGORIES)
            await self.notify_info(  # type: ignore[attr-defined]
                f"💼 <b>Carpeta de Finanzas lista ({target_year}/{target_month}/Finanzas)</b>\n\n"
                f"Subcarpetas verificadas/creadas:\n{cats_list}\n\n"
                f"🔗 <a href=\"{finance_url}\">Abrir {target_year}/{target_month}/Finanzas en Drive</a>"
            )

        # Reconcile any pre-existing exact duplicates before scanning new files
        reconciled_pairs = await asyncio.to_thread(
            reconcile_exact_duplicate_invoices,
            target_year,
            target_month,
            self.settings.state_file_path,
        )
        existing_period_invoices = await asyncio.to_thread(
            get_month_invoices,
            target_year,
            target_month,
            state_path=self.settings.state_file_path,
        )

        pending_files, total_in_drive = await asyncio.to_thread(
            list_month_pending_invoices,
            structure,
            self.settings.state_file_path,
            creds,
        )

        if not pending_files:
            if reconciled_pairs and self._should_auto_update_billing_report(target_year, target_month):
                await self.generate_and_save_monthly_expense_report(
                    year_str=target_year,
                    month_str=target_month,
                    notify=False,
                )
            if notify_always:
                summary = compute_month_expense_summary(structure.period_key, existing_period_invoices)
                extra_merge = (
                    f"\n🔗 Se consolidaron <b>{len(reconciled_pairs)}</b> factura(s) duplicada(s)."
                    if reconciled_pairs
                    else ""
                )
                await self.notify_info(  # type: ignore[attr-defined]
                    f"✅ Escaneo de facturas completado (<code>{target_year}/{target_month}/Finanzas</code>): "
                    f"no hay facturas nuevas pendientes ({total_in_drive} archivo(s) en Drive).{extra_merge}\n"
                    f"💰 Acumulado del mes: <b>${summary.total_usd:,.2f} USD</b> en <b>{summary.total_invoices}</b> factura(s).\n"
                    "Usa /informe_gastos para actualizar el Google Doc o /gastos para ver el desglose."
                )
            return {
                "processed": 0,
                "valid": 0,
                "merged": len(reconciled_pairs),
                "total_in_drive": total_in_drive,
            }

        processed_count = 0
        valid_count = 0
        merged_count = len(reconciled_pairs)
        existing_by_id: dict[str, dict[str, Any]] = {
            str(r["file_id"]): r for r in existing_period_invoices if r.get("file_id")
        }

        for fmeta in pending_files:
            file_id = str(fmeta["id"])
            file_name = str(fmeta.get("name", file_id))
            category_key = str(fmeta.get("category_key", "operaciones_otros"))
            category_name = str(fmeta.get("category_name", category_key))
            temp_path: Path | None = None
            try:
                temp_path, extracted_text = await asyncio.to_thread(
                    fetch_invoice_payload_for_ai,
                    fmeta,
                    creds,
                )
                extracted: ExtractedInvoice = await asyncio.to_thread(
                    analyze_invoice_file,
                    file_meta=fmeta,
                    category_name=category_name,
                    period_key=structure.period_key,
                    temp_file_path=temp_path,
                    extracted_text=extracted_text,
                    existing_invoices=list(existing_by_id.values()),
                    default_currency=self.settings.default_currency,
                    api_key=self.settings.gemini_api_key,
                    model=self.settings.gemini_model,
                )
                status = "ANALYZED" if extracted.is_valid_invoice else "NON_INVOICE"
                record = {
                    "file_id": file_id,
                    "file_name": file_name,
                    "web_view_link": str(fmeta.get("webViewLink", "")),
                    "version_signature": str(fmeta.get("version_signature", "")),
                    "year": target_year,
                    "month": target_month,
                    "month_folder_id": structure.finance_folder_id,
                    "category_key": category_key,
                    "category_name": category_name,
                    "category_source": "DRIVE",
                    "status": status,
                    **extracted.model_dump(),
                }
                processed_count += 1
                if not extracted.is_valid_invoice:
                    await asyncio.to_thread(
                        save_invoice_record,
                        file_id,
                        record,
                        self.settings.state_file_path,
                    )
                    await self.notify_info(  # type: ignore[attr-defined]
                        f"ℹ️ Archivo omitido en <b>{html.escape(category_name)}</b>: "
                        f"<code>{html.escape(file_name)}</code> no parece ser una factura "
                        f"({html.escape(extracted.notes or 'sin importe de gasto')})."
                    )
                    continue

                # Check AI match or exact deterministic duplicate against existing invoices
                matched_id = ""
                match_reason = ""
                ai_match_id = str(getattr(extracted, "matches_existing_file_id", "") or "").strip()
                if ai_match_id and ai_match_id in existing_by_id:
                    matched_id = ai_match_id
                    match_reason = (
                        str(getattr(extracted, "match_reason", "") or "").strip()
                        or "Captura complementaria de la misma factura."
                    )
                else:
                    for ex_id, ex_rec in existing_by_id.items():
                        if invoices_are_exact_duplicates(ex_rec, record):
                            matched_id = ex_id
                            match_reason = "Duplicado exacto consolidado automáticamente."
                            break

                if matched_id:
                    merged_rec = await asyncio.to_thread(
                        link_merged_invoice,
                        matched_id,
                        fmeta,
                        record,
                        merge_reason=match_reason,
                        state_path=self.settings.state_file_path,
                    )
                    if merged_rec is not None:
                        merged_count += 1
                        existing_by_id[str(merged_rec["file_id"])] = merged_rec
                        edited = await self._edit_existing_invoice_card(
                            merged_rec,
                            header="🧾 Factura consolidada (captura adicional)",
                        )
                        if not edited:
                            await self._send_admin_invoice_card(
                                str(merged_rec["file_id"]),
                                merged_rec,
                                header="🧾 Factura consolidada (captura adicional)",
                            )
                        continue

                await asyncio.to_thread(
                    save_invoice_record,
                    file_id,
                    record,
                    self.settings.state_file_path,
                )
                existing_by_id[file_id] = record
                valid_count += 1
                await self._send_admin_invoice_card(file_id, record, short=True)
            except Exception as exc:
                logger.exception("Error procesando factura '%s' (%s): %s", file_name, file_id, exc)
                await self.notify_error(  # type: ignore[attr-defined]
                    f"No se pudo analizar la factura '{file_name}' en {category_name}:\n{exc}"
                )
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

        if (valid_count > 0 or merged_count > 0) and self._should_auto_update_billing_report(
            target_year, target_month
        ):
            await self.generate_and_save_monthly_expense_report(
                year_str=target_year,
                month_str=target_month,
                notify=True,
            )

        return {
            "processed": processed_count,
            "valid": valid_count,
            "merged": merged_count,
            "total_in_drive": total_in_drive,
        }

    async def process_all_billing_periods(
        self,
        *,
        notify_always: bool = False,
    ) -> dict[str, Any]:
        """Scan every existing `YYYY/MM` folder in Drive plus the current month."""
        now = self._get_reference_now()  # type: ignore[attr-defined]
        current_year = now.strftime("%Y")
        current_month = now.strftime("%m")
        creds = self._billing_drive_creds()

        discovered = await asyncio.to_thread(
            list_all_billing_periods,
            self.settings.drive_root_folder_id,
            creds,
        )
        periods = sorted(set(discovered) | {(current_year, current_month)})

        total_processed = 0
        total_valid = 0
        total_in_drive = 0
        for year_str, month_str in periods:
            is_current = year_str == current_year and month_str == current_month
            res = await self.process_billing_period(
                year_str=year_str,
                month_str=month_str,
                notify_always=False,
                create_if_missing=is_current,
            )
            total_processed += int(res.get("processed", 0))
            total_valid += int(res.get("valid", 0))
            total_in_drive += int(res.get("total_in_drive", 0))

        if notify_always and total_processed == 0:
            invoices = await asyncio.to_thread(
                get_month_invoices,
                current_year,
                current_month,
                state_path=self.settings.state_file_path,
            )
            summary = compute_month_expense_summary(f"{current_year}/{current_month}", invoices)
            periods_txt = ", ".join(f"{y}/{m}" for y, m in periods)
            await self.notify_info(  # type: ignore[attr-defined]
                f"✅ Escaneo general de finanzas completado (<code>{html.escape(periods_txt)}</code>): "
                f"no hay facturas nuevas pendientes ({total_in_drive} archivo(s) en Drive).\n"
                f"💰 Acumulado mes actual (<code>{current_month}/{current_year}</code>): "
                f"<b>${summary.total_usd:,.2f} USD</b> en <b>{summary.total_invoices}</b> factura(s).\n"
                "Usa /informe_gastos para actualizar el Google Doc o /gastos para ver el desglose."
            )

        return {
            "processed": total_processed,
            "valid": total_valid,
            "total_in_drive": total_in_drive,
            "periods": [f"{y}/{m}" for y, m in periods],
        }

    async def generate_and_save_monthly_expense_report(
        self,
        *,
        year_str: str | None = None,
        month_str: str | None = None,
        notify: bool = True,
    ) -> MonthExpenseSummary:
        """Compile all valid invoices for `YYYY/MM` and write the Google Doc inside `YYYY/MM/Finanzas`."""
        now = self._get_reference_now()  # type: ignore[attr-defined]
        target_year = (year_str or now.strftime("%Y")).strip()
        target_month = (month_str or now.strftime("%m")).strip().zfill(2)
        period_key = f"{target_year}/{target_month}"
        creds = self._billing_drive_creds()

        structure = await asyncio.to_thread(
            ensure_month_billing_structure,
            self.settings.drive_root_folder_id,
            target_year,
            target_month,
            creds,
            True,
        )
        assert structure is not None

        invoices = await asyncio.to_thread(
            get_month_invoices,
            target_year,
            target_month,
            state_path=self.settings.state_file_path,
        )
        summary = compute_month_expense_summary(period_key, invoices)
        prev_report = await asyncio.to_thread(
            collect_previous_month_expense_report,
            self.settings.drive_root_folder_id,
            target_year,
            target_month,
            creds,
        )
        report_res = await asyncio.to_thread(
            generate_monthly_expense_report,
            summary=summary,
            previous_report_text=prev_report,
            api_key=self.settings.gemini_api_key,
            model=self.settings.gemini_model,
        )

        doc_id = ""
        created = False
        doc_title = f"Informe de Gastos - {target_month}/{target_year}"
        quota_error_msg = ""
        try:
            doc_id, created, doc_title = await asyncio.to_thread(
                create_or_update_monthly_expense_doc,
                structure.finance_folder_id,
                target_year,
                target_month,
                report_res.report_document_text,
                creds,
            )
            await asyncio.to_thread(
                save_monthly_report_record,
                period_key,
                {
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "month_folder_id": structure.finance_folder_id,
                    "total_usd": summary.total_usd,
                    "total_invoices": summary.total_invoices,
                },
                self.settings.state_file_path,
            )
        except DriveStorageQuotaError as quota_exc:
            quota_error_msg = str(quota_exc)
            logger.warning("Sin cuota para crear Google Doc mensual (%s): %s", doc_title, quota_exc)

        if notify:
            folder_url = f"https://drive.google.com/drive/folders/{structure.finance_folder_id}"
            if doc_id:
                doc_url = f"https://docs.google.com/document/d/{doc_id}/edit"
                verb = "creado" if created else "actualizado"
                await self._send_long_html_message(  # type: ignore[attr-defined]
                    f"📊 <b>Informe Mensual de Gastos {verb} ({target_month}/{target_year})</b>\n\n"
                    f"{html.escape(report_res.executive_summary)}\n\n"
                    f"💡 <b>Conclusiones:</b>\n<i>{html.escape(report_res.insights)}</i>\n\n"
                    f"📄 <a href=\"{doc_url}\">Abrir '{html.escape(doc_title)}' en Google Docs</a>\n"
                    f"📂 <a href=\"{folder_url}\">Abrir {target_year}/{target_month}/Finanzas</a>"
                )
            else:
                await self._send_long_html_message(  # type: ignore[attr-defined]
                    f"📊 <b>Informe Mensual de Gastos ({target_month}/{target_year})</b>\n\n"
                    f"{html.escape(report_res.executive_summary)}\n\n"
                    f"⚠️ <i>No se pudo guardar en Google Docs: {html.escape(quota_error_msg)}</i>"
                )
                if self.application is not None:
                    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", doc_title) + ".txt"
                    payload = report_res.report_document_text.encode("utf-8")
                    for chat_id in self.settings.telegram_admin_chat_ids:
                        try:
                            bio = io.BytesIO(payload)
                            bio.name = safe_name
                            await self.application.bot.send_document(
                                chat_id=chat_id,
                                document=bio,
                                filename=safe_name,
                                caption=f"📄 {doc_title} (respaldo .txt)",
                            )
                        except Exception:
                            pass

        return summary

    # -----------------------------------------------------------------------
    # Telegram Direct Invoice Upload (batched, consolidated & auto-categorized)
    # -----------------------------------------------------------------------

    async def enqueue_invoice_upload(
        self,
        message: Any,
        chat_id: int,
        bot: Any,
        *,
        tg_file_id: str,
        file_name: str,
        mime_type: str,
        caption: str = "",
        media_group_id: str | None = None,
        raw_bytes: bytes | None = None,
        existing_status_message: Any | None = None,
    ) -> None:
        """Queue an invoice image/PDF from Telegram into a debounced consolidation batch."""
        now = self._get_reference_now()  # type: ignore[attr-defined]
        year_str, month_str, has_explicit_period = parse_billing_period_from_caption(caption, now)
        cat_match = resolve_category_from_text(caption)
        forced_key, forced_name = cat_match if cat_match is not None else ("", "")

        batches = self._get_invoice_batches()
        batch = batches.get(chat_id)
        if batch is None:
            batch = InvoiceBatch(
                batch_id=uuid.uuid4().hex[:8],
                chat_id=chat_id,
                year_str=year_str,
                month_str=month_str,
                forced_category_key=forced_key,
                forced_category_name=forced_name,
                status_message=existing_status_message,
            )
            batches[chat_id] = batch
        else:
            if has_explicit_period:
                batch.year_str = year_str
                batch.month_str = month_str
            if forced_key and not batch.forced_category_key:
                batch.forced_category_key = forced_key
                batch.forced_category_name = forced_name
            if batch.status_message is None and existing_status_message is not None:
                batch.status_message = existing_status_message

        if caption.strip() and caption.strip() not in batch.captions:
            batch.captions.append(caption.strip())
        batch.items.append(
            InvoiceUploadItem(
                tg_file_id=tg_file_id,
                file_name=file_name,
                mime_type=mime_type,
                caption=caption,
                media_group_id=media_group_id,
                raw_bytes=raw_bytes,
            )
        )

        count = len(batch.items)
        cat_hint = (
            f" → <b>{html.escape(batch.forced_category_name)}</b>"
            if batch.forced_category_name
            else ""
        )
        status_text = (
            f"🧾 Recibiendo factura(s) (<b>{count}</b> archivo(s)){cat_hint}... "
            "esperando un momento por si envías más capturas de la misma factura."
        )
        if batch.status_message is None:
            batch.status_message = await message.reply_text(status_text, parse_mode=ParseMode.HTML)
        else:
            try:
                await batch.status_message.edit_text(status_text, parse_mode=ParseMode.HTML)
            except TelegramError:
                pass

        if batch.flush_task is not None and not batch.flush_task.done():
            batch.flush_task.cancel()
        delay = float(getattr(self, "capture_batch_delay_seconds", 2.5))
        batch.flush_task = asyncio.create_task(self._debounced_flush_invoice_batch(chat_id, bot, delay))

    async def _debounced_flush_invoice_batch(self, chat_id: int, bot: Any, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            await self._flush_invoice_batch(chat_id, bot)
        except asyncio.CancelledError:
            return

    async def process_invoice_fallback_from_capture_batch(
        self,
        *,
        chat_id: int,
        bot: Any,
        items: list[tuple[str, str, str, bytes]],
        status_message: Any | None,
    ) -> bool:
        """Check uncaptioned images rejected by TikTok analytics to see if they are invoices.

        Returns True if at least one invoice was detected and handled cleanly in place.
        """
        if not items:
            return False
        now = self._get_reference_now()  # type: ignore[attr-defined]
        upload_items: list[InvoiceUploadItem] = []
        captions: list[str] = []
        for idx, (tg_file_id, mime_type, caption, raw_bytes) in enumerate(items):
            ext = ".png" if "png" in mime_type.lower() else (".webp" if "webp" in mime_type.lower() else ".jpg")
            upload_items.append(
                InvoiceUploadItem(
                    tg_file_id=tg_file_id,
                    file_name=f"captura_{idx + 1}{ext}",
                    mime_type=mime_type or "image/jpeg",
                    caption=caption,
                    raw_bytes=raw_bytes,
                )
            )
            if caption.strip() and caption.strip() not in captions:
                captions.append(caption.strip())

        batch = InvoiceBatch(
            batch_id=uuid.uuid4().hex[:8],
            chat_id=chat_id,
            year_str=now.strftime("%Y"),
            month_str=now.strftime("%m"),
            captions=captions,
            items=upload_items,
            status_message=status_message,
        )
        handled = await self._execute_invoice_batch(batch, bot, silent_if_none=True)
        return handled

    async def _flush_invoice_batch(self, chat_id: int, bot: Any) -> None:
        batch = self._get_invoice_batches().pop(chat_id, None)
        if batch is None or not batch.items:
            return
        await self._execute_invoice_batch(batch, bot, silent_if_none=False)

    async def _download_invoice_upload_to_temp(
        self,
        bot: Any,
        item: InvoiceUploadItem,
    ) -> tuple[Path, str]:
        ext = Path(item.file_name or "").suffix.lower()
        if not ext:
            mime_l = item.mime_type.lower()
            if "pdf" in mime_l:
                ext = ".pdf"
            elif "png" in mime_l:
                ext = ".png"
            elif "webp" in mime_l:
                ext = ".webp"
            else:
                ext = ".jpg"

        if item.raw_bytes is not None:
            raw = item.raw_bytes
        else:
            tg_file = await bot.get_file(item.tg_file_id)
            raw = bytes(await tg_file.download_as_bytearray())

        tmp = tempfile.NamedTemporaryFile(prefix="nhc_tg_inv_", suffix=ext, delete=False)
        tmp_path = Path(tmp.name)
        tmp.write(raw)
        tmp.close()

        extracted_text = ""
        if ext == ".pdf" or item.mime_type.lower() == PDF_MIME_TYPE:
            try:
                extracted_text = _extract_pdf_text(raw)
            except Exception:
                extracted_text = ""
        elif ext == ".docx":
            try:
                extracted_text = _extract_docx_text(raw)
            except Exception:
                extracted_text = ""
        return tmp_path, extracted_text

    async def _execute_invoice_batch(
        self,
        batch: InvoiceBatch,
        bot: Any,
        *,
        silent_if_none: bool = False,
    ) -> bool:
        """Download, group/analyze with Gemini, upload to Drive, and update message(s) cleanly."""
        temp_paths: list[Path] = []
        status_msg = batch.status_message
        period_key = f"{batch.year_str}/{batch.month_str}"
        creds = self._billing_drive_creds()

        try:
            if not silent_if_none and status_msg is not None:
                try:
                    await status_msg.edit_text(
                        f"🧾 Analizando <b>{len(batch.items)}</b> archivo(s) con Gemini "
                        f"(<code>{html.escape(period_key)}</code>)...",
                        parse_mode=ParseMode.HTML,
                    )
                except TelegramError:
                    pass

            ai_items: list[dict[str, Any]] = []
            for item in batch.items:
                tpath, etext = await self._download_invoice_upload_to_temp(bot, item)
                temp_paths.append(tpath)
                ai_items.append(
                    {
                        "file_name": item.file_name,
                        "temp_file_path": tpath,
                        "extracted_text": etext,
                    }
                )

            existing_period_invoices = await asyncio.to_thread(
                get_month_invoices,
                batch.year_str,
                batch.month_str,
                state_path=self.settings.state_file_path,
            )
            analysis: BatchInvoiceExtraction = await asyncio.to_thread(
                analyze_invoice_batch,
                items=ai_items,
                period_key=period_key,
                forced_category_name=batch.forced_category_name,
                caption_hint=" | ".join(batch.captions),
                existing_invoices=existing_period_invoices,
                default_currency=self.settings.default_currency,
                api_key=self.settings.gemini_api_key,
                model=self.settings.gemini_model,
            )

            if not analysis.invoices:
                if silent_if_none:
                    return False
                if status_msg is not None:
                    try:
                        await status_msg.edit_text(
                            "⚠️ Los archivos enviados no parecen facturas, recibos ni comprobantes de gasto. No se subió nada a Drive.",
                            parse_mode=ParseMode.HTML,
                        )
                    except TelegramError:
                        pass
                return True

            structure = await asyncio.to_thread(
                ensure_month_billing_structure,
                self.settings.drive_root_folder_id,
                batch.year_str,
                batch.month_str,
                creds,
                True,
            )
            assert structure is not None

            existing_by_id: dict[str, dict[str, Any]] = {
                str(r["file_id"]): r for r in existing_period_invoices if r.get("file_id")
            }

            result_cards: list[tuple[str, dict[str, Any], str, bool]] = []
            # Each tuple: (file_id, record, header, was_merged_into_existing)
            for grp in analysis.invoices:
                # Resolve matched existing invoice first (AI match or deterministic exact duplicate)
                matched_id = ""
                match_reason = ""
                if grp.matches_existing_file_id and grp.matches_existing_file_id in existing_by_id:
                    matched_id = grp.matches_existing_file_id
                    match_reason = grp.match_reason or "Captura complementaria de la misma factura."
                else:
                    probe = grp.model_dump()
                    for ex_id, ex_rec in existing_by_id.items():
                        if invoices_are_exact_duplicates(ex_rec, probe):
                            matched_id = ex_id
                            match_reason = "Duplicado exacto consolidado automáticamente."
                            break

                # Resolve target category folder
                if matched_id and not batch.forced_category_key:
                    target_cat_key = str(existing_by_id[matched_id].get("category_key", "operaciones_otros"))
                    cat_source = str(existing_by_id[matched_id].get("category_source", "AI"))
                    cat_reason = str(existing_by_id[matched_id].get("category_reasoning", ""))
                elif batch.forced_category_key:
                    target_cat_key = batch.forced_category_key
                    cat_source = "MANUAL"
                    cat_reason = "Indicada en la descripción."
                elif grp.suggested_category_key in CATEGORY_NAME_BY_KEY:
                    target_cat_key = grp.suggested_category_key
                    cat_source = "AI"
                    cat_reason = grp.category_reasoning
                else:
                    target_cat_key = "operaciones_otros"
                    cat_source = "AI"
                    cat_reason = grp.category_reasoning or "Categoría general por defecto."

                if target_cat_key not in structure.category_folders:
                    target_cat_key = next(iter(structure.category_folders.keys()))
                cat_info = structure.category_folders[target_cat_key]

                # Upload every file belonging to this invoice into its category folder
                uploaded_metas: list[dict[str, Any]] = []
                total_parts = len(grp.file_indices)
                for part_pos, file_idx in enumerate(grp.file_indices):
                    up_item = batch.items[file_idx]
                    tpath = temp_paths[file_idx]
                    drive_name = format_invoice_upload_filename(
                        original_name=up_item.file_name,
                        vendor=grp.vendor,
                        invoice_date=grp.invoice_date,
                        total_amount=grp.total_amount,
                        currency=grp.currency,
                        part_index=part_pos,
                        total_parts=total_parts,
                        fallback_ext=tpath.suffix or ".jpg",
                    )
                    created = await asyncio.to_thread(
                        upload_file_to_drive,
                        tpath,
                        cat_info.folder_id,
                        drive_name,
                        up_item.mime_type or "application/octet-stream",
                        creds,
                    )
                    created.setdefault("name", drive_name)
                    created.setdefault(
                        "webViewLink",
                        f"https://drive.google.com/file/d/{created['id']}/view",
                    )
                    created["version_signature"] = _file_version_sig_from_drive(created)
                    uploaded_metas.append(created)

                base_fields = grp.model_dump(exclude={"file_indices"})
                if matched_id:
                    merged_rec: dict[str, Any] | None = None
                    for umeta in uploaded_metas:
                        sec_rec = {
                            "file_id": str(umeta["id"]),
                            "file_name": str(umeta["name"]),
                            "web_view_link": str(umeta["webViewLink"]),
                            "version_signature": str(umeta["version_signature"]),
                            "year": batch.year_str,
                            "month": batch.month_str,
                            "month_folder_id": structure.finance_folder_id,
                            "category_key": cat_info.key,
                            "category_name": cat_info.canonical_name,
                            "category_source": cat_source,
                            "category_reasoning": cat_reason,
                            "status": "ANALYZED",
                            **base_fields,
                        }
                        merged_rec = await asyncio.to_thread(
                            link_merged_invoice,
                            matched_id,
                            umeta,
                            sec_rec,
                            merge_reason=match_reason,
                            state_path=self.settings.state_file_path,
                        )
                    if merged_rec is not None:
                        existing_by_id[str(merged_rec["file_id"])] = merged_rec
                        result_cards.append(
                            (
                                str(merged_rec["file_id"]),
                                merged_rec,
                                "🧾 Factura consolidada (captura adicional)",
                                True,
                            )
                        )
                    continue

                primary_meta = uploaded_metas[0]
                primary_id = str(primary_meta["id"])
                primary_record = {
                    "file_id": primary_id,
                    "file_name": str(primary_meta["name"]),
                    "web_view_link": str(primary_meta["webViewLink"]),
                    "version_signature": str(primary_meta["version_signature"]),
                    "year": batch.year_str,
                    "month": batch.month_str,
                    "month_folder_id": structure.finance_folder_id,
                    "category_key": cat_info.key,
                    "category_name": cat_info.canonical_name,
                    "category_source": cat_source,
                    "category_reasoning": cat_reason,
                    "status": "ANALYZED",
                    **base_fields,
                }
                await asyncio.to_thread(
                    save_invoice_record,
                    primary_id,
                    primary_record,
                    self.settings.state_file_path,
                )
                for sec_meta in uploaded_metas[1:]:
                    linked = await asyncio.to_thread(
                        link_merged_invoice,
                        primary_id,
                        sec_meta,
                        {
                            "file_id": str(sec_meta["id"]),
                            "file_name": str(sec_meta["name"]),
                            "web_view_link": str(sec_meta["webViewLink"]),
                            "version_signature": str(sec_meta["version_signature"]),
                            "year": batch.year_str,
                            "month": batch.month_str,
                            "category_key": cat_info.key,
                            "category_name": cat_info.canonical_name,
                        },
                        merge_reason=f"Agrupada automáticamente ({total_parts} capturas de la misma factura).",
                        state_path=self.settings.state_file_path,
                    )
                    if linked is not None:
                        primary_record = linked
                existing_by_id[primary_id] = primary_record
                header = (
                    f"🧾 Factura registrada ({total_parts} capturas unificadas)"
                    if total_parts > 1
                    else "🧾 Factura subida y registrada"
                )
                result_cards.append((primary_id, primary_record, header, False))

            # Only update the monthly Google Doc at month-end or for past months
            doc_url = ""
            if self._should_auto_update_billing_report(batch.year_str, batch.month_str):
                try:
                    await self.generate_and_save_monthly_expense_report(
                        year_str=batch.year_str,
                        month_str=batch.month_str,
                        notify=False,
                    )
                    report_rec = await asyncio.to_thread(
                        get_monthly_report_record,
                        period_key,
                        self.settings.state_file_path,
                    )
                    if report_rec and report_rec.get("doc_id"):
                        doc_url = f"https://docs.google.com/document/d/{report_rec['doc_id']}/edit"
                except Exception as rep_exc:
                    logger.warning("No se pudo actualizar Google Doc tras subir factura por Telegram: %s", rep_exc)

            # Render cards with minimum possible messages (edit status_msg in place!)
            consumed_status_msg = False
            for file_id, rec, header, was_merged in result_cards:
                if was_merged:
                    edited = await self._edit_existing_invoice_card(rec, header=header, doc_url=doc_url)
                    if edited:
                        continue
                text = (
                    self._format_invoice_html(rec, header=header, doc_url=doc_url)
                    if was_merged
                    else self._format_invoice_added_short_html(rec, doc_url=doc_url)
                )
                markup = self._build_invoice_keyboard(file_id)
                if not consumed_status_msg and status_msg is not None:
                    try:
                        await status_msg.edit_text(
                            text,
                            parse_mode=ParseMode.HTML,
                            reply_markup=markup,
                            disable_web_page_preview=True,
                        )
                        consumed_status_msg = True
                        mid = getattr(status_msg, "message_id", None)
                        if isinstance(mid, int):
                            await asyncio.to_thread(
                                save_invoice_telegram_messages,
                                file_id,
                                {batch.chat_id: mid},
                                self.settings.state_file_path,
                            )
                        continue
                    except TelegramError:
                        pass
                sent = await bot.send_message(
                    chat_id=batch.chat_id,
                    text=text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=markup,
                    disable_web_page_preview=True,
                )
                mid = getattr(sent, "message_id", None)
                if isinstance(mid, int):
                    await asyncio.to_thread(
                        save_invoice_telegram_messages,
                        file_id,
                        {batch.chat_id: mid},
                        self.settings.state_file_path,
                    )

            # Delete the temporary status message if every card edited an existing one
            if not consumed_status_msg and status_msg is not None and hasattr(self, "_safe_delete_message_obj"):
                await self._safe_delete_message_obj(status_msg)  # type: ignore[attr-defined]

            return True
        except Exception as exc:
            if silent_if_none:
                logger.debug("Fallback de factura omitido para lote no-TikTok: %s", exc)
                return False
            logger.exception("Error procesando lote de facturas desde Telegram: %s", exc)
            err_text = f"⚠️ No se pudo procesar la factura subida: <code>{html.escape(str(exc)[:300])}</code>"
            if status_msg is not None:
                try:
                    await status_msg.edit_text(err_text, parse_mode=ParseMode.HTML)
                    return True
                except TelegramError:
                    pass
            await bot.send_message(chat_id=batch.chat_id, text=err_text, parse_mode=ParseMode.HTML)
            return True
        finally:
            for tpath in temp_paths:
                tpath.unlink(missing_ok=True)

    # -----------------------------------------------------------------------
    # Telegram Commands, Callbacks & Text Edit Handlers
    # -----------------------------------------------------------------------

    async def cmd_finanzas(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized_admin(update):  # type: ignore[attr-defined]
            return
        year_str, month_str = parse_billing_period_args(context.args, self._get_reference_now())  # type: ignore[attr-defined]
        invoices = await asyncio.to_thread(
            get_month_invoices,
            year_str,
            month_str,
            state_path=self.settings.state_file_path,
        )
        summary = compute_month_expense_summary(f"{year_str}/{month_str}", invoices)
        await update.effective_message.reply_text(
            f"💼 <b>Módulo de Finanzas y Facturación ({month_str}/{year_str})</b>\n\n"
            f"• Acumulado del periodo: <b>${summary.total_usd:,.2f} USD</b> ({summary.total_invoices} factura(s))\n"
            f"• Escaneo automático en <code>YYYY/MM/Finanzas</code> cada <b>{self.settings.billing_poll_interval_minutes} min</b>\n\n"
            "<b>Comandos disponibles:</b>\n"
            "• /gastos [MM | YYYY/MM | anterior] — Desglose de gastos por categoría\n"
            "• /facturas [MM | YYYY/MM | anterior] — Listar facturas registradas del mes\n"
            "• /check_facturas [MM | YYYY/MM | anterior] — Escanear facturas nuevas ahora\n"
            "• /informe_gastos [MM | YYYY/MM | anterior] — Generar/actualizar Google Doc de gastos\n\n"
            "💡 <i>También puedes enviar fotos o PDFs de facturas directamente aquí. "
            "Escribe la categoría en la descripción para forzar la carpeta, o deja que la IA la detecte. "
            "Si envías varias capturas de la misma factura juntas, se consolidan en una sola.</i>",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_check_facturas(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized_admin(update):  # type: ignore[attr-defined]
            return
        year_str, month_str = parse_billing_period_args(context.args, self._get_reference_now())  # type: ignore[attr-defined]
        if self.billing_scan_callback is not None and not context.args:
            await update.effective_message.reply_text(
                "🔍 Escaneando todas las carpetas de Finanzas en Drive...",
                parse_mode=ParseMode.HTML,
            )
            await self.billing_scan_callback(manual=True)
        else:
            await update.effective_message.reply_text(
                f"🔍 Escaneando facturas en Drive (<code>{year_str}/{month_str}/Finanzas</code>)...",
                parse_mode=ParseMode.HTML,
            )
            await self.process_billing_period(
                year_str=year_str,
                month_str=month_str,
                notify_always=True,
                create_if_missing=not bool(context.args),
            )

    async def cmd_informe_gastos(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized_admin(update):  # type: ignore[attr-defined]
            return
        year_str, month_str = parse_billing_period_args(context.args, self._get_reference_now())  # type: ignore[attr-defined]
        await update.effective_message.reply_text(
            f"📊 Generando/actualizando Informe de Gastos <code>{month_str}/{year_str}</code> en Google Docs...",
            parse_mode=ParseMode.HTML,
        )
        try:
            await self.process_billing_period(
                year_str=year_str,
                month_str=month_str,
                notify_always=False,
                create_if_missing=False,
            )
            await self.generate_and_save_monthly_expense_report(
                year_str=year_str,
                month_str=month_str,
                notify=True,
            )
        except Exception as exc:
            logger.exception("Error ejecutando /informe_gastos: %s", exc)
            await self.notify_error(f"Error generando informe de gastos ({year_str}/{month_str}): {exc}")  # type: ignore[attr-defined]

    async def cmd_gastos(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized_admin(update):  # type: ignore[attr-defined]
            return
        year_str, month_str = parse_billing_period_args(context.args, self._get_reference_now())  # type: ignore[attr-defined]
        invoices = await asyncio.to_thread(
            get_month_invoices,
            year_str,
            month_str,
            state_path=self.settings.state_file_path,
        )
        summary = compute_month_expense_summary(f"{year_str}/{month_str}", invoices)
        lines = [
            f"💰 <b>Resumen de Gastos — {month_str}/{year_str}</b>",
            f"• <b>Total General:</b> <code>${summary.total_usd:,.2f} USD</code> ({summary.total_invoices} factura(s))",
            "",
        ]
        for cat in summary.categories:
            lines.append(
                f"• <b>{html.escape(cat.name)}:</b> <code>${cat.total_usd:,.2f} USD</code> "
                f"({cat.share_percent:.1f}% | {cat.invoice_count} factura(s))"
            )
        if summary.non_usd_unconverted_count:
            lines.append(
                f"\n⚠️ <i>{summary.non_usd_unconverted_count} factura(s) en otra moneda sin conversión automática a USD.</i>"
            )
        await update.effective_message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)

    async def cmd_facturas(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized_admin(update):  # type: ignore[attr-defined]
            return
        year_str, month_str = parse_billing_period_args(context.args, self._get_reference_now())  # type: ignore[attr-defined]
        invoices = await asyncio.to_thread(
            get_month_invoices,
            year_str,
            month_str,
            state_path=self.settings.state_file_path,
        )
        if not invoices:
            await update.effective_message.reply_text(
                f"ℹ️ No hay facturas válidas registradas para <code>{year_str}/{month_str}</code>. Usa /check_facturas para escanear.",
                parse_mode=ParseMode.HTML,
            )
            return

        lines = [f"🧾 <b>Facturas de {month_str}/{year_str} ({len(invoices)})</b>", ""]
        for idx, inv in enumerate(invoices, start=1):
            curr = str(inv.get("currency", "USD")).upper()
            amt = float(inv.get("total_amount", 0.0) or 0.0)
            vendor = str(inv.get("vendor") or inv.get("file_name") or "Proveedor")
            date_str = str(inv.get("invoice_date") or "N/D")
            cat = str(inv.get("category_name") or "")
            status_badge = "✅" if inv.get("status") == "CONFIRMED" else "📝"
            lines.append(
                f"{idx}. {status_badge} <b>{html.escape(vendor)}</b> — <code>{amt:,.2f} {html.escape(curr)}</code>\n"
                f"   📂 {html.escape(cat)} | 📅 {html.escape(date_str)} | <code>{html.escape(str(inv.get('file_name', '')))}</code>"
            )
        await self._send_long_html_message("\n".join(lines))  # type: ignore[attr-defined]

    async def _handle_invoice_callback(
        self,
        update: Update,
        query: Any,
        action: str,
        file_id: str,
    ) -> None:
        actor = self._resolve_admin_actor_name(update)  # type: ignore[attr-defined]
        chat_id = update.effective_chat.id if update.effective_chat else self.settings.telegram_admin_chat_id

        if action == "inv_setcat":
            if "|" not in file_id:
                if hasattr(self, "_answer_query"):
                    await self._answer_query(query, "Categoría inválida.", show_alert=True)  # type: ignore[attr-defined]
                return
            idx_str, real_file_id = file_id.split("|", 1)
            try:
                cat_idx = int(idx_str)
                new_cat_key, new_cat_name = BILLING_CATEGORIES[cat_idx]
            except (ValueError, IndexError):
                if hasattr(self, "_answer_query"):
                    await self._answer_query(query, "Categoría inválida.", show_alert=True)  # type: ignore[attr-defined]
                return

            if hasattr(self, "_answer_query"):
                await self._answer_query(query, f"Moviendo a {new_cat_name}...")  # type: ignore[attr-defined]
            try:
                updated = await asyncio.to_thread(
                    update_invoice_category_in_drive_and_state,
                    real_file_id,
                    new_cat_key,
                    root_folder_id=self.settings.drive_root_folder_id,
                    credentials_path=self._billing_drive_creds(),
                    state_path=self.settings.state_file_path,
                    changed_by=actor,
                )
            except Exception as exc:
                logger.exception("Error cambiando categoría de factura %s: %s", real_file_id, exc)
                await query.message.reply_text(
                    f"⚠️ No se pudo mover la factura a <b>{html.escape(new_cat_name)}</b>: {html.escape(str(exc)[:200])}",
                    parse_mode=ParseMode.HTML,
                )
                return

            await query.edit_message_text(
                text=self._format_invoice_html(
                    updated,
                    header=f"📂 Movida a {new_cat_name}",
                ),
                parse_mode=ParseMode.HTML,
                reply_markup=self._build_invoice_keyboard(str(updated["file_id"])),
                disable_web_page_preview=True,
            )
            upd_year = str(updated.get("year", ""))
            upd_month = str(updated.get("month", ""))
            if self._should_auto_update_billing_report(upd_year, upd_month):
                try:
                    await self.generate_and_save_monthly_expense_report(
                        year_str=upd_year,
                        month_str=upd_month,
                        notify=False,
                    )
                except Exception as rep_exc:
                    logger.warning("No se pudo actualizar informe tras mover factura: %s", rep_exc)
            return

        rec = await asyncio.to_thread(
            get_invoice_record,
            file_id,
            self.settings.state_file_path,
            follow_merged=True,
        )
        if rec is None:
            if hasattr(self, "_answer_query"):
                await self._answer_query(query)  # type: ignore[attr-defined]
            await query.edit_message_reply_markup(reply_markup=None)
            await query.message.reply_text("⚠️ No se encontró esa factura en el registro local.")
            return

        primary_id = str(rec["file_id"])

        if action == "inv_catmenu":
            if hasattr(self, "_answer_query"):
                await self._answer_query(query)  # type: ignore[attr-defined]
            await query.edit_message_reply_markup(
                reply_markup=self._build_category_picker_keyboard(
                    primary_id,
                    current_category_key=str(rec.get("category_key", "")),
                )
            )
            return

        if action == "inv_catback":
            if hasattr(self, "_answer_query"):
                await self._answer_query(query)  # type: ignore[attr-defined]
            await query.edit_message_reply_markup(
                reply_markup=self._build_invoice_keyboard(primary_id)
            )
            return

        if action == "inv_confirm":
            updated = await asyncio.to_thread(
                set_invoice_status,
                primary_id,
                "CONFIRMED",
                extra={"confirmed_by": actor},
                state_path=self.settings.state_file_path,
            )
            await query.edit_message_text(
                text=self._format_invoice_html(
                    updated or rec,
                    header=f"✅ Factura confirmada por {actor}",
                ),
                parse_mode=ParseMode.HTML,
                reply_markup=None,
                disable_web_page_preview=True,
            )
            return

        if action == "inv_ignore":
            await asyncio.to_thread(
                set_invoice_status,
                primary_id,
                "IGNORED",
                extra={"ignored_by": actor},
                state_path=self.settings.state_file_path,
            )
            if hasattr(self, "_safe_delete_message_obj"):
                await self._safe_delete_message_obj(getattr(query, "message", None))  # type: ignore[attr-defined]
            rec_year = str(rec.get("year", ""))
            rec_month = str(rec.get("month", ""))
            if self._should_auto_update_billing_report(rec_year, rec_month):
                await self.generate_and_save_monthly_expense_report(
                    year_str=rec_year,
                    month_str=rec_month,
                    notify=False,
                )
            return

        if action == "inv_edit":
            if hasattr(self, "_clear_prompt_messages"):
                await self._clear_prompt_messages(chat_id)  # type: ignore[attr-defined]
            self.awaiting_invoice_edit_by_chat[chat_id] = primary_id
            card_mid = getattr(getattr(query, "message", None), "message_id", None)
            if isinstance(card_mid, int) and hasattr(self, "_awaiting_invoice_card_by_chat"):
                self._awaiting_invoice_card_by_chat[chat_id] = card_mid  # type: ignore[attr-defined]
            prompt_msg = await query.message.reply_text(
                f"✏️ Editando <b>{html.escape(str(rec.get('file_name', primary_id)))}</b>.\n"
                "Envía campos (<code>monto: 49.90, proveedor: OpenAI, fecha: 2026-12-01</code>), solo el monto, o <code>cancelar</code>.",
                parse_mode=ParseMode.HTML,
            )
            if hasattr(self, "_remember_prompt_message"):
                self._remember_prompt_message(chat_id, prompt_msg)  # type: ignore[attr-defined]

    async def _handle_pending_invoice_edit_text(
        self,
        message: Any,
        chat_id: int,
        raw_text: str,
    ) -> bool:
        """Process text reply when an admin is editing an invoice; returns True if handled."""
        file_id = self.awaiting_invoice_edit_by_chat.pop(chat_id, None)
        if not file_id:
            return False

        if hasattr(self, "_clear_prompt_messages"):
            await self._clear_prompt_messages(chat_id)  # type: ignore[attr-defined]

        if raw_text.strip().lower() in {"cancelar", "/cancel", "salir"}:
            if hasattr(self, "_awaiting_invoice_card_by_chat"):
                self._awaiting_invoice_card_by_chat.pop(chat_id, None)  # type: ignore[attr-defined]
            await message.reply_text("❎ Edición de factura cancelada.")
            return True

        rec = await asyncio.to_thread(
            get_invoice_record,
            file_id,
            self.settings.state_file_path,
            follow_merged=True,
        )
        if rec is None:
            await message.reply_text("⚠️ Esa factura ya no está en el registro.")
            return True

        primary_id = str(rec["file_id"])
        updated, changes = apply_manual_invoice_edits(rec, raw_text)
        if not changes:
            self.awaiting_invoice_edit_by_chat[chat_id] = primary_id
            retry_msg = await message.reply_text(
                "⚠️ Usa formato <code>monto: 49.90, proveedor: OpenAI, fecha: 2026-12-01</code> o <code>cancelar</code>.",
                parse_mode=ParseMode.HTML,
            )
            if hasattr(self, "_remember_prompt_message"):
                self._remember_prompt_message(chat_id, retry_msg)  # type: ignore[attr-defined]
            return True

        updated["status"] = "CONFIRMED"
        await asyncio.to_thread(
            save_invoice_record,
            primary_id,
            updated,
            self.settings.state_file_path,
        )
        old_card_mid: int | None = None
        if hasattr(self, "_awaiting_invoice_card_by_chat"):
            popped = self._awaiting_invoice_card_by_chat.pop(chat_id, None)  # type: ignore[attr-defined]
            if isinstance(popped, int):
                old_card_mid = popped

        edited_in_place = False
        if old_card_mid is not None and self.application is not None:
            try:
                await self.application.bot.edit_message_text(
                    chat_id=chat_id,
                    message_id=old_card_mid,
                    text=self._format_invoice_html(updated, header="✅ Factura actualizada y confirmada"),
                    parse_mode=ParseMode.HTML,
                    reply_markup=None,
                    disable_web_page_preview=True,
                )
                edited_in_place = True
            except Exception:
                edited_in_place = False

        if not edited_in_place:
            if old_card_mid is not None and hasattr(self, "_safe_delete_message"):
                await self._safe_delete_message(chat_id, old_card_mid)  # type: ignore[attr-defined]
            await message.reply_text(
                self._format_invoice_html(updated, header="✅ Factura actualizada y confirmada"),
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
        upd_year = str(updated.get("year", ""))
        upd_month = str(updated.get("month", ""))
        if self._should_auto_update_billing_report(upd_year, upd_month):
            await self.generate_and_save_monthly_expense_report(
                year_str=upd_year,
                month_str=upd_month,
                notify=False,
            )
        return True
