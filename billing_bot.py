"""Telegram billing & expense reporting mixin absorbed into the unified NELHEALTHCOACH bot."""

from __future__ import annotations

import asyncio
import html
import io
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import ContextTypes

from billing_gemini import (
    ExtractedInvoice,
    MonthExpenseSummary,
    analyze_invoice_file,
    compute_month_expense_summary,
    generate_monthly_expense_report,
)
from billing_service import (
    BILLING_CATEGORIES,
    BillingMonthStructure,
    collect_previous_month_expense_report,
    create_or_update_monthly_expense_doc,
    ensure_month_billing_structure,
    fetch_invoice_payload_for_ai,
    get_invoice_record,
    get_month_invoices,
    list_all_billing_periods,
    list_month_pending_invoices,
    save_invoice_record,
    save_monthly_report_record,
    set_invoice_status,
)
from drive_service import DriveStorageQuotaError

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


class BillingBotMixin:
    """Mixin providing invoice scanning, expense reporting, and finance Telegram commands."""

    settings: Settings
    application: Any
    awaiting_invoice_edit_by_chat: dict[int, str]
    billing_scan_callback: Any

    def _billing_drive_creds(self) -> Path:
        return self.settings.google_oauth_credentials or self.settings.google_application_credentials

    @staticmethod
    def _build_invoice_keyboard(file_id: str) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Confirmar", callback_data=f"inv_confirm:{file_id}"),
                    InlineKeyboardButton("✏️ Corregir", callback_data=f"inv_edit:{file_id}"),
                    InlineKeyboardButton("🗑️ Ignorar", callback_data=f"inv_ignore:{file_id}"),
                ]
            ]
        )

    @staticmethod
    def _format_invoice_html(rec: dict[str, Any], header: str = "🧾 Nueva factura detectada") -> str:
        curr = str(rec.get("currency", "USD")).upper()
        total = float(rec.get("total_amount", 0.0) or 0.0)
        usd_eq = float(rec.get("usd_equivalent", 0.0) or 0.0)
        amt_str = f"{total:,.2f} {curr}"
        if curr != "USD" and usd_eq > 0:
            amt_str += f" (≈ ${usd_eq:,.2f} USD)"

        lines = [
            f"<b>{html.escape(header)}</b>",
            f"📂 <b>Categoría:</b> {html.escape(str(rec.get('category_name', 'N/D')))}",
            f"📄 <b>Archivo:</b> <code>{html.escape(str(rec.get('file_name', rec.get('file_id', ''))))}</code>",
            f"🏢 <b>Proveedor:</b> {html.escape(str(rec.get('vendor') or 'No identificado'))}",
            f"📅 <b>Fecha:</b> <code>{html.escape(str(rec.get('invoice_date') or 'N/D'))}</code>",
            f"💵 <b>Monto:</b> <b>{html.escape(amt_str)}</b>",
            f"📝 <b>Concepto:</b> {html.escape(str(rec.get('concept') or 'N/D'))}",
        ]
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
        if rec.get("web_view_link"):
            lines.append(f"🔗 <a href=\"{html.escape(str(rec['web_view_link']))}\">Ver archivo en Drive</a>")
        return "\n".join(lines)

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

        pending_files, total_in_drive = await asyncio.to_thread(
            list_month_pending_invoices,
            structure,
            self.settings.state_file_path,
            creds,
        )

        if not pending_files:
            if notify_always:
                invoices = await asyncio.to_thread(
                    get_month_invoices,
                    target_year,
                    target_month,
                    state_path=self.settings.state_file_path,
                )
                summary = compute_month_expense_summary(structure.period_key, invoices)
                await self.notify_info(  # type: ignore[attr-defined]
                    f"✅ Escaneo de facturas completado (<code>{target_year}/{target_month}/Finanzas</code>): "
                    f"no hay facturas nuevas pendientes ({total_in_drive} archivo(s) en Drive).\n"
                    f"💰 Acumulado del mes: <b>${summary.total_usd:,.2f} USD</b> en <b>{summary.total_invoices}</b> factura(s).\n"
                    "Usa /informe_gastos para actualizar el Google Doc o /gastos para ver el desglose."
                )
            return {"processed": 0, "valid": 0, "total_in_drive": total_in_drive}

        processed_count = 0
        valid_count = 0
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
                    "status": status,
                    **extracted.model_dump(),
                }
                await asyncio.to_thread(
                    save_invoice_record,
                    file_id,
                    record,
                    self.settings.state_file_path,
                )
                processed_count += 1
                if extracted.is_valid_invoice:
                    valid_count += 1
                    await self._send_admin_message(  # type: ignore[attr-defined]
                        text=self._format_invoice_html(record),
                        reply_markup=self._build_invoice_keyboard(file_id),
                    )
                else:
                    await self.notify_info(  # type: ignore[attr-defined]
                        f"ℹ️ Archivo omitido en <b>{html.escape(category_name)}</b>: "
                        f"<code>{html.escape(file_name)}</code> no parece ser una factura "
                        f"({html.escape(extracted.notes or 'sin importe de gasto')})."
                    )
            except Exception as exc:
                logger.exception("Error procesando factura '%s' (%s): %s", file_name, file_id, exc)
                await self.notify_error(  # type: ignore[attr-defined]
                    f"No se pudo analizar la factura '{file_name}' en {category_name}:\n{exc}"
                )
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

        if valid_count > 0:
            await self.generate_and_save_monthly_expense_report(
                year_str=target_year,
                month_str=target_month,
                notify=True,
            )

        return {
            "processed": processed_count,
            "valid": valid_count,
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
            "• /informe_gastos [MM | YYYY/MM | anterior] — Generar/actualizar Google Doc de gastos",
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
        rec = await asyncio.to_thread(get_invoice_record, file_id, self.settings.state_file_path)
        if rec is None:
            await query.edit_message_reply_markup(reply_markup=None)
            await query.message.reply_text("⚠️ No se encontró esa factura en el registro local.")
            return

        if action == "inv_confirm":
            updated = await asyncio.to_thread(
                set_invoice_status,
                file_id,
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
                file_id,
                "IGNORED",
                extra={"ignored_by": actor},
                state_path=self.settings.state_file_path,
            )
            if hasattr(self, "_safe_delete_message_obj"):
                await self._safe_delete_message_obj(getattr(query, "message", None))  # type: ignore[attr-defined]
            await self.generate_and_save_monthly_expense_report(
                year_str=str(rec.get("year", "")),
                month_str=str(rec.get("month", "")),
                notify=True,
            )
            return

        if action == "inv_edit":
            if hasattr(self, "_clear_prompt_messages"):
                await self._clear_prompt_messages(chat_id)  # type: ignore[attr-defined]
            self.awaiting_invoice_edit_by_chat[chat_id] = file_id
            card_mid = getattr(getattr(query, "message", None), "message_id", None)
            if isinstance(card_mid, int) and hasattr(self, "_awaiting_invoice_card_by_chat"):
                self._awaiting_invoice_card_by_chat[chat_id] = card_mid  # type: ignore[attr-defined]
            prompt_msg = await query.message.reply_text(
                f"✏️ Editando <b>{html.escape(str(rec.get('file_name', file_id)))}</b>.\n"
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

        rec = await asyncio.to_thread(get_invoice_record, file_id, self.settings.state_file_path)
        if rec is None:
            await message.reply_text("⚠️ Esa factura ya no está en el registro.")
            return True

        updated, changes = apply_manual_invoice_edits(rec, raw_text)
        if not changes:
            self.awaiting_invoice_edit_by_chat[chat_id] = file_id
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
            file_id,
            updated,
            self.settings.state_file_path,
        )
        if hasattr(self, "_awaiting_invoice_card_by_chat"):
            old_card_mid = self._awaiting_invoice_card_by_chat.pop(chat_id, None)  # type: ignore[attr-defined]
            if isinstance(old_card_mid, int) and hasattr(self, "_safe_delete_message"):
                await self._safe_delete_message(chat_id, old_card_mid)  # type: ignore[attr-defined]
        await message.reply_text(
            self._format_invoice_html(updated, header="✅ Factura actualizada y confirmada"),
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )
        await self.generate_and_save_monthly_expense_report(
            year_str=str(updated.get("year", "")),
            month_str=str(updated.get("month", "")),
            notify=True,
        )
        return True
