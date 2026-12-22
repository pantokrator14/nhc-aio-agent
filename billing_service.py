"""Google Drive, Google Docs, and state management for NELHEALTHCOACH billing inside `NELHEALTHCOACH/YYYY/MM/Finanzas`."""

from __future__ import annotations

import io
import logging
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from googleapiclient.discovery import Resource
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

import drive_service
from drive_service import (
    DOCX_MIME_TYPE,
    FINANCE_FOLDER_NAME,
    GOOGLE_DOC_MIME_TYPE,
    GOOGLE_FOLDER_MIME_TYPE,
    PDF_MIME_TYPE,
    DriveServiceError,
    DriveStorageQuotaError,
    _STATE_LOCK,
    _create_subfolder,
    _empty_state,
    _escape_drive_query_value,
    _execute_with_retry,
    _extract_docx_text,
    _extract_pdf_text,
    _find_subfolder_id,
    _format_storage_quota_message,
    _get_docs_client,
    _get_drive_client,
    _get_service_account_email,
    _get_state_path,
    _is_storage_quota_error,
    _normalize_match_text,
    _read_state_unlocked,
    _resolve_credentials_path,
    _save_state_unlocked,
    _strip_folder_number_prefix,
    _utf16_len,
    ensure_month_structure,
    ensure_template_subfolders,
    load_state,
)

logger = logging.getLogger(__name__)

GOOGLE_SHEET_MIME_TYPE = "application/vnd.google-apps.spreadsheet"
SUPPORTED_IMAGE_MIMES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_TEXT_EXTS = {".txt", ".md", ".csv", ".json", ".html", ".htm"}

BILLING_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("infraestructura_ia", "01. Infraestructura e IA"),
    ("diseno_edicion", "02. Diseño y Edición"),
    ("pautas_marketing", "03. Pautas y Marketing"),
    ("operaciones_otros", "04. Operaciones y Otros"),
    ("honorarios_profesionales", "05. Honorarios Profesionales"),
    ("compra_equipos", "06. Compra de Equipos"),
)
CATEGORY_NAME_BY_KEY: dict[str, str] = dict(BILLING_CATEGORIES)
CATEGORY_KEYS: tuple[str, ...] = tuple(key for key, _ in BILLING_CATEGORIES)

_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("infraestructura_ia", ("infraestructura e ia", "infraestructura")),
    ("diseno_edicion", ("diseno y edicion", "diseno", "edicion")),
    ("pautas_marketing", ("pautas y marketing", "pautas", "marketing")),
    ("operaciones_otros", ("operaciones y otros", "operaciones", "otros")),
    ("honorarios_profesionales", ("honorarios profesionales", "honorarios", "honorario", "profesionales")),
    ("compra_equipos", ("compra de equipos", "compra de equipo", "equipos", "equipo", "equipamiento")),
)

_INVOICE_CAPTION_PATTERN = re.compile(
    r"\b(?:factura|facturas|recibo|recibos|comprobante|comprobantes|gasto|gastos|pago|pagos|finanzas|invoice|receipt|billing)\b",
    re.IGNORECASE,
)
_TIKTOK_CAPTION_PATTERN = re.compile(
    r"\b(?:tiktok|estad[ií]sticas?|analytics|m[eé]tricas?|captures?|semana\s+(?:pasada|anterior|actual|\d+))\b",
    re.IGNORECASE,
)

_CONFIDENCE_RANK: dict[str, int] = {"BAJA": 1, "MEDIA": 2, "ALTA": 3}
_NON_ACTIVE_INVOICE_STATUSES = {"IGNORED", "NON_INVOICE", "MERGED_INTO"}
_SKIP_SCAN_INVOICE_STATUSES = {"ANALYZED", "CONFIRMED", "IGNORED", "NON_INVOICE", "MERGED_INTO"}


@dataclass(frozen=True, slots=True)
class CategoryFolderInfo:
    """Resolved Drive subfolder for one of the 4 billing categories inside `Finanzas/`."""

    key: str
    canonical_name: str
    drive_name: str
    folder_id: str
    created: bool = False


@dataclass(frozen=True, slots=True)
class BillingMonthStructure:
    """Resolved `YYYY/MM/Finanzas` billing folder and its 4 category subfolders."""

    year_str: str
    month_str: str
    month_folder_id: str
    finance_folder_id: str
    created_month: bool
    created_finance: bool
    created_categories: tuple[str, ...]
    category_folders: dict[str, CategoryFolderInfo]

    @property
    def period_key(self) -> str:
        return f"{self.year_str}/{self.month_str}"


def match_category_key(folder_name: str) -> str | None:
    """Map a Drive folder name (with or without `01.` prefix) to a canonical category key."""
    norm = _normalize_match_text(folder_name)
    norm_no_num = re.sub(r"^\d+\s*[\.\-\):]*\s*", "", norm).strip()
    for key, canonical in BILLING_CATEGORIES:
        canon_norm = _normalize_match_text(canonical)
        canon_no_num = re.sub(r"^\d+\s*[\.\-\):]*\s*", "", canon_norm).strip()
        if norm == canon_norm or norm_no_num == canon_no_num:
            return key
    if "infraestructura" in norm_no_num or norm_no_num == "ia":
        return "infraestructura_ia"
    if "diseno" in norm_no_num or "edicion" in norm_no_num:
        return "diseno_edicion"
    if "pautas" in norm_no_num or "marketing" in norm_no_num:
        return "pautas_marketing"
    if "operaciones" in norm_no_num or "otros" in norm_no_num:
        return "operaciones_otros"
    if "honorario" in norm_no_num or "profesional" in norm_no_num:
        return "honorarios_profesionales"
    if "compra" in norm_no_num or "equipo" in norm_no_num or "equipamiento" in norm_no_num:
        return "compra_equipos"
    return None


def resolve_category_from_text(text: str) -> tuple[str, str] | None:
    """Detect if a Telegram caption explicitly names one of the 6 billing categories.

    Returns `(category_key, canonical_name)` or `None`. Uses word boundaries to avoid
    false matches (e.g. `ia` inside `semana` or `guia`).
    """
    norm = _normalize_match_text(text or "")
    if not norm:
        return None

    # First check exact canonical names (with or without `01.` prefix)
    for key, canonical in BILLING_CATEGORIES:
        canon_norm = _normalize_match_text(canonical)
        canon_no_num = re.sub(r"^\d+\s*[\.\-\):]*\s*", "", canon_norm).strip()
        if canon_norm and canon_norm in norm:
            return key, canonical
        if canon_no_num and re.search(rf"(?<!\w){re.escape(canon_no_num)}(?!\w)", norm):
            return key, canonical

    # Check word-boundary aliases/keywords (avoid generic single words like 'otros' unless paired with category context)
    for key, phrases in _CATEGORY_KEYWORDS:
        for phrase in phrases:
            if phrase == "otros" and not _INVOICE_CAPTION_PATTERN.search(norm):
                continue
            if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", norm):
                return key, CATEGORY_NAME_BY_KEY[key]

    # Standalone "ia" only when explicitly used as a category name (e.g. "ia", "cat ia", "factura ia")
    if re.fullmatch(r"(?:(?:factura|recibo|comprobante|gasto|cat(?:egoria)?|carpeta)\s+)?ia", norm.strip()):
        return "infraestructura_ia", CATEGORY_NAME_BY_KEY["infraestructura_ia"]

    # Check explicit category number marker (e.g. "cat 01", "carpeta 6", "01.")
    m_num = re.search(r"\b(?:cat(?:egoria)?|carpeta)?\s*0?([1-6])(?:\s*\.|\b)", norm)
    if m_num and (
        re.search(r"\b(?:cat(?:egoria)?|carpeta)\b", norm)
        or _INVOICE_CAPTION_PATTERN.search(norm)
        or re.fullmatch(r"0?[1-6]\.?", norm.strip())
    ):
        idx = int(m_num.group(1)) - 1
        return BILLING_CATEGORIES[idx]

    return None


def looks_like_invoice_caption(text: str) -> bool:
    """Return True if a Telegram caption suggests the uploaded file(s) are invoice(s)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _INVOICE_CAPTION_PATTERN.search(cleaned):
        return True
    return resolve_category_from_text(cleaned) is not None


def looks_like_tiktok_caption(text: str) -> bool:
    """Return True if a Telegram caption clearly refers to TikTok analytics captures."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return _TIKTOK_CAPTION_PATTERN.search(cleaned) is not None


def _normalize_invoice_number(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(raw or "").lower()).strip()


def _normalize_vendor_key(raw: str) -> str:
    cleaned = _normalize_match_text(str(raw or ""))
    cleaned = re.sub(r"\b(?:inc|llc|ltd|corp|s\.?a\.?|s\.?l\.?|co|com)\b", "", cleaned)
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def _vendors_compatible(v1: str, v2: str) -> bool:
    k1 = _normalize_vendor_key(v1)
    k2 = _normalize_vendor_key(v2)
    if not k1 or not k2:
        return True
    if k1 == k2 or k1 in k2 or k2 in k1:
        return True
    t1 = set(k1.split())
    t2 = set(k2.split())
    return bool(t1 and t2 and (t1 & t2))


def invoices_are_exact_duplicates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Deterministically detect if two invoice records represent the exact same invoice.

    Never merges two invoices that both have different non-empty `invoice_number` values.
    """
    num_a = _normalize_invoice_number(str(a.get("invoice_number", "")))
    num_b = _normalize_invoice_number(str(b.get("invoice_number", "")))
    if num_a and num_b:
        if len(num_a) >= 4 and len(num_b) >= 4:
            if num_a != num_b:
                return False
            return _vendors_compatible(str(a.get("vendor", "")), str(b.get("vendor", "")))

    vendor_a = _normalize_vendor_key(str(a.get("vendor", "")))
    vendor_b = _normalize_vendor_key(str(b.get("vendor", "")))
    date_a = str(a.get("invoice_date", "")).strip()
    date_b = str(b.get("invoice_date", "")).strip()
    amt_a = round(float(a.get("total_amount", 0.0) or 0.0), 2)
    amt_b = round(float(b.get("total_amount", 0.0) or 0.0), 2)
    curr_a = str(a.get("currency", "USD")).strip().upper() or "USD"
    curr_b = str(b.get("currency", "USD")).strip().upper() or "USD"

    if (
        vendor_a
        and vendor_b
        and _vendors_compatible(vendor_a, vendor_b)
        and date_a
        and date_a == date_b
        and amt_a > 0
        and amt_a == amt_b
        and curr_a == curr_b
    ):
        return True
    return False


def _combine_short_notes(note_a: str, note_b: str) -> str:
    parts: list[str] = []
    for raw in (note_a, note_b):
        cleaned = str(raw or "").strip()
        if not cleaned:
            continue
        if cleaned.lower() not in {p.lower() for p in parts}:
            parts.append(cleaned)
    combined = " | ".join(parts)
    if len(combined) > 220:
        return combined[:217].rstrip() + "..."
    return combined


def _normalize_additional_files(record: dict[str, Any]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = {str(record.get("file_id", "")).strip()}
    for entry in record.get("additional_files") or []:
        if not isinstance(entry, dict):
            continue
        fid = str(entry.get("file_id", "")).strip()
        if not fid or fid in seen:
            continue
        seen.add(fid)
        items.append(
            {
                "file_id": fid,
                "file_name": str(entry.get("file_name", fid)),
                "web_view_link": str(entry.get("web_view_link", "")),
                "version_signature": str(entry.get("version_signature", "")),
            }
        )
    return items


def merge_invoice_records(primary: dict[str, Any], secondary: dict[str, Any]) -> dict[str, Any]:
    """Consolidate two records of the same invoice without double-counting amounts."""
    merged = dict(primary)
    primary_id = str(primary.get("file_id", "")).strip()

    # Prefer richer/non-empty string metadata
    for field_name in ("vendor", "invoice_number", "responsible_person", "payment_method"):
        val_p = str(primary.get(field_name, "") or "").strip()
        val_s = str(secondary.get(field_name, "") or "").strip()
        if not val_p and val_s:
            merged[field_name] = val_s
        elif val_p and val_s and len(val_s) > len(val_p) and field_name in {"vendor", "payment_method"}:
            merged[field_name] = val_s

    # Prefer full YYYY-MM-DD date if one is missing or shorter
    date_p = str(primary.get("invoice_date", "") or "").strip()
    date_s = str(secondary.get("invoice_date", "") or "").strip()
    if not date_p and date_s:
        merged["invoice_date"] = date_s
    elif len(date_s) == 10 and len(date_p) != 10:
        merged["invoice_date"] = date_s

    # Prefer more descriptive concept
    concept_p = str(primary.get("concept", "") or "").strip()
    concept_s = str(secondary.get("concept", "") or "").strip()
    if not concept_p and concept_s:
        merged["concept"] = concept_s
    elif concept_s and len(concept_s) > len(concept_p) + 6:
        merged["concept"] = concept_s

    # Never sum totals across screenshots of the same invoice
    amt_p = round(max(0.0, float(primary.get("total_amount", 0.0) or 0.0)), 2)
    amt_s = round(max(0.0, float(secondary.get("total_amount", 0.0) or 0.0)), 2)
    curr_p = str(primary.get("currency", "USD") or "USD").strip().upper()
    curr_s = str(secondary.get("currency", "USD") or "USD").strip().upper()
    if amt_p <= 0.0 and amt_s > 0.0:
        merged["total_amount"] = amt_s
        merged["currency"] = curr_s
        merged["usd_equivalent"] = round(max(0.0, float(secondary.get("usd_equivalent", 0.0) or 0.0)), 2)
        if curr_s == "USD" and merged["usd_equivalent"] == 0.0:
            merged["usd_equivalent"] = amt_s
    else:
        usd_p = round(max(0.0, float(primary.get("usd_equivalent", 0.0) or 0.0)), 2)
        usd_s = round(max(0.0, float(secondary.get("usd_equivalent", 0.0) or 0.0)), 2)
        if usd_p <= 0.0 and usd_s > 0.0 and curr_p == curr_s:
            merged["usd_equivalent"] = usd_s
        elif curr_p == "USD" and amt_p > 0.0 and usd_p == 0.0:
            merged["usd_equivalent"] = amt_p

    for num_field in ("subtotal", "tax_amount"):
        np_val = round(max(0.0, float(primary.get(num_field, 0.0) or 0.0)), 2)
        ns_val = round(max(0.0, float(secondary.get(num_field, 0.0) or 0.0)), 2)
        if np_val <= 0.0 and ns_val > 0.0:
            merged[num_field] = ns_val

    type_p = str(primary.get("billing_type", "OTRO") or "OTRO").upper()
    type_s = str(secondary.get("billing_type", "OTRO") or "OTRO").upper()
    if type_p == "OTRO" and type_s != "OTRO":
        merged["billing_type"] = type_s

    conf_p = str(primary.get("confidence", "MEDIA") or "MEDIA").upper()
    conf_s = str(secondary.get("confidence", "MEDIA") or "MEDIA").upper()
    best_conf = conf_p if _CONFIDENCE_RANK.get(conf_p, 2) >= _CONFIDENCE_RANK.get(conf_s, 2) else conf_s
    if (
        merged.get("vendor")
        and merged.get("invoice_date")
        and float(merged.get("total_amount", 0.0) or 0.0) > 0
        and (merged.get("invoice_number") or merged.get("payment_method"))
    ):
        best_conf = "ALTA"
    merged["confidence"] = best_conf

    # Merge additional_files without duplicates
    extra_files = _normalize_additional_files(primary)
    seen_ids = {primary_id, *(f["file_id"] for f in extra_files)}
    candidates = [
        {
            "file_id": str(secondary.get("file_id", "")).strip(),
            "file_name": str(secondary.get("file_name", secondary.get("file_id", ""))),
            "web_view_link": str(secondary.get("web_view_link", "")),
            "version_signature": str(secondary.get("version_signature", "")),
        },
        *_normalize_additional_files(secondary),
    ]
    for cand in candidates:
        fid = cand["file_id"]
        if fid and fid not in seen_ids:
            seen_ids.add(fid)
            extra_files.append(cand)
    merged["additional_files"] = extra_files

    # Preserve telegram_messages mapping
    tg_msgs: dict[str, int] = {}
    for src in (primary.get("telegram_messages"), secondary.get("telegram_messages")):
        if isinstance(src, dict):
            for k, v in src.items():
                try:
                    tg_msgs[str(k)] = int(v)
                except (TypeError, ValueError):
                    continue
    if tg_msgs:
        merged["telegram_messages"] = tg_msgs

    merged["notes"] = _combine_short_notes(
        str(primary.get("notes", "")),
        str(secondary.get("notes", "")),
    )
    if not merged.get("web_view_link") and secondary.get("web_view_link"):
        merged["web_view_link"] = str(secondary["web_view_link"])
    if not merged.get("category_reasoning") and secondary.get("category_reasoning"):
        merged["category_reasoning"] = str(secondary["category_reasoning"])
    if str(primary.get("status", "")).upper() == "CONFIRMED" or str(secondary.get("status", "")).upper() == "CONFIRMED":
        merged["status"] = "CONFIRMED"

    merged["updated_at"] = datetime.now(timezone.utc).isoformat()
    return merged


def format_invoice_upload_filename(
    *,
    original_name: str,
    vendor: str = "",
    invoice_date: str = "",
    total_amount: float = 0.0,
    currency: str = "USD",
    part_index: int | None = None,
    total_parts: int = 1,
    fallback_ext: str = ".jpg",
) -> str:
    """Build a clean, readable Drive filename for an invoice uploaded via Telegram."""
    orig = Path(original_name or "").name
    ext = Path(orig).suffix.lower() or fallback_ext

    safe_vendor = re.sub(r"[^A-Za-z0-9]+", "_", _normalize_match_text(vendor)).strip("_")[:32]
    safe_date = invoice_date.strip() if re.fullmatch(r"20\d{2}-\d{2}-\d{2}", invoice_date.strip()) else ""
    amt_part = f"{total_amount:.2f}{currency.upper()}" if total_amount > 0 else ""

    stem_parts = [p for p in (safe_date, safe_vendor, amt_part) if p]
    if not stem_parts:
        clean_orig = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(orig).stem).strip("_")
        stem_parts = [clean_orig[:48] or "factura"]

    if total_parts > 1 and part_index is not None:
        stem_parts.append(f"p{part_index + 1}")

    return "_".join(stem_parts) + ext


# ---------------------------------------------------------------------------
# Local JSON state helpers (shared `state.json` + `_STATE_LOCK`)
# ---------------------------------------------------------------------------


def save_invoice_record(
    file_id: str,
    record: dict[str, Any],
    state_path: Path | str | None = None,
) -> None:
    """Insert or update one extracted invoice record in `state.json`."""
    path = _get_state_path(state_path)
    with _STATE_LOCK:
        try:
            state = _read_state_unlocked(path)
        except DriveServiceError:
            state = _empty_state()
        state["invoices"][str(file_id)] = {
            **dict(record),
            "file_id": str(file_id),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_state_unlocked(state, path)


def set_invoice_status(
    file_id: str,
    status: str,
    *,
    extra: dict[str, Any] | None = None,
    state_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Update status and optional fields of an existing invoice record in `state.json`."""
    path = _get_state_path(state_path)
    with _STATE_LOCK:
        try:
            state = _read_state_unlocked(path)
        except DriveServiceError:
            state = _empty_state()
        existing = state["invoices"].get(str(file_id))
        if not isinstance(existing, dict):
            return None
        updated = dict(existing)
        updated["status"] = status
        if extra:
            updated.update(extra)
        updated["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["invoices"][str(file_id)] = updated
        _save_state_unlocked(state, path)
        return updated


def get_invoice_record(
    file_id: str,
    state_path: Path | str | None = None,
    *,
    follow_merged: bool = False,
) -> dict[str, Any] | None:
    """Return a stored invoice record by Drive `file_id`, or None."""
    state = load_state(state_path)
    invoices = state.get("invoices", {})
    rec = invoices.get(str(file_id))
    if not isinstance(rec, dict):
        return None
    if follow_merged and str(rec.get("status", "")).upper() == "MERGED_INTO":
        target_id = str(rec.get("merged_into", "")).strip()
        target = invoices.get(target_id) if target_id else None
        if isinstance(target, dict):
            return dict(target)
    return dict(rec)


def link_merged_invoice(
    primary_id: str,
    secondary_file_meta: dict[str, Any],
    secondary_record: dict[str, Any] | None = None,
    *,
    merge_reason: str = "",
    state_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Merge a secondary/continuation file into an existing invoice and mark it `MERGED_INTO`."""
    path = _get_state_path(state_path)
    sec_id = str(secondary_file_meta.get("id") or (secondary_record or {}).get("file_id", "")).strip()
    if not sec_id or sec_id == str(primary_id).strip():
        return get_invoice_record(primary_id, state_path)

    with _STATE_LOCK:
        try:
            state = _read_state_unlocked(path)
        except DriveServiceError:
            state = _empty_state()
        invoices = state.setdefault("invoices", {})
        primary = invoices.get(str(primary_id))
        if not isinstance(primary, dict):
            return None
        if str(primary.get("status", "")).upper() == "MERGED_INTO":
            redirect = str(primary.get("merged_into", "")).strip()
            if redirect and isinstance(invoices.get(redirect), dict):
                primary_id = redirect
                primary = invoices[redirect]

        sec_payload = dict(secondary_record or {})
        sec_payload.setdefault("file_id", sec_id)
        sec_payload.setdefault("file_name", str(secondary_file_meta.get("name", sec_id)))
        sec_payload.setdefault("web_view_link", str(secondary_file_meta.get("webViewLink", "")))
        sec_payload.setdefault("version_signature", str(secondary_file_meta.get("version_signature", "")))

        merged = merge_invoice_records(primary, sec_payload)
        if merge_reason:
            merged["last_merge_reason"] = merge_reason
        invoices[str(primary_id)] = merged

        # If secondary itself had additional_files, re-point those tombstones to primary_id
        for extra in sec_payload.get("additional_files") or []:
            if not isinstance(extra, dict):
                continue
            eid = str(extra.get("file_id", "")).strip()
            if eid and eid in invoices and isinstance(invoices[eid], dict):
                if str(invoices[eid].get("status", "")).upper() == "MERGED_INTO":
                    invoices[eid]["merged_into"] = str(primary_id)
                    invoices[eid]["updated_at"] = datetime.now(timezone.utc).isoformat()

        invoices[sec_id] = {
            "file_id": sec_id,
            "file_name": str(sec_payload.get("file_name", sec_id)),
            "web_view_link": str(sec_payload.get("web_view_link", "")),
            "version_signature": str(sec_payload.get("version_signature", "")),
            "year": str(merged.get("year", sec_payload.get("year", ""))),
            "month": str(merged.get("month", sec_payload.get("month", ""))),
            "category_key": str(merged.get("category_key", sec_payload.get("category_key", ""))),
            "category_name": str(merged.get("category_name", sec_payload.get("category_name", ""))),
            "status": "MERGED_INTO",
            "merged_into": str(primary_id),
            "merge_reason": merge_reason,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_state_unlocked(state, path)
        return dict(merged)


def save_invoice_telegram_messages(
    file_id: str,
    chat_messages: dict[int | str, int],
    state_path: Path | str | None = None,
) -> None:
    """Persist Telegram `(chat_id -> message_id)` mappings on an invoice record."""
    if not chat_messages:
        return
    path = _get_state_path(state_path)
    with _STATE_LOCK:
        try:
            state = _read_state_unlocked(path)
        except DriveServiceError:
            state = _empty_state()
        rec = state.get("invoices", {}).get(str(file_id))
        if not isinstance(rec, dict):
            return
        tg_msgs = dict(rec.get("telegram_messages") or {})
        for cid, mid in chat_messages.items():
            try:
                tg_msgs[str(cid)] = int(mid)
            except (TypeError, ValueError):
                continue
        rec["telegram_messages"] = tg_msgs
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["invoices"][str(file_id)] = rec
        _save_state_unlocked(state, path)


def reconcile_exact_duplicate_invoices(
    year_str: str,
    month_str: str,
    state_path: Path | str | None = None,
) -> list[tuple[str, str]]:
    """Merge any active invoices in `YYYY/MM` that are exact deterministic duplicates."""
    active = get_month_invoices(year_str, month_str, include_ignored=False, state_path=state_path)
    merged_pairs: list[tuple[str, str]] = []
    merged_away: set[str] = set()

    for i, rec_a in enumerate(active):
        id_a = str(rec_a.get("file_id", ""))
        if not id_a or id_a in merged_away:
            continue
        current_a = rec_a
        for rec_b in active[i + 1 :]:
            id_b = str(rec_b.get("file_id", ""))
            if not id_b or id_b in merged_away:
                continue
            if invoices_are_exact_duplicates(current_a, rec_b):
                updated = link_merged_invoice(
                    id_a,
                    {"id": id_b, "name": rec_b.get("file_name", id_b)},
                    rec_b,
                    merge_reason="Duplicado exacto consolidado automáticamente.",
                    state_path=state_path,
                )
                if updated is not None:
                    current_a = updated
                    merged_away.add(id_b)
                    merged_pairs.append((id_a, id_b))
    return merged_pairs


def get_month_invoices(
    year_str: str,
    month_str: str,
    *,
    include_ignored: bool = False,
    state_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return stored invoice records for a given `YYYY/MM` period."""
    target_year = year_str.strip()
    target_month = month_str.strip().zfill(2) if month_str.strip().isdigit() else month_str.strip()
    state = load_state(state_path)
    items: list[dict[str, Any]] = []
    for rec in state.get("invoices", {}).values():
        if not isinstance(rec, dict):
            continue
        if str(rec.get("year", "")).strip() != target_year:
            continue
        if str(rec.get("month", "")).strip().zfill(2) != target_month:
            continue
        status = str(rec.get("status", "")).upper()
        if status == "MERGED_INTO":
            continue
        if not include_ignored and status in _NON_ACTIVE_INVOICE_STATUSES:
            continue
        items.append(dict(rec))
    items.sort(
        key=lambda r: (
            str(r.get("category_name", "")),
            str(r.get("invoice_date", "")),
            str(r.get("file_name", "")),
        )
    )
    return items


def save_monthly_report_record(
    period_key: str,
    report_meta: dict[str, Any],
    state_path: Path | str | None = None,
) -> None:
    """Persist metadata of the generated monthly expense Google Doc in `state.json`."""
    path = _get_state_path(state_path)
    with _STATE_LOCK:
        try:
            state = _read_state_unlocked(path)
        except DriveServiceError:
            state = _empty_state()
        state["monthly_reports"][period_key] = {
            **dict(report_meta),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_state_unlocked(state, path)


def get_monthly_report_record(
    period_key: str,
    state_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return stored monthly expense report metadata for `YYYY/MM`, or None."""
    state = load_state(state_path)
    rec = state.get("monthly_reports", {}).get(period_key)
    return dict(rec) if isinstance(rec, dict) else None


# ---------------------------------------------------------------------------
# Drive folder resolution (`NELHEALTHCOACH / YYYY / MM / Finanzas / 4 Categories`)
# ---------------------------------------------------------------------------


def _list_subfolders(service: Resource, parent_id: str) -> list[dict[str, Any]]:
    query = (
        f"'{parent_id}' in parents "
        f"and mimeType = '{GOOGLE_FOLDER_MIME_TYPE}' "
        "and trashed = false"
    )
    response = _execute_with_retry(
        service.files().list(
            q=query,
            spaces="drive",
            corpora="allDrives",
            fields="files(id, name)",
            pageSize=100,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ),
        f"list_subfolders({parent_id})",
    )
    return [f for f in (response.get("files") or []) if isinstance(f, dict)]


def _verify_root_folder(
    service: Resource,
    root_folder_id: str,
    creds_path: Path,
) -> None:
    """Verify `root_folder_id` exists, is not trashed, and is accessible."""
    try:
        root_meta = _execute_with_retry(
            service.files().get(
                fileId=root_folder_id,
                fields="id, name, mimeType, trashed",
                supportsAllDrives=True,
            ),
            f"get_root_folder({root_folder_id})",
        )
        if root_meta.get("trashed"):
            raise DriveServiceError(
                f"La carpeta raíz DRIVE_ROOT_FOLDER_ID={root_folder_id} está en la papelera de Drive."
            )
    except HttpError as root_exc:
        if root_exc.resp.status in {403, 404}:
            sa_email = _get_service_account_email(creds_path)
            email_hint = f" con '{sa_email}'" if sa_email else ""
            raise DriveServiceError(
                f"No se puede acceder a DRIVE_ROOT_FOLDER_ID={root_folder_id} "
                f"(HTTP {root_exc.resp.status}). Verifica permisos{email_hint}."
            ) from root_exc
        raise


def list_all_billing_periods(
    root_folder_id: str,
    credentials_path: Path | str | None = None,
) -> list[tuple[str, str]]:
    """Discover all existing `(YYYY, MM)` folders inside `NELHEALTHCOACH`."""
    try:
        creds_path = _resolve_credentials_path(credentials_path)
        service = _get_drive_client(creds_path)
        _verify_root_folder(service, root_folder_id, creds_path)

        periods: set[tuple[str, str]] = set()
        for year_folder in _list_subfolders(service, root_folder_id):
            year_name = str(year_folder.get("name", "")).strip()
            if not re.fullmatch(r"20\d{2}", year_name):
                continue
            year_id = str(year_folder.get("id", "")).strip()
            if not year_id:
                continue
            for month_folder in _list_subfolders(service, year_id):
                month_name = str(month_folder.get("name", "")).strip()
                if not re.fullmatch(r"\d{1,2}", month_name):
                    continue
                month_num = int(month_name)
                if 1 <= month_num <= 12:
                    periods.add((year_name, f"{month_num:02d}"))
        return sorted(periods)
    except HttpError as exc:
        raise DriveServiceError(
            f"Error listando periodos en Google Drive ({root_folder_id}): {exc}"
        ) from exc


def ensure_finance_subfolders(
    month_folder_id: str,
    credentials_path: Path | str | None = None,
    create_if_missing: bool = True,
    *,
    service: Resource | None = None,
) -> tuple[str | None, bool, tuple[str, ...], dict[str, CategoryFolderInfo]]:
    """Ensure `Finanzas/` and its 4 category subfolders exist inside `YYYY/MM`."""
    drive = service or _get_drive_client(_resolve_credentials_path(credentials_path))
    existing_in_month = _list_subfolders(drive, month_folder_id)

    finance_folder_id: str | None = None
    for sub in existing_in_month:
        if _strip_folder_number_prefix(str(sub.get("name", ""))) in {"finanzas", "finanza"}:
            finance_folder_id = str(sub["id"])
            break

    created_finance = False
    if not finance_folder_id:
        if not create_if_missing:
            return None, False, (), {}
        finance_folder_id = _create_subfolder(drive, month_folder_id, FINANCE_FOLDER_NAME)
        created_finance = True

    existing_cat_subfolders = _list_subfolders(drive, finance_folder_id)
    matched_by_key: dict[str, dict[str, Any]] = {}
    for sub in existing_cat_subfolders:
        key = match_category_key(str(sub.get("name", "")))
        if key and key not in matched_by_key:
            matched_by_key[key] = sub

    category_folders: dict[str, CategoryFolderInfo] = {}
    created_categories: list[str] = []
    for key, canonical_name in BILLING_CATEGORIES:
        existing = matched_by_key.get(key)
        if existing is not None:
            category_folders[key] = CategoryFolderInfo(
                key=key,
                canonical_name=canonical_name,
                drive_name=str(existing.get("name", canonical_name)),
                folder_id=str(existing["id"]),
                created=False,
            )
        elif create_if_missing:
            new_cat_id = _create_subfolder(drive, finance_folder_id, canonical_name)
            created_categories.append(canonical_name)
            category_folders[key] = CategoryFolderInfo(
                key=key,
                canonical_name=canonical_name,
                drive_name=canonical_name,
                folder_id=new_cat_id,
                created=True,
            )

    return finance_folder_id, created_finance, tuple(created_categories), category_folders


def ensure_month_billing_structure(
    root_folder_id: str,
    year_str: str,
    month_str: str,
    credentials_path: Path | str | None = None,
    create_if_missing: bool = True,
) -> BillingMonthStructure | None:
    """Resolve `YYYY/MM/Finanzas` and its 4 category folders inside `NELHEALTHCOACH`."""
    normalized_year = year_str.strip()
    normalized_month = (
        month_str.strip().zfill(2) if month_str.strip().isdigit() else month_str.strip()
    )

    try:
        creds_path = _resolve_credentials_path(credentials_path)
        service = _get_drive_client(creds_path)
        _verify_root_folder(service, root_folder_id, creds_path)

        created_month = False
        year_folder_id = _find_subfolder_id(service, root_folder_id, normalized_year)
        if not year_folder_id:
            if not create_if_missing:
                return None
            year_folder_id = _create_subfolder(service, root_folder_id, normalized_year)
            created_month = True

        month_folder_id = _find_subfolder_id(service, year_folder_id, normalized_month)
        if not month_folder_id and normalized_month.startswith("0"):
            month_folder_id = _find_subfolder_id(
                service, year_folder_id, normalized_month.lstrip("0")
            )
        if not month_folder_id:
            if not create_if_missing:
                return None
            month_folder_id = _create_subfolder(service, year_folder_id, normalized_month)
            created_month = True

        if create_if_missing:
            try:
                ensure_month_structure(month_folder_id, credentials_path=creds_path)
            except Exception as struct_exc:
                logger.debug(
                    "No se pudo completar subcarpetas CM en %s/%s: %s",
                    normalized_year,
                    normalized_month,
                    struct_exc,
                )
            try:
                if (int(normalized_year), int(normalized_month)) >= (2026, 11):
                    ensure_template_subfolders(month_folder_id, credentials_path=creds_path)
            except Exception as tpl_exc:
                logger.debug(
                    "No se pudo completar subcarpetas de Plantillas en %s/%s: %s",
                    normalized_year,
                    normalized_month,
                    tpl_exc,
                )

        finance_folder_id, created_finance, created_categories, category_folders = (
            ensure_finance_subfolders(
                month_folder_id,
                credentials_path=creds_path,
                create_if_missing=create_if_missing,
                service=service,
            )
        )
        if finance_folder_id is None:
            return None

        return BillingMonthStructure(
            year_str=normalized_year,
            month_str=normalized_month,
            month_folder_id=month_folder_id,
            finance_folder_id=finance_folder_id,
            created_month=created_month,
            created_finance=created_finance,
            created_categories=created_categories,
            category_folders=category_folders,
        )
    except HttpError as exc:
        raise DriveServiceError(
            f"Error de Google Drive resolviendo Finanzas en {normalized_year}/{normalized_month}: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Invoice file discovery, download & text extraction
# ---------------------------------------------------------------------------


def is_supported_invoice_file(file_meta: dict[str, Any]) -> bool:
    """Return True if the Drive item is a supported invoice document or image."""
    mime_type = str(file_meta.get("mimeType", "")).lower()
    if mime_type == GOOGLE_FOLDER_MIME_TYPE:
        return False
    name = str(file_meta.get("name", "")).lower()
    ext = Path(name).suffix
    if mime_type in {
        PDF_MIME_TYPE,
        GOOGLE_DOC_MIME_TYPE,
        GOOGLE_SHEET_MIME_TYPE,
        DOCX_MIME_TYPE,
        *SUPPORTED_IMAGE_MIMES,
    }:
        return True
    if mime_type.startswith("text/"):
        return True
    return ext in {".pdf", ".docx", *SUPPORTED_IMAGE_EXTS, *SUPPORTED_TEXT_EXTS}


def _file_version_signature(file_meta: dict[str, Any]) -> str:
    md5 = str(file_meta.get("md5Checksum", "")).strip()
    mod = str(file_meta.get("modifiedTime", "")).strip()
    size = str(file_meta.get("size", "")).strip()
    return f"{md5}|{mod}|{size}"


def list_category_invoices(
    category_folder_id: str,
    category_key: str,
    category_name: str,
    credentials_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List supported invoice files inside a category subfolder."""
    service = _get_drive_client(credentials_path)
    query = f"'{category_folder_id}' in parents and trashed = false"
    files: list[dict[str, Any]] = []
    page_token: str | None = None

    while True:
        response = _execute_with_retry(
            service.files().list(
                q=query,
                spaces="drive",
                corpora="allDrives",
                fields="nextPageToken, files(id, name, mimeType, size, md5Checksum, createdTime, modifiedTime, webViewLink)",
                orderBy="createdTime asc",
                pageSize=100,
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            ),
            f"list_category_invoices({category_name})",
        )
        for item in response.get("files", []):
            if is_supported_invoice_file(item):
                enriched = dict(item)
                enriched["category_key"] = category_key
                enriched["category_name"] = category_name
                enriched["version_signature"] = _file_version_signature(item)
                files.append(enriched)
        page_token = response.get("nextPageToken")
        if not page_token:
            break
    return files


def list_month_pending_invoices(
    structure: BillingMonthStructure,
    state_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Return `(pending_or_updated_files, total_files_in_drive)` across the 4 categories."""
    state = load_state(state_path)
    recorded: dict[str, Any] = state.get("invoices", {})
    pending: list[dict[str, Any]] = []
    total_count = 0

    for key, _ in BILLING_CATEGORIES:
        cat_info = structure.category_folders.get(key)
        if cat_info is None:
            continue
        cat_files = list_category_invoices(
            category_folder_id=cat_info.folder_id,
            category_key=cat_info.key,
            category_name=cat_info.canonical_name,
            credentials_path=credentials_path,
        )
        total_count += len(cat_files)
        for fmeta in cat_files:
            fid = str(fmeta["id"])
            rec = recorded.get(fid)
            if isinstance(rec, dict):
                status = str(rec.get("status", "")).upper()
                prev_sig = str(rec.get("version_signature", ""))
                if status in _SKIP_SCAN_INVOICE_STATUSES and (
                    not prev_sig or prev_sig == fmeta["version_signature"]
                ):
                    continue
            pending.append(fmeta)

    return pending, total_count


def fetch_invoice_payload_for_ai(
    file_meta: dict[str, Any],
    credentials_path: Path | str | None = None,
) -> tuple[Path | None, str]:
    """Download an invoice file to temp (for PDF/image) and/or extract readable text."""
    file_id = str(file_meta["id"])
    filename = str(file_meta.get("name", file_id))
    mime_type = str(file_meta.get("mimeType", "")).lower()
    ext = Path(filename).suffix.lower()

    service = _get_drive_client(credentials_path)

    if mime_type == GOOGLE_DOC_MIME_TYPE:
        raw: bytes = _execute_with_retry(
            service.files().export(fileId=file_id, mimeType="text/plain"),
            f"export_doc({file_id})",
        )
        return None, raw.decode("utf-8-sig", errors="replace").strip()

    if mime_type == GOOGLE_SHEET_MIME_TYPE:
        raw = _execute_with_retry(
            service.files().export(fileId=file_id, mimeType="text/csv"),
            f"export_sheet({file_id})",
        )
        return None, raw.decode("utf-8-sig", errors="replace").strip()

    if mime_type == DOCX_MIME_TYPE or ext == ".docx":
        raw_bytes: bytes = _execute_with_retry(
            service.files().get_media(fileId=file_id, supportsAllDrives=True),
            f"download_docx({file_id})",
        )
        return None, _extract_docx_text(raw_bytes)

    if mime_type.startswith("text/") or ext in SUPPORTED_TEXT_EXTS:
        raw_bytes = _execute_with_retry(
            service.files().get_media(fileId=file_id, supportsAllDrives=True),
            f"download_text({file_id})",
        )
        return None, raw_bytes.decode("utf-8-sig", errors="replace").strip()

    suffix = ext or (".pdf" if mime_type == PDF_MIME_TYPE else ".jpg")
    tmp = tempfile.NamedTemporaryFile(prefix="nhc_fnc_", suffix=suffix, delete=False)
    tmp_path = Path(tmp.name)
    try:
        request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
        downloader = MediaIoBaseDownload(tmp, request, chunksize=8 * 1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=2)
        tmp.close()

        extracted_text = ""
        if mime_type == PDF_MIME_TYPE or suffix == ".pdf":
            extracted_text = _extract_pdf_text(tmp_path.read_bytes())

        return tmp_path, extracted_text
    except Exception as exc:
        try:
            tmp.close()
        except Exception:
            pass
        tmp_path.unlink(missing_ok=True)
        raise DriveServiceError(
            f"Error descargando '{filename}' ({file_id}) para análisis: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Monthly Expense Report Google Doc creation & update (in `YYYY/MM/Finanzas`)
# ---------------------------------------------------------------------------

_REPORT_BOLD_PREFIXES = (
    "Periodo:",
    "Total General:",
    "Total Facturas:",
    "Facturas en otra moneda sin convertir:",
    "Comparación Mes Anterior:",
    "Distribución por categoría:",
    "Subtotal Categoría:",
    "Categoría:",
    "Fecha:",
    "Proveedor:",
    "Concepto:",
    "Factura #:",
    "Método de pago:",
    "Tipo:",
    "Monto:",
    "Observaciones:",
)

_TITLE_PATTERN = re.compile(
    r"^(?:===\s*(.+?)\s*===|INFORME\s+MENSUAL\s+DE\s+GASTOS\b.*)$",
    re.IGNORECASE,
)
_MAJOR_SECTION_PATTERN = re.compile(
    r"^(?:RESUMEN\s+EJECUTIVO|AN[ÁA]LISIS(?:\s+Y\s+ALERTAS)?|RECOMENDACIONES|ALERTAS)\b",
    re.IGNORECASE,
)
_CATEGORY_HEADING_PATTERN = re.compile(r"^0[1-6]\.\s+.+")
_NUMBERED_PREFIX_PATTERN = re.compile(r"^\d+[\)\.]\s*")


def _normalize_report_plain_text(plain_text: str) -> str:
    """Normalize line endings, strip `===` title wrappers, and collapse excess blank lines."""
    cleaned_lines: list[str] = []
    blank_run = 0
    for raw_line in plain_text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            blank_run += 1
            if cleaned_lines and blank_run <= 1:
                cleaned_lines.append("")
            continue
        blank_run = 0
        if line.startswith("===") and line.endswith("==="):
            inner = line.strip("= ").strip()
            if inner:
                line = inner
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip() + "\n"


def _match_bold_prefix_colon_pos(line: str) -> int | None:
    """Return index of `:` when `line` starts with a recognized report field label."""
    stripped = line.strip()
    m_num = _NUMBERED_PREFIX_PATTERN.match(stripped)
    candidate = stripped[m_num.end() :] if m_num else stripped
    matched = next(
        (p for p in _REPORT_BOLD_PREFIXES if candidate.lower().startswith(p.lower())),
        None,
    )
    if not matched:
        return None
    offset = len(line) - len(line.lstrip()) + (m_num.end() if m_num else 0)
    colon_pos = line.find(":", offset)
    return colon_pos if colon_pos != -1 else None


def _find_doc_in_folder(
    service: Resource,
    folder_id: str,
    doc_title: str,
) -> dict[str, Any] | None:
    escaped = _escape_drive_query_value(doc_title)
    query = (
        f"'{folder_id}' in parents "
        f"and name = '{escaped}' "
        f"and mimeType = '{GOOGLE_DOC_MIME_TYPE}' "
        "and trashed = false"
    )
    resp = _execute_with_retry(
        service.files().list(
            q=query,
            spaces="drive",
            corpora="allDrives",
            fields="files(id, name, modifiedTime)",
            orderBy="modifiedTime desc",
            pageSize=5,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ),
        f"find_expense_doc({doc_title})",
    )
    files = resp.get("files", [])
    return files[0] if files else None


def _build_docs_formatting_requests(normalized: str) -> list[dict[str, Any]]:
    """Build Google Docs API batchUpdate requests for plain text, justified body, and headings."""
    requests_list: list[dict[str, Any]] = [
        {"insertText": {"location": {"index": 1}, "text": normalized}}
    ]
    total_end = 1 + _utf16_len(normalized)
    if total_end > 1:
        requests_list.extend(
            [
                {
                    "updateTextStyle": {
                        "range": {"startIndex": 1, "endIndex": total_end},
                        "textStyle": {
                            "bold": False,
                            "italic": False,
                            "fontSize": {"magnitude": 10.5, "unit": "PT"},
                            "weightedFontFamily": {"fontFamily": "Arial"},
                        },
                        "fields": "bold,italic,fontSize,weightedFontFamily",
                    }
                },
                {
                    "updateParagraphStyle": {
                        "range": {"startIndex": 1, "endIndex": total_end},
                        "paragraphStyle": {
                            "namedStyleType": "NORMAL_TEXT",
                            "alignment": "JUSTIFIED",
                            "lineSpacing": 115,
                            "spaceAbove": {"magnitude": 0, "unit": "PT"},
                            "spaceBelow": {"magnitude": 4, "unit": "PT"},
                        },
                        "fields": "namedStyleType,alignment,lineSpacing,spaceAbove,spaceBelow",
                    }
                },
            ]
        )

    cursor = 1
    for line in normalized.split("\n")[:-1]:
        line_u16 = _utf16_len(line)
        para_end = cursor + line_u16 + 1
        stripped = line.strip()
        if line_u16 > 0:
            if _TITLE_PATTERN.match(stripped):
                requests_list.extend(
                    [
                        {
                            "updateParagraphStyle": {
                                "range": {"startIndex": cursor, "endIndex": para_end},
                                "paragraphStyle": {
                                    "namedStyleType": "HEADING_1",
                                    "alignment": "CENTER",
                                    "spaceAbove": {"magnitude": 0, "unit": "PT"},
                                    "spaceBelow": {"magnitude": 10, "unit": "PT"},
                                },
                                "fields": "namedStyleType,alignment,spaceAbove,spaceBelow",
                            }
                        },
                        {
                            "updateTextStyle": {
                                "range": {"startIndex": cursor, "endIndex": cursor + line_u16},
                                "textStyle": {
                                    "bold": True,
                                    "fontSize": {"magnitude": 15, "unit": "PT"},
                                },
                                "fields": "bold,fontSize",
                            }
                        },
                    ]
                )
            elif _MAJOR_SECTION_PATTERN.match(stripped):
                requests_list.extend(
                    [
                        {
                            "updateParagraphStyle": {
                                "range": {"startIndex": cursor, "endIndex": para_end},
                                "paragraphStyle": {
                                    "namedStyleType": "HEADING_2",
                                    "alignment": "START",
                                    "spaceAbove": {"magnitude": 10, "unit": "PT"},
                                    "spaceBelow": {"magnitude": 4, "unit": "PT"},
                                },
                                "fields": "namedStyleType,alignment,spaceAbove,spaceBelow",
                            }
                        },
                        {
                            "updateTextStyle": {
                                "range": {"startIndex": cursor, "endIndex": cursor + line_u16},
                                "textStyle": {
                                    "bold": True,
                                    "fontSize": {"magnitude": 12.5, "unit": "PT"},
                                },
                                "fields": "bold,fontSize",
                            }
                        },
                    ]
                )
            elif _CATEGORY_HEADING_PATTERN.match(stripped):
                requests_list.extend(
                    [
                        {
                            "updateParagraphStyle": {
                                "range": {"startIndex": cursor, "endIndex": para_end},
                                "paragraphStyle": {
                                    "namedStyleType": "HEADING_3",
                                    "alignment": "START",
                                    "spaceAbove": {"magnitude": 10, "unit": "PT"},
                                    "spaceBelow": {"magnitude": 3, "unit": "PT"},
                                },
                                "fields": "namedStyleType,alignment,spaceAbove,spaceBelow",
                            }
                        },
                        {
                            "updateTextStyle": {
                                "range": {"startIndex": cursor, "endIndex": cursor + line_u16},
                                "textStyle": {
                                    "bold": True,
                                    "fontSize": {"magnitude": 11.5, "unit": "PT"},
                                },
                                "fields": "bold,fontSize",
                            }
                        },
                    ]
                )
            else:
                colon_pos = _match_bold_prefix_colon_pos(line)
                if colon_pos is not None:
                    prefix_u16 = _utf16_len(line[: colon_pos + 1])
                    requests_list.append(
                        {
                            "updateTextStyle": {
                                "range": {
                                    "startIndex": cursor,
                                    "endIndex": cursor + prefix_u16,
                                },
                                "textStyle": {"bold": True},
                                "fields": "bold",
                            }
                        }
                    )
        cursor = para_end

    return requests_list


def _replace_google_doc_via_docs_api(
    doc_id: str,
    plain_text: str,
    credentials_path: Path | str | None = None,
) -> None:
    docs_service = _get_docs_client(credentials_path)
    doc = _execute_with_retry(
        docs_service.documents().get(documentId=doc_id),
        f"get_doc_for_replace({doc_id})",
    )
    content = (doc.get("body") or {}).get("content") or []
    end_index = 1
    if content:
        end_index = max(1, int(content[-1].get("endIndex", 1)) - 1)

    requests_list: list[dict[str, Any]] = []
    if end_index > 1:
        requests_list.append(
            {
                "deleteContentRange": {
                    "range": {"startIndex": 1, "endIndex": end_index}
                }
            }
        )
    normalized = _normalize_report_plain_text(plain_text)
    requests_list.extend(_build_docs_formatting_requests(normalized))

    _execute_with_retry(
        docs_service.documents().batchUpdate(
            documentId=doc_id,
            body={"requests": requests_list},
        ),
        f"replace_expense_doc_via_docs_api({doc_id})",
    )


def create_or_update_monthly_expense_doc(
    finance_folder_id: str,
    year_str: str,
    month_str: str,
    report_text: str,
    credentials_path: Path | str | None = None,
) -> tuple[str, bool, str]:
    """Create or update `Informe de Gastos - MM/YYYY` inside `YYYY/MM/Finanzas`."""
    norm_month = month_str.strip().zfill(2) if month_str.strip().isdigit() else month_str.strip()
    doc_title = f"Informe de Gastos - {norm_month}/{year_str.strip()}"
    service = _get_drive_client(credentials_path)
    existing = _find_doc_in_folder(service, finance_folder_id, doc_title)

    if existing is not None:
        doc_id = str(existing["id"])
        try:
            _replace_google_doc_via_docs_api(
                doc_id, report_text, credentials_path=credentials_path
            )
            logger.info("Informe de gastos '%s' actualizado (id=%s).", doc_title, doc_id)
            return doc_id, False, doc_title
        except HttpError as exc:
            raise DriveServiceError(
                f"Error actualizando '{doc_title}' ({doc_id}): {exc}"
            ) from exc

    try:
        created = _execute_with_retry(
            service.files().create(
                body={
                    "name": doc_title,
                    "mimeType": GOOGLE_DOC_MIME_TYPE,
                    "parents": [finance_folder_id],
                },
                fields="id, name",
                supportsAllDrives=True,
            ),
            f"create_expense_doc({doc_title})",
        )
        doc_id = str(created["id"])
        _replace_google_doc_via_docs_api(
            doc_id, report_text, credentials_path=credentials_path
        )
        logger.info(
            "Informe de gastos '%s' creado en carpeta Finanzas=%s (id=%s).",
            doc_title,
            finance_folder_id,
            doc_id,
        )
        return doc_id, True, doc_title
    except HttpError as exc:
        if _is_storage_quota_error(exc):
            sa_email = ""
            try:
                sa_email = _get_service_account_email(_resolve_credentials_path(credentials_path))
            except Exception:
                pass
            raise DriveStorageQuotaError(
                _format_storage_quota_message(doc_title, finance_folder_id, sa_email)
            ) from exc
        raise DriveServiceError(
            f"Error creando '{doc_title}' en carpeta {finance_folder_id}: {exc}"
        ) from exc


def collect_previous_month_expense_report(
    root_folder_id: str,
    year_str: str,
    month_str: str,
    credentials_path: Path | str | None = None,
) -> str | None:
    """Read the previous month's `Informe de Gastos` Google Doc if it exists."""
    try:
        year = int(year_str)
        month = int(month_str) - 1
        if month < 1:
            month = 12
            year -= 1
        prev_year = f"{year:04d}"
        prev_month = f"{month:02d}"

        structure = ensure_month_billing_structure(
            root_folder_id=root_folder_id,
            year_str=prev_year,
            month_str=prev_month,
            credentials_path=credentials_path,
            create_if_missing=False,
        )
        if structure is None:
            return None

        service = _get_drive_client(credentials_path)
        doc_title = f"Informe de Gastos - {prev_month}/{prev_year}"
        existing = _find_doc_in_folder(service, structure.finance_folder_id, doc_title)
        if existing is None:
            existing = _find_doc_in_folder(service, structure.month_folder_id, doc_title)
        if existing is None:
            return None
        raw: bytes = _execute_with_retry(
            service.files().export(fileId=str(existing["id"]), mimeType="text/plain"),
            f"export_prev_expense_doc({existing['id']})",
        )
        return raw.decode("utf-8-sig", errors="replace").strip() or None
    except Exception as exc:
        logger.debug("No se pudo leer informe de gastos del mes anterior: %s", exc)
        return None


def move_drive_file_to_folder(
    file_id: str,
    target_folder_id: str,
    credentials_path: Path | str | None = None,
) -> dict[str, Any]:
    """Move a Google Drive file from its current parent(s) into `target_folder_id`."""
    try:
        service = _get_drive_client(credentials_path)
        meta = _execute_with_retry(
            service.files().get(
                fileId=file_id,
                fields="id, name, parents, webViewLink",
                supportsAllDrives=True,
            ),
            f"get_file_parents({file_id})",
        )
        old_parents = [str(p) for p in (meta.get("parents") or []) if str(p) != target_folder_id]
        kwargs: dict[str, Any] = {
            "fileId": file_id,
            "addParents": target_folder_id,
            "fields": "id, name, parents, webViewLink",
            "supportsAllDrives": True,
        }
        if old_parents:
            kwargs["removeParents"] = ",".join(old_parents)
        updated = _execute_with_retry(
            service.files().update(**kwargs),
            f"move_drive_file_to_folder({file_id}->{target_folder_id})",
        )
        logger.info("Factura movida en Drive: %s -> carpeta %s", file_id, target_folder_id)
        return dict(updated)
    except HttpError as exc:
        raise DriveServiceError(
            f"Error moviendo archivo '{file_id}' a carpeta '{target_folder_id}': {exc}"
        ) from exc


def update_invoice_category_in_drive_and_state(
    file_id: str,
    new_category_key: str,
    *,
    root_folder_id: str,
    credentials_path: Path | str | None = None,
    state_path: Path | str | None = None,
    changed_by: str = "",
) -> dict[str, Any]:
    """Move an invoice (and any merged secondary files) to another billing category folder."""
    if new_category_key not in CATEGORY_NAME_BY_KEY:
        raise DriveServiceError(f"Categoría de facturación desconocida: '{new_category_key}'")

    rec = get_invoice_record(file_id, state_path, follow_merged=True)
    if rec is None:
        raise DriveServiceError(f"Factura no encontrada en el estado local: '{file_id}'")

    primary_id = str(rec["file_id"])
    year_str = str(rec.get("year", "")).strip()
    month_str = str(rec.get("month", "")).strip().zfill(2)
    new_cat_name = CATEGORY_NAME_BY_KEY[new_category_key]

    structure = ensure_month_billing_structure(
        root_folder_id=root_folder_id,
        year_str=year_str,
        month_str=month_str,
        credentials_path=credentials_path,
        create_if_missing=True,
    )
    if structure is None or new_category_key not in structure.category_folders:
        raise DriveServiceError(
            f"No se pudo resolver la carpeta '{new_cat_name}' en {year_str}/{month_str}/Finanzas."
        )
    target_folder_id = structure.category_folders[new_category_key].folder_id

    ids_to_move = [primary_id]
    for extra in rec.get("additional_files") or []:
        if isinstance(extra, dict):
            eid = str(extra.get("file_id", "")).strip()
            if eid and eid not in ids_to_move:
                ids_to_move.append(eid)

    for fid in ids_to_move:
        move_drive_file_to_folder(fid, target_folder_id, credentials_path=credentials_path)

    path = _get_state_path(state_path)
    with _STATE_LOCK:
        try:
            state = _read_state_unlocked(path)
        except DriveServiceError:
            state = _empty_state()
        invoices = state.setdefault("invoices", {})
        current = dict(invoices.get(primary_id) or rec)
        current["category_key"] = new_category_key
        current["category_name"] = new_cat_name
        current["category_source"] = "MANUAL"
        current["category_reasoning"] = (
            f"Movida manualmente por {changed_by}." if changed_by else "Movida manualmente."
        )
        current["updated_at"] = datetime.now(timezone.utc).isoformat()
        invoices[primary_id] = current

        for eid in ids_to_move[1:]:
            if eid in invoices and isinstance(invoices[eid], dict):
                invoices[eid]["category_key"] = new_category_key
                invoices[eid]["category_name"] = new_cat_name
                invoices[eid]["updated_at"] = datetime.now(timezone.utc).isoformat()

        _save_state_unlocked(state, path)
        return current
