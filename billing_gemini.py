"""Gemini multimodal invoice extraction and monthly expense report generator."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field

from billing_service import BILLING_CATEGORIES, CATEGORY_NAME_BY_KEY
from gemini_agent import (
    GeminiAgentError,
    _delete_gemini_file_quietly,
    _resolve_client_and_model,
    _upload_media_to_gemini,
)

logger = logging.getLogger(__name__)


class ExtractedInvoice(BaseModel):
    """Structured financial fields extracted from an uploaded invoice/receipt."""

    is_valid_invoice: bool = Field(
        description="True si el archivo es una factura, recibo, comprobante de pago o estado de cuenta de un gasto; False si no corresponde a un gasto/factura."
    )
    vendor: str = Field(
        default="",
        description="Nombre del proveedor o plataforma (ej. OpenAI, Google Cloud, Meta Ads, CapCut, DigitalOcean, Canva).",
    )
    invoice_number: str = Field(
        default="",
        description="Número o código de factura/recibo si aparece en el documento, o cadena vacía.",
    )
    invoice_date: str = Field(
        default="",
        description="Fecha de emisión/cobro en formato YYYY-MM-DD si aparece legible, o cadena vacía.",
    )
    concept: str = Field(
        default="",
        description="Descripción breve y clara del servicio, suscripción, pauta o compra.",
    )
    responsible_person: str = Field(
        default="",
        description="Nombre de la persona/titular si aparece en la factura (Julio, Manuel, Yiselle u otro), o cadena vacía.",
    )
    subtotal: float = Field(
        default=0.0,
        description="Subtotal antes de impuestos si aparece desglosado; 0.0 si no aplica.",
    )
    tax_amount: float = Field(
        default=0.0,
        description="Impuestos / IVA / fees si aparecen desglosados; 0.0 si no aplica.",
    )
    total_amount: float = Field(
        default=0.0,
        description="Monto total exacto cobrado en la moneda original de la factura.",
    )
    currency: str = Field(
        default="USD",
        description="Código ISO de la moneda (ej. USD, EUR, VES, MXN). Default USD si está en dólares ($).",
    )
    usd_equivalent: float = Field(
        default=0.0,
        description="Monto equivalente en USD. Si la factura ya está en USD, igual a total_amount. Si está en otra moneda y aparece la conversión en el documento, usa ese valor; si no, 0.0.",
    )
    payment_method: str = Field(
        default="",
        description="Método de pago si aparece (ej. Visa •••• 1234, PayPal, Stripe, Zelle, Transferencia).",
    )
    billing_type: Literal["SUSCRIPCIÓN", "PAUTA_ADS", "PAGO_ÚNICO", "OTRO"] = Field(
        default="OTRO",
        description="Tipo de gasto según el documento.",
    )
    confidence: Literal["ALTA", "MEDIA", "BAJA"] = Field(
        default="MEDIA",
        description="Nivel de confianza en la lectura de montos y datos.",
    )
    notes: str = Field(
        default="",
        description="Máximo 1 frase corta (<=18 palabras) solo si hay un dato contable relevante (ej. cubierto con crédito, moneda extranjera, datos parciales); vacío si todo está normal.",
    )
    suggested_category_key: str = Field(
        default="",
        description=(
            "Clave exacta de la categoría recomendada según el gasto: "
            "'infraestructura_ia', 'diseno_edicion', 'pautas_marketing', "
            "'operaciones_otros', 'honorarios_profesionales' o 'compra_equipos'."
        ),
    )
    category_reasoning: str = Field(
        default="",
        description="Razón muy breve (<=14 palabras) de por qué corresponde esa categoría.",
    )
    matches_existing_file_id: str = Field(
        default="",
        description=(
            "Si este archivo es un duplicado O una captura adicional/continuación de la MISMA factura "
            "(por ejemplo, parte inferior con ID y tarjeta de una factura ya listada), indica su file_id exacto; "
            "de lo contrario cadena vacía."
        ),
    )
    match_reason: str = Field(
        default="",
        description="Razón breve si coincide con una factura existente (ej. 'Segunda captura: aporta ID y tarjeta').",
    )


class GroupedInvoiceItem(ExtractedInvoice):
    """One consolidated invoice extracted from one or more screenshots/files of the same batch."""

    file_indices: list[int] = Field(
        default_factory=list,
        description="Índices (0-based) de los archivos del lote que pertenecen a esta misma factura.",
    )


class BatchInvoiceExtraction(BaseModel):
    """Structured result for analyzing 1+ uploaded files together (grouping split screenshots)."""

    invoices: list[GroupedInvoiceItem] = Field(
        default_factory=list,
        description="Lista de facturas únicas detectadas (cada una puede agrupar varias capturas de la misma factura).",
    )
    non_invoice_indices: list[int] = Field(
        default_factory=list,
        description="Índices (0-based) de archivos que NO son facturas, recibos ni comprobantes de gasto.",
    )


class MonthlyExpenseReportResult(BaseModel):
    """Structured executive summary and full Google Docs expense report text."""

    executive_summary: str = Field(
        description="Resumen ejecutivo conciso (4-8 líneas) listo para enviar por Telegram con total, distribución y hallazgos."
    )
    report_document_text: str = Field(
        description="Texto plano limpio y bien estructurado para Google Docs (sin Markdown con asteriscos ni HTML)."
    )
    insights: str = Field(
        description="2 a 4 conclusiones prácticas sobre optimización de costos, suscripciones o variación mensual."
    )


@dataclass(frozen=True, slots=True)
class CategoryExpenseTotals:
    """Aggregated totals for one billing category."""

    key: str
    name: str
    invoice_count: int
    total_usd: float
    share_percent: float
    currencies_summary: str
    invoices: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class MonthExpenseSummary:
    """Aggregated monthly expense summary across all 4 categories."""

    period_key: str
    total_invoices: int
    total_usd: float
    non_usd_unconverted_count: int
    categories: tuple[CategoryExpenseTotals, ...]


INVOICE_EXTRACTION_SYSTEM_INSTRUCTION = """Eres el Analista Contable y Financiero de NELHEALTHCOACH LLC.
Tu tarea es leer facturas, recibos, comprobantes de Meta Ads, suscripciones SaaS/IA, herramientas de diseño y gastos operativos subidos por Julio, Manuel y Yiselle.

Reglas estrictas de extracción:
1. NUNCA inventes montos, fechas, proveedores ni números de factura. Si un dato no aparece legible, déjalo vacío o en 0.0 y baja `confidence`.
2. Presta máxima atención a:
   - Total final pagado (`total_amount`) vs. subtotal e impuestos.
   - Moneda real (`USD`, `EUR`, `VES`, etc.). Si dice `$` y es un servicio de EE. UU. / SaaS internacional (OpenAI, Meta, DigitalOcean, Adobe, CapCut, Google, Anthropic, etc.), usa `USD`.
   - En Meta Ads o pasarelas, distingue el monto total cobrado (`Amount billed` / `Total`) de límites o saldos pendientes.
   - Si el documento NO es una factura ni comprobante de gasto (ej. una foto personal, captura de estadísticas de TikTok/Instagram, guía o texto sin cobro), marca `is_valid_invoice = false` y explícalo en `notes`.
3. Capturas divididas o duplicadas (MUY IMPORTANTE):
   - Es común subir 2 capturas de la MISMA factura (ej. parte superior de Google AI / Google One / Meta Ads con fecha y monto, y parte inferior desplazada con ID de transacción y tarjeta debitada).
   - Una captura parcial/inferior con ID de transacción, método de pago o detalles de facturación SÍ es un comprobante válido (`is_valid_invoice = true`), incluso si el monto total no aparece visible en esa captura (deja `total_amount = 0.0`).
   - Cuando se te entregue una lista de `facturas existentes del periodo`, compara cuidadosamente proveedor, fecha, monto, concepto, ID y tarjeta. Si el archivo corresponde a la MISMA factura (duplicado o continuación de pantalla), coloca su `file_id` exacto en `matches_existing_file_id` y explica brevemente en `match_reason`.
   - Solo deja `matches_existing_file_id` vacío cuando sea claramente una factura/cargo distinto (ej. distinto ID de factura, distinta fecha de cobro mensual, distinto servicio).
4. Clasificación por categoría (`suggested_category_key`):
   - `infraestructura_ia`: IA y cloud/tech (Google AI/Gemini/One/Cloud, OpenAI, Anthropic/Claude, hosting, VPS, DigitalOcean, dominios, APIs, servidores, software base).
   - `diseno_edicion`: diseño, video y creatividad (CapCut, Canva, Adobe, Figma, bancos de stock, audio/música).
   - `pautas_marketing`: publicidad pagada y marketing (Meta Ads, Facebook/Instagram Ads, Google Ads, TikTok Ads, herramientas de email/marketing).
   - `operaciones_otros`: gastos operativos generales, comisiones bancarias, trámites legales, suscripciones administrativas que no encajen en las demás.
   - `honorarios_profesionales`: pagos a personas, editores, diseñadores externos, contadores, abogados, asesores o freelancers.
   - `compra_equipos`: hardware y equipamiento físico (cámaras, micrófonos, luces, trípodes, computadoras, discos, cables).
   - Escribe en `category_reasoning` una frase muy corta (<=14 palabras) explicando tu elección.
"""


def _format_existing_invoices_context(existing_invoices: list[dict[str, Any]] | None) -> str:
    if not existing_invoices:
        return ""
    compact = [
        {
            "file_id": str(rec.get("file_id", "")),
            "file_name": str(rec.get("file_name", "")),
            "category_key": str(rec.get("category_key", "")),
            "vendor": str(rec.get("vendor", "")),
            "invoice_date": str(rec.get("invoice_date", "")),
            "total_amount": float(rec.get("total_amount", 0.0) or 0.0),
            "currency": str(rec.get("currency", "USD")),
            "invoice_number": str(rec.get("invoice_number", "")),
            "payment_method": str(rec.get("payment_method", "")),
            "concept": str(rec.get("concept", ""))[:100],
        }
        for rec in existing_invoices[:40]
        if isinstance(rec, dict) and rec.get("file_id")
    ]
    if not compact:
        return ""
    return (
        "\n=== FACTURAS EXISTENTES EN ESTE PERIODO (PARA DETECTAR DUPLICADOS O CAPTURAS COMPLEMENTARIAS) ===\n"
        f"{json.dumps(compact, ensure_ascii=False)}\n"
    )


def _normalize_suggested_category(raw_key: str) -> str:
    cleaned = (raw_key or "").strip().lower()
    if cleaned in CATEGORY_NAME_BY_KEY:
        return cleaned
    return ""


def _finalize_extracted_invoice(inv: ExtractedInvoice, default_currency: str) -> ExtractedInvoice:
    currency = (inv.currency or default_currency).strip().upper() or default_currency
    total_amount = round(max(0.0, float(inv.total_amount or 0.0)), 2)
    usd_equiv = round(max(0.0, float(inv.usd_equivalent or 0.0)), 2)
    if currency == "USD" and total_amount > 0 and usd_equiv == 0.0:
        usd_equiv = total_amount

    return ExtractedInvoice(
        is_valid_invoice=bool(inv.is_valid_invoice),
        vendor=inv.vendor.strip(),
        invoice_number=inv.invoice_number.strip(),
        invoice_date=inv.invoice_date.strip(),
        concept=inv.concept.strip(),
        responsible_person=inv.responsible_person.strip(),
        subtotal=round(max(0.0, float(inv.subtotal or 0.0)), 2),
        tax_amount=round(max(0.0, float(inv.tax_amount or 0.0)), 2),
        total_amount=total_amount,
        currency=currency,
        usd_equivalent=usd_equiv,
        payment_method=inv.payment_method.strip(),
        billing_type=inv.billing_type,
        confidence=inv.confidence,
        notes=inv.notes.strip(),
        suggested_category_key=_normalize_suggested_category(inv.suggested_category_key),
        category_reasoning=inv.category_reasoning.strip(),
        matches_existing_file_id=inv.matches_existing_file_id.strip(),
        match_reason=inv.match_reason.strip(),
    )

MONTHLY_REPORT_SYSTEM_INSTRUCTION = """Eres el Contralor Financiero de NELHEALTHCOACH LLC.
Redacta informes mensuales de gastos claros, breves, ejecutivos y 100% fieles a las cifras exactas calculadas.

Reglas obligatorias:
1. USA EXACTAMENTE los totales, subtotales y montos individuales entregados en el JSON de resumen calculado; NUNCA recalcules mal ni inventes cifras.
2. El documento `report_document_text` debe estar en **texto plano limpio** para Google Docs (SIN asteriscos `**`, SIN `#` de Markdown, SIN HTML, SIN `===`, SIN sintaxis LaTeX). Escribe los montos de forma simple (ej. `$19.99 USD`).
3. Prioriza la claridad y brevedad: evita párrafos largos o repetitivos.
4. Organiza `report_document_text` exactamente con estas secciones:
   - Encabezado: `INFORME MENSUAL DE GASTOS - NELHEALTHCOACH LLC (MM/YYYY)`
   - `RESUMEN EJECUTIVO` (Periodo:, Total General:, Total Facturas:, Comparación Mes Anterior: breve si hay datos previos)
   - Cada una de las 6 categorías (`01. Infraestructura e IA`, `02. Diseño y Edición`, `03. Pautas y Marketing`, `04. Operaciones y Otros`, `05. Honorarios Profesionales`, `06. Compra de Equipos`) con `Subtotal Categoría:` y el detalle de cada factura (`1) Proveedor:`, `Fecha:`, `Concepto:` en 1 línea corta, `Factura #:`, `Método de pago:`, `Tipo:`, `Monto:`, y `Observaciones:` en máximo 1 frase corta solo si aporta un dato útil; omite nombres de archivo largos o etiquetas redundantes como `Confianza: ALTA`).
   - `ANÁLISIS Y ALERTAS`: 3 a 4 viñetas cortas (1-2 líneas cada una), directas y fáciles de entender.
   - `RECOMENDACIONES`: 2 a 3 acciones concretas y breves (1-2 líneas cada una).
"""


RETROACTIVE_BOOTSTRAP_PERIOD = "2026/11"


def is_retroactive_bootstrap_period(period_key: str) -> bool:
    """Return True only for `2026/11`, which consolidates prior setup expenses (Gemini, equipment, etc.)."""
    return period_key.strip() == RETROACTIVE_BOOTSTRAP_PERIOD


def _period_scope_instruction(period_key: str) -> str:
    if is_retroactive_bootstrap_period(period_key):
        return (
            "REGLA ESPECIAL ÚNICA PARA 2026/11: Este periodo inicial consolida pagos de meses anteriores "
            "(como suscripciones históricas de Gemini / Google AI Pro desde mayo 2026, compras previas de "
            "equipos de grabación/iluminación/audio y gastos previos de arranque). Incluye y suma TODOS los "
            "cargos válidos del documento aunque tengan fecha anterior a noviembre 2026 (por ejemplo, si un "
            "estado de cuenta muestra 7 cargos de $19.99 entre mayo y noviembre 2026, usa total_amount=139.93) "
            "y detalla el rango cubierto en `concept` y `notes`."
        )
    return (
        f"REGLA ESTRICTA DE PERIODO MENSUAL ({period_key}): Registra ÚNICAMENTE gastos o cobros pertenecientes "
        f"al mes {period_key}. NO incluyas cargos de meses anteriores ni futuros; si un estado de cuenta "
        f"lista varios meses, extrae solo el monto correspondiente a {period_key} (o marca "
        "`is_valid_invoice = false` si toda la factura corresponde a otro mes)."
    )


def analyze_invoice_file(
    *,
    file_meta: dict[str, Any],
    category_name: str,
    period_key: str,
    temp_file_path: Path | None = None,
    extracted_text: str = "",
    existing_invoices: list[dict[str, Any]] | None = None,
    default_currency: str = "USD",
    api_key: str | None = None,
    model: str | None = None,
) -> ExtractedInvoice:
    """Analyze an invoice file (PDF, image, doc, sheet, text) using Gemini."""
    client, resolved_model = _resolve_client_and_model(api_key, model)
    file_name = str(file_meta.get("name", file_meta.get("id", "factura")))

    text_section = (
        f"\n=== TEXTO EXTRAÍDO DEL DOCUMENTO ===\n{extracted_text[:12000]}\n"
        if extracted_text.strip()
        else ""
    )
    existing_section = _format_existing_invoices_context(existing_invoices)
    prompt = (
        f"Periodo contable de carpeta: {period_key}\n"
        f"Categoría de Drive donde se subió: {category_name}\n"
        f"Nombre del archivo en Drive: {file_name}\n"
        f"Moneda base de referencia: {default_currency}\n"
        f"Regla de alcance temporal: {_period_scope_instruction(period_key)}\n"
        f"{existing_section}"
        f"{text_section}\n"
        "Analiza la factura/comprobante adjunto (y/o el texto extraído), verifica si corresponde a una "
        "factura ya existente (duplicado o segunda captura complementaria) y devuelve los campos financieros exactos."
    )

    uploaded_file: Any = None
    contents: Any = prompt
    try:
        if temp_file_path is not None and temp_file_path.is_file():
            try:
                uploaded_file = _upload_media_to_gemini(client, temp_file_path)
                contents = [uploaded_file, prompt]
            except Exception as upload_exc:
                if not extracted_text.strip():
                    raise GeminiAgentError(
                        f"No se pudo subir '{file_name}' a Gemini ni extraer texto: {upload_exc}"
                    ) from upload_exc
                logger.warning(
                    "Falló subida multimodal de '%s' (%s); continuando con texto extraído.",
                    file_name,
                    upload_exc,
                )

        response = client.models.generate_content(
            model=resolved_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=INVOICE_EXTRACTION_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ExtractedInvoice,
                temperature=0.1,
            ),
        )
    except GeminiAgentError:
        raise
    except Exception as exc:
        raise GeminiAgentError(
            f"Error analizando factura '{file_name}' con {resolved_model}: {exc}"
        ) from exc
    finally:
        if uploaded_file is not None:
            _delete_gemini_file_quietly(client, uploaded_file)

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, ExtractedInvoice):
        inv = parsed
    elif response.text:
        try:
            inv = ExtractedInvoice.model_validate_json(response.text)
        except Exception as exc:
            raise GeminiAgentError(
                f"Salida inválida de Gemini para '{file_name}': {exc}"
            ) from exc
    else:
        raise GeminiAgentError(f"Gemini devolvió respuesta vacía para '{file_name}'.")

    return _finalize_extracted_invoice(inv, default_currency)


def analyze_invoice_batch(
    *,
    items: list[dict[str, Any]],
    period_key: str,
    forced_category_name: str = "",
    caption_hint: str = "",
    existing_invoices: list[dict[str, Any]] | None = None,
    default_currency: str = "USD",
    api_key: str | None = None,
    model: str | None = None,
) -> BatchInvoiceExtraction:
    """Analyze 1+ uploaded invoice files together, grouping split screenshots of the same invoice.

    Each entry in `items` should contain:
        - `file_name`: str
        - `temp_file_path`: Path | None
        - `extracted_text`: str (optional)
    """
    if not items:
        return BatchInvoiceExtraction()

    client, resolved_model = _resolve_client_and_model(api_key, model)
    uploaded_handles: list[Any] = []
    contents: list[Any] = []

    try:
        file_descriptions: list[str] = []
        for idx, item in enumerate(items):
            fname = str(item.get("file_name", f"archivo_{idx}"))
            fpath: Path | None = item.get("temp_file_path")
            etext = str(item.get("extracted_text", "") or "").strip()

            contents.append(f"[ARCHIVO {idx}: {fname}]")
            attached_media = False
            if fpath is not None and fpath.is_file():
                try:
                    handle = _upload_media_to_gemini(client, fpath)
                    uploaded_handles.append(handle)
                    contents.append(handle)
                    attached_media = True
                except Exception as upload_exc:
                    if not etext:
                        raise GeminiAgentError(
                            f"No se pudo subir '{fname}' a Gemini ni extraer texto: {upload_exc}"
                        ) from upload_exc
                    logger.warning(
                        "Falló subida multimodal de '%s' en lote (%s); usando texto extraído.",
                        fname,
                        upload_exc,
                    )
            if etext:
                contents.append(f"Texto extraído de ARCHIVO {idx} ({fname}):\n{etext[:8000]}")
            file_descriptions.append(
                f"- Índice {idx}: {fname} ({'adjunto visual/PDF' if attached_media else 'texto'})"
            )

        existing_section = _format_existing_invoices_context(existing_invoices)
        cat_line = (
            f"Categoría indicada manualmente por el usuario: {forced_category_name}\n"
            if forced_category_name
            else "Categoría no indicada: detecta `suggested_category_key` y `category_reasoning` para cada factura.\n"
        )
        caption_line = f"Descripción/caption del usuario: {caption_hint}\n" if caption_hint.strip() else ""

        prompt = (
            f"Periodo contable de destino: {period_key}\n"
            f"Moneda base de referencia: {default_currency}\n"
            f"{cat_line}"
            f"{caption_line}"
            f"Regla de alcance temporal: {_period_scope_instruction(period_key)}\n"
            "Archivos recibidos en este lote:\n"
            + "\n".join(file_descriptions)
            + "\n"
            f"{existing_section}\n"
            "INSTRUCCIONES CRÍTICAS DE AGRUPACIÓN:\n"
            "1. Analiza TODOS los archivos en conjunto.\n"
            "2. Si dos o más archivos son capturas o páginas de la MISMA factura (por ejemplo, captura 0 con fecha/monto "
            "de Google AI y captura 1 desplazada abajo con ID y tarjeta debitada), AGRÚPALOS en UNA sola entrada de "
            "`invoices` poniendo ambos índices en `file_indices` (ej. `[0, 1]`) y combinando todos los campos "
            "(fecha, proveedor, concepto, total_amount SIN duplicar/sumar, invoice_number y payment_method).\n"
            "3. Si son facturas claramente distintas, crea entradas separadas en `invoices` con sus respectivos `file_indices`.\n"
            "4. Si algún archivo coincide con una factura ya listada en FACTURAS EXISTENTES, coloca su `file_id` en `matches_existing_file_id`.\n"
            "5. Todo archivo que NO sea factura/recibo/comprobante de gasto (ej. captura de métricas de TikTok, foto personal) "
            "va en `non_invoice_indices`."
        )
        contents.append(prompt)

        response = client.models.generate_content(
            model=resolved_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=INVOICE_EXTRACTION_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=BatchInvoiceExtraction,
                temperature=0.1,
            ),
        )
    except GeminiAgentError:
        raise
    except Exception as exc:
        raise GeminiAgentError(
            f"Error analizando lote de {len(items)} factura(s) con {resolved_model}: {exc}"
        ) from exc
    finally:
        for handle in uploaded_handles:
            _delete_gemini_file_quietly(client, handle)

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BatchInvoiceExtraction):
        batch_res = parsed
    elif response.text:
        try:
            batch_res = BatchInvoiceExtraction.model_validate_json(response.text)
        except Exception as exc:
            raise GeminiAgentError(
                f"Salida inválida de Gemini al agrupar facturas: {exc}"
            ) from exc
    else:
        raise GeminiAgentError("Gemini devolvió respuesta vacía al analizar lote de facturas.")

    valid_idx_range = set(range(len(items)))
    cleaned_invoices: list[GroupedInvoiceItem] = []
    for raw_item in batch_res.invoices:
        fin = _finalize_extracted_invoice(raw_item, default_currency)
        idxs = sorted({int(i) for i in (raw_item.file_indices or []) if int(i) in valid_idx_range})
        if not idxs and len(items) == 1:
            idxs = [0]
        if not fin.is_valid_invoice or not idxs:
            continue
        cleaned_invoices.append(
            GroupedInvoiceItem(
                **fin.model_dump(),
                file_indices=idxs,
            )
        )

    non_inv = sorted({int(i) for i in (batch_res.non_invoice_indices or []) if int(i) in valid_idx_range})
    return BatchInvoiceExtraction(
        invoices=cleaned_invoices,
        non_invoice_indices=non_inv,
    )


def compute_month_expense_summary(
    period_key: str,
    invoice_records: list[dict[str, Any]],
) -> MonthExpenseSummary:
    """Compute exact deterministic totals per category and overall in Python."""
    by_cat: dict[str, list[dict[str, Any]]] = {key: [] for key, _ in BILLING_CATEGORIES}
    for rec in invoice_records:
        key = str(rec.get("category_key", "operaciones_otros"))
        if key not in by_cat:
            key = "operaciones_otros"
        by_cat[key].append(rec)

    cat_totals_raw: dict[str, float] = {}
    grand_total_usd = 0.0
    non_usd_unconverted = 0

    for key, _ in BILLING_CATEGORIES:
        cat_sum = 0.0
        for rec in by_cat[key]:
            curr = str(rec.get("currency", "USD")).upper()
            total_amt = float(rec.get("total_amount", 0.0) or 0.0)
            usd_eq = float(rec.get("usd_equivalent", 0.0) or 0.0)
            if usd_eq > 0:
                cat_sum += usd_eq
            elif curr == "USD":
                cat_sum += total_amt
            elif total_amt > 0:
                non_usd_unconverted += 1
        cat_sum = round(cat_sum, 2)
        cat_totals_raw[key] = cat_sum
        grand_total_usd = round(grand_total_usd + cat_sum, 2)

    categories: list[CategoryExpenseTotals] = []
    for key, canonical_name in BILLING_CATEGORIES:
        items = by_cat[key]
        cat_usd = cat_totals_raw[key]
        share = round((cat_usd / grand_total_usd) * 100.0, 1) if grand_total_usd > 0 else 0.0
        by_curr: dict[str, float] = {}
        for rec in items:
            curr = str(rec.get("currency", "USD")).upper()
            amt = float(rec.get("total_amount", 0.0) or 0.0)
            by_curr[curr] = round(by_curr.get(curr, 0.0) + amt, 2)
        curr_summary = ", ".join(f"{amt:,.2f} {c}" for c, amt in sorted(by_curr.items())) or "0.00 USD"
        categories.append(
            CategoryExpenseTotals(
                key=key,
                name=canonical_name,
                invoice_count=len(items),
                total_usd=cat_usd,
                share_percent=share,
                currencies_summary=curr_summary,
                invoices=tuple(items),
            )
        )

    return MonthExpenseSummary(
        period_key=period_key,
        total_invoices=len(invoice_records),
        total_usd=grand_total_usd,
        non_usd_unconverted_count=non_usd_unconverted,
        categories=tuple(categories),
    )


def _build_deterministic_report_text(summary: MonthExpenseSummary) -> str:
    month_part, year_part = (
        (summary.period_key.split("/")[1], summary.period_key.split("/")[0])
        if "/" in summary.period_key
        else (summary.period_key, "")
    )
    lines = [
        f"INFORME MENSUAL DE GASTOS - NELHEALTHCOACH LLC ({month_part}/{year_part})",
        "",
        "RESUMEN EJECUTIVO",
        f"Periodo: {month_part}/{year_part}",
        f"Total General: ${summary.total_usd:,.2f} USD",
        f"Total Facturas: {summary.total_invoices}",
    ]
    if summary.non_usd_unconverted_count:
        lines.append(
            f"Observaciones: {summary.non_usd_unconverted_count} factura(s) en moneda distinta a USD sin conversión automática."
        )

    for cat in summary.categories:
        lines.extend(
            [
                "",
                cat.name,
                f"Subtotal Categoría: ${cat.total_usd:,.2f} USD ({cat.share_percent:.1f}% | {cat.invoice_count} factura(s))",
            ]
        )
        if not cat.invoices:
            lines.append("Sin facturas registradas en esta categoría.")
            continue
        for idx, inv in enumerate(cat.invoices, start=1):
            vendor = str(inv.get("vendor") or inv.get("file_name") or "Proveedor")
            curr = str(inv.get("currency", "USD")).upper()
            amt = float(inv.get("total_amount", 0.0) or 0.0)
            usd_eq = float(inv.get("usd_equivalent", 0.0) or 0.0)
            amt_txt = f"{amt:,.2f} {curr}"
            if curr != "USD" and usd_eq > 0:
                amt_txt += f" (≈ ${usd_eq:,.2f} USD)"
            lines.append(f"{idx}. {vendor} [{inv.get('file_name', '')}]")
            lines.append(f"Fecha: {inv.get('invoice_date') or 'N/D'}")
            lines.append(f"Proveedor: {vendor}")
            lines.append(f"Concepto: {inv.get('concept') or 'N/D'}")
            if inv.get("invoice_number"):
                lines.append(f"Factura #: {inv['invoice_number']}")
            if inv.get("payment_method"):
                lines.append(f"Método de pago: {inv['payment_method']}")
            lines.append(f"Tipo: {inv.get('billing_type') or 'OTRO'}")
            lines.append(f"Monto: {amt_txt}")
            if inv.get("notes"):
                lines.append(f"Observaciones: {inv['notes']}")

    return "\n".join(lines).strip() + "\n"


def generate_monthly_expense_report(
    *,
    summary: MonthExpenseSummary,
    previous_report_text: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> MonthlyExpenseReportResult:
    """Generate the executive monthly expense report in Spanish using Gemini."""
    month_part, year_part = (
        (summary.period_key.split("/")[1], summary.period_key.split("/")[0])
        if "/" in summary.period_key
        else (summary.period_key, "")
    )
    structured_payload = {
        "period_mm_yyyy": f"{month_part}/{year_part}",
        "total_invoices": summary.total_invoices,
        "total_usd": summary.total_usd,
        "non_usd_unconverted_count": summary.non_usd_unconverted_count,
        "categories": [
            {
                "name": c.name,
                "invoice_count": c.invoice_count,
                "subtotal_usd": c.total_usd,
                "share_percent": c.share_percent,
                "currencies_summary": c.currencies_summary,
                "invoices": [
                    {
                        "file_name": inv.get("file_name", ""),
                        "vendor": inv.get("vendor", ""),
                        "invoice_number": inv.get("invoice_number", ""),
                        "invoice_date": inv.get("invoice_date", ""),
                        "concept": inv.get("concept", ""),
                        "responsible_person": inv.get("responsible_person", ""),
                        "total_amount": inv.get("total_amount", 0.0),
                        "currency": inv.get("currency", "USD"),
                        "usd_equivalent": inv.get("usd_equivalent", 0.0),
                        "payment_method": inv.get("payment_method", ""),
                        "billing_type": inv.get("billing_type", "OTRO"),
                        "confidence": inv.get("confidence", "MEDIA"),
                        "notes": inv.get("notes", ""),
                    }
                    for inv in c.invoices
                ],
            }
            for c in summary.categories
        ],
    }

    prev_section = (
        f"\n=== INFORME DEL MES ANTERIOR (REFERENCIA COMPARATIVA) ===\n{previous_report_text[:6000]}\n"
        if previous_report_text and previous_report_text.strip()
        else "\n=== INFORME DEL MES ANTERIOR ===\nNo hay informe del mes anterior disponible.\n"
    )
    period_scope_note = (
        "NOTA DE PERIODO BASE (11/2026): Este mes consolida excepcionalmente pagos previos de arranque "
        "(historial de Gemini, equipos de grabación, etc.) además de los gastos propios de noviembre 2026.\n"
        if is_retroactive_bootstrap_period(summary.period_key)
        else f"NOTA DE PERIODO ESTRICTO ({month_part}/{year_part}): Este informe contempla únicamente gastos propios del mes.\n"
    )
    prompt = (
        f"Datos exactos calculados para {month_part}/{year_part}:\n"
        f"{period_scope_note}"
        f"{json.dumps(structured_payload, ensure_ascii=False, indent=2)}\n"
        f"{prev_section}\n"
        "Genera el informe mensual de gastos en texto plano limpio para Google Docs (`report_document_text`), "
        "un resumen ejecutivo corto para Telegram (`executive_summary`) y conclusiones clave (`insights`)."
    )

    try:
        client, resolved_model = _resolve_client_and_model(api_key, model)
        response = client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=MONTHLY_REPORT_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=MonthlyExpenseReportResult,
                temperature=0.25,
            ),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, MonthlyExpenseReportResult):
            res = parsed
        elif response.text:
            res = MonthlyExpenseReportResult.model_validate_json(response.text)
        else:
            raise GeminiAgentError("Respuesta vacía de Gemini al generar informe de gastos.")

        if res.report_document_text.strip():
            return MonthlyExpenseReportResult(
                executive_summary=res.executive_summary.strip(),
                report_document_text=res.report_document_text.strip() + "\n",
                insights=res.insights.strip(),
            )
    except Exception as exc:
        logger.warning(
            "Falló generación de informe de gastos con Gemini (%s); usando formato determinístico.",
            exc,
        )

    fallback_doc = _build_deterministic_report_text(summary)
    cat_lines = "\n".join(
        f"• {c.name}: ${c.total_usd:,.2f} USD ({c.invoice_count} factura(s))"
        for c in summary.categories
    )
    return MonthlyExpenseReportResult(
        executive_summary=(
            f"📊 Gastos {month_part}/{year_part}: ${summary.total_usd:,.2f} USD en {summary.total_invoices} factura(s).\n"
            f"{cat_lines}"
        ),
        report_document_text=fallback_doc,
        insights="Informe generado con cálculo determinístico exacto por categoría.",
    )
