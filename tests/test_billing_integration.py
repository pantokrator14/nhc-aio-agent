"""Integration tests for the absorbed billing & finance module inside nhc-aio-agent."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from apscheduler.schedulers.asyncio import AsyncIOScheduler

import billing_bot
import billing_gemini
import billing_service
import config
import drive_service
from telegram_bot import NelHealthCoachBot


def _make_settings(tmp: Path) -> config.Settings:
    sa = tmp / "sa.json"
    sa.write_text(json.dumps({"type": "service_account", "client_email": "sa@test.iam"}), encoding="utf-8")
    return config.Settings(
        gemini_api_key="gem-key",
        gemini_model="gemini-4-hydrogen",
        google_application_credentials=sa,
        drive_root_folder_id="root_nhc_1",
        telegram_bot_token="123:abc",
        telegram_admin_chat_id=9103106613,
        telegram_extra_admin_chat_ids=(659078466,),
        meta_access_token="meta-tok",
        ig_user_id="ig-123",
        base_dir=tmp,
        state_file_path=tmp / "state.json",
    )


def _make_bot(tmp: Path) -> tuple[NelHealthCoachBot, MagicMock]:
    settings = _make_settings(tmp)
    scheduler = MagicMock(spec=AsyncIOScheduler)
    scheduler.get_jobs.return_value = []
    bot_ctrl = NelHealthCoachBot(settings=settings, scheduler=scheduler)
    mock_tg_bot = MagicMock()
    counter = {"n": 0}

    async def _send_msg(**kwargs):
        counter["n"] += 1
        return SimpleNamespace(message_id=counter["n"])

    mock_tg_bot.send_message = AsyncMock(side_effect=_send_msg)
    mock_tg_bot.send_document = AsyncMock(return_value=SimpleNamespace(message_id=999))
    bot_ctrl.application = SimpleNamespace(bot=mock_tg_bot)
    return bot_ctrl, mock_tg_bot


class TestUnifiedDriveAndConfig(unittest.TestCase):
    def test_load_settings_parses_billing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa = tmp / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            env_file = tmp / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "GEMINI_API_KEY=gem-k",
                        f"GOOGLE_APPLICATION_CREDENTIALS={sa}",
                        "DRIVE_ROOT_FOLDER_ID=root_1",
                        "TELEGRAM_BOT_TOKEN=tok",
                        "TELEGRAM_ADMIN_CHAT_ID=123",
                        "META_ACCESS_TOKEN=meta",
                        "IG_USER_ID=ig1",
                        "BILLING_POLL_INTERVAL_MINUTES=7",
                        "DEFAULT_CURRENCY=eur",
                    ]
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                s = config.load_settings(env_file)
            self.assertEqual(s.billing_poll_interval_minutes, 7)
            self.assertEqual(s.default_currency, "EUR")

    def test_state_shape_preserves_invoices_and_monthly_reports_across_cm_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            billing_service.save_invoice_record(
                "inv_1",
                {"vendor": "OpenAI", "total_amount": 20.0, "year": "2026", "month": "12", "status": "ANALYZED"},
                state_path=state_path,
            )
            billing_service.save_monthly_report_record(
                "2026/12",
                {"doc_id": "doc_gastos_1", "total_usd": 20.0},
                state_path=state_path,
            )

            # Trigger a CM state write on the same state.json
            drive_service.mark_file_state("cm_vid_1", status="PENDING", state_path=state_path)

            loaded = drive_service.load_state(state_path)
            self.assertIn("inv_1", loaded["invoices"])
            self.assertIn("2026/12", loaded["monthly_reports"])
            self.assertIn("cm_vid_1", loaded["files"])

    def test_get_monthly_doc_metadata_and_guidelines_ignore_expense_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa = Path(tmpdir) / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            mock_drive = MagicMock()
            mock_drive.files.return_value.list.return_value.execute.return_value = {
                "files": [
                    {"id": "doc_exp", "name": "Informe de Gastos - 12/2026", "modifiedTime": "2026-12-15T10:00:00Z"},
                    {"id": "doc_pautas", "name": "Pautas", "modifiedTime": "2026-12-01T10:00:00Z"},
                ]
            }
            mock_drive.files.return_value.export.return_value.execute.return_value = b"Pautas oficiales"
            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive):
                meta = drive_service.get_monthly_doc_metadata("m12", credentials_path=sa)
                text = drive_service.get_monthly_guidelines("m12", credentials_path=sa)
            self.assertEqual(meta["id"], "doc_pautas")
            self.assertEqual(text, "Pautas oficiales")

    def test_ensure_month_billing_structure_creates_finanzas_and_4_categories(self) -> None:
        created_calls: list[tuple[str, str]] = []

        def _fake_create(_svc, parent_id: str, folder_name: str) -> str:
            created_calls.append((parent_id, folder_name))
            return f"id_{len(created_calls)}"

        with tempfile.TemporaryDirectory() as tmpdir:
            sa = Path(tmpdir) / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            mock_service = MagicMock()
            mock_service.files.return_value.get.return_value.execute.return_value = {
                "id": "root_nhc",
                "name": "NELHEALTHCOACH",
                "trashed": False,
            }
            with patch.object(billing_service, "_get_drive_client", return_value=mock_service), patch.object(
                billing_service, "_find_subfolder_id", return_value=None
            ), patch.object(
                billing_service, "_list_subfolders", return_value=[]
            ), patch.object(
                billing_service, "_create_subfolder", side_effect=_fake_create
            ), patch.object(
                billing_service, "ensure_month_structure", return_value={}
            ) as mock_cm_struct:
                struct = billing_service.ensure_month_billing_structure(
                    root_folder_id="root_nhc",
                    year_str="2027",
                    month_str="1",
                    credentials_path=sa,
                    create_if_missing=True,
                )

        assert struct is not None
        self.assertTrue(struct.created_month)
        self.assertTrue(struct.created_finance)
        self.assertEqual(struct.month_str, "01")
        mock_cm_struct.assert_called_once()
        self.assertEqual(
            [name for _, name in created_calls],
            [
                "2027",
                "01",
                "01. Finanzas",
                "01. Infraestructura e IA",
                "02. Diseño y Edición",
                "03. Pautas y Marketing",
                "04. Operaciones y Otros",
                "05. Honorarios Profesionales",
                "06. Compra de Equipos",
            ],
        )

    def test_numbered_monthly_subfolders_and_month_11_retroactive_rule(self) -> None:
        self.assertEqual(billing_service.match_category_key("05. Honorarios Profesionales"), "honorarios_profesionales")
        self.assertEqual(billing_service.match_category_key("Compra de Equipos"), "compra_equipos")
        self.assertTrue(billing_gemini.is_retroactive_bootstrap_period("2026/11"))
        self.assertFalse(billing_gemini.is_retroactive_bootstrap_period("2026/12"))
        self.assertFalse(billing_gemini.is_retroactive_bootstrap_period("2027/01"))

        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=billing_gemini.ExtractedInvoice(
                is_valid_invoice=True,
                vendor="Google One",
                total_amount=139.93,
                currency="USD",
                usd_equivalent=139.93,
            ),
            text="",
        )
        with patch.object(billing_gemini, "_resolve_client_and_model", return_value=(fake_client, "gemini-4-hydrogen")):
            billing_gemini.analyze_invoice_file(
                file_meta={"id": "g1", "name": "Actividad Google AI PRO.pdf"},
                category_name="01. Infraestructura e IA",
                period_key="2026/11",
                extracted_text="7 cargos de $19.99 de mayo a noviembre 2026",
            )
            prompt_nov = fake_client.models.generate_content.call_args.kwargs["contents"]
            self.assertIn("REGLA ESPECIAL ÚNICA PARA 2026/11", prompt_nov)

            billing_gemini.analyze_invoice_file(
                file_meta={"id": "g2", "name": "otra_factura.pdf"},
                category_name="06. Compra de Equipos",
                period_key="2026/12",
                extracted_text="Factura diciembre 2026",
            )
            prompt_dec = fake_client.models.generate_content.call_args.kwargs["contents"]
            self.assertIn("REGLA ESTRICTA DE PERIODO MENSUAL (2026/12)", prompt_dec)

    def test_ensure_current_month_folder_creates_numbered_folders_from_month_11_onwards(self) -> None:
        created: list[str] = []

        def _fake_create(_svc, _parent_id: str, name: str) -> str:
            created.append(name)
            return f"id_{len(created)}"

        with tempfile.TemporaryDirectory() as tmpdir:
            sa = Path(tmpdir) / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            mock_service = MagicMock()
            mock_service.files.return_value.get.return_value.execute.return_value = {
                "id": "root_nhc",
                "name": "NELHEALTHCOACH",
                "trashed": False,
            }
            mock_service.files.return_value.list.return_value.execute.return_value = {"files": []}
            with patch.object(drive_service, "_get_drive_client", return_value=mock_service), patch.object(
                billing_service, "_get_drive_client", return_value=mock_service
            ), patch.object(
                drive_service, "_find_subfolder_id", return_value=None
            ), patch.object(
                drive_service, "_create_subfolder", side_effect=_fake_create
            ), patch.object(
                billing_service, "_create_subfolder", side_effect=_fake_create
            ):
                res = drive_service.ensure_current_month_folder(
                    root_folder_id="root_nhc",
                    year_str="2026",
                    month_str="12",
                    credentials_path=sa,
                    create_if_missing=True,
                )
        self.assertTrue(res.created)
        self.assertEqual(
            created,
            [
                "2026",
                "12",
                "01. Finanzas",
                "01. Infraestructura e IA",
                "02. Diseño y Edición",
                "03. Pautas y Marketing",
                "04. Operaciones y Otros",
                "05. Honorarios Profesionales",
                "06. Compra de Equipos",
                "04. Estadísticas de Redes sociales",
                "02. Videos crudos",
                "03. Publicaciones",
            ],
        )

    def test_list_month_pending_invoices_and_expense_doc_in_finanzas(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            sa = Path(tmpdir) / "sa.json"
            sa.write_text("{}", encoding="utf-8")

            billing_service.save_invoice_record(
                "f1",
                {"status": "ANALYZED", "version_signature": "sig1", "year": "2026", "month": "12"},
                state_path=state_path,
            )
            struct = billing_service.BillingMonthStructure(
                year_str="2026",
                month_str="12",
                month_folder_id="m_12",
                finance_folder_id="fin_12",
                created_month=False,
                created_finance=False,
                created_categories=(),
                category_folders={
                    "infraestructura_ia": billing_service.CategoryFolderInfo(
                        key="infraestructura_ia",
                        canonical_name="01. Infraestructura e IA",
                        drive_name="01. Infraestructura e IA",
                        folder_id="cat_ia",
                    )
                },
            )
            sample = [
                {"id": "f1", "name": "a.pdf", "category_key": "infraestructura_ia", "category_name": "01. Infraestructura e IA", "version_signature": "sig1"},
                {"id": "f2", "name": "b.pdf", "category_key": "infraestructura_ia", "category_name": "01. Infraestructura e IA", "version_signature": "sig2"},
            ]
            with patch.object(billing_service, "list_category_invoices", return_value=sample):
                pending, total = billing_service.list_month_pending_invoices(struct, state_path=state_path)
            self.assertEqual(total, 2)
            self.assertEqual([f["id"] for f in pending], ["f2"])

            mock_drive = MagicMock()
            mock_drive.files.return_value.create.return_value.execute.return_value = {"id": "doc_1", "name": "Informe de Gastos - 12/2026"}
            mock_docs = MagicMock()
            mock_docs.documents.return_value.get.return_value.execute.return_value = {"body": {"content": [{"endIndex": 2}]}}
            mock_docs.documents.return_value.batchUpdate.return_value.execute.return_value = {}
            with patch.object(billing_service, "_get_drive_client", return_value=mock_drive), patch.object(
                billing_service, "_get_docs_client", return_value=mock_docs
            ), patch.object(billing_service, "_find_doc_in_folder", return_value=None):
                doc_id, created, _ = billing_service.create_or_update_monthly_expense_doc(
                    finance_folder_id="fin_12",
                    year_str="2026",
                    month_str="12",
                    report_text="=== INFORME MENSUAL DE GASTOS - NELHEALTHCOACH LLC (12/2026) ===\nTotal General: $20.00 USD\n",
                    credentials_path=sa,
                )
            self.assertEqual(doc_id, "doc_1")
            self.assertTrue(created)
            self.assertEqual(mock_drive.files.return_value.create.call_args.kwargs["body"]["parents"], ["fin_12"])


class TestBillingBotIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_process_billing_period_and_commands_and_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bot_ctrl, mock_tg_bot = _make_bot(tmp)
            bot_ctrl._get_reference_now = lambda: datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
            struct = billing_service.BillingMonthStructure(
                year_str="2026",
                month_str="12",
                month_folder_id="m_12",
                finance_folder_id="fin_12",
                created_month=False,
                created_finance=False,
                created_categories=(),
                category_folders={
                    "infraestructura_ia": billing_service.CategoryFolderInfo(
                        key="infraestructura_ia",
                        canonical_name="01. Infraestructura e IA",
                        drive_name="01. Infraestructura e IA",
                        folder_id="cat_ia",
                    )
                },
            )
            pending_files = [
                {
                    "id": "inv_do_1",
                    "name": "do_dec.pdf",
                    "mimeType": "application/pdf",
                    "category_key": "infraestructura_ia",
                    "category_name": "01. Infraestructura e IA",
                    "version_signature": "s1",
                    "webViewLink": "https://drive.google.com/file/d/inv_do_1/view",
                }
            ]
            extracted = billing_gemini.ExtractedInvoice(
                is_valid_invoice=True,
                vendor="DigitalOcean",
                invoice_number="DO-99",
                invoice_date="2026-12-01",
                concept="Droplet VPS",
                total_amount=24.0,
                currency="USD",
                usd_equivalent=24.0,
                billing_type="SUSCRIPCIÓN",
                confidence="ALTA",
            )
            report_res = billing_gemini.MonthlyExpenseReportResult(
                executive_summary="Total 12/2026: $24.00 USD",
                report_document_text="INFORME MENSUAL DE GASTOS - NELHEALTHCOACH LLC (12/2026)\n",
                insights="Gasto estable.",
            )

            with patch("billing_bot.ensure_month_billing_structure", return_value=struct), patch(
                "billing_bot.list_month_pending_invoices", return_value=(pending_files, 1)
            ), patch(
                "billing_bot.fetch_invoice_payload_for_ai", return_value=(None, "DigitalOcean $24.00")
            ), patch(
                "billing_bot.analyze_invoice_file", return_value=extracted
            ), patch(
                "billing_bot.collect_previous_month_expense_report", return_value=None
            ), patch(
                "billing_bot.generate_monthly_expense_report", return_value=report_res
            ), patch(
                "billing_bot.create_or_update_monthly_expense_doc",
                return_value=("doc_fin_12", True, "Informe de Gastos - 12/2026"),
            ) as mock_doc:
                res = await bot_ctrl.process_billing_period(year_str="2026", month_str="12")

            self.assertEqual(res["valid"], 1)
            # Mid-month Drive upload MUST NOT trigger monthly expense report generation
            mock_doc.assert_not_called()
            short_msg = mock_tg_bot.send_message.call_args.kwargs["text"]
            self.assertIn("Se agregó una nueva factura a la carpeta", short_msg)
            self.assertIn("01. Infraestructura e IA", short_msg)
            self.assertIn("$24.00 USD", short_msg)

            # Verify /gastos, /facturas, and /finanzas
            msg_gastos = MagicMock()
            msg_gastos.reply_text = AsyncMock()
            await bot_ctrl.cmd_gastos(
                SimpleNamespace(
                    effective_chat=SimpleNamespace(id=9103106613),
                    effective_user=SimpleNamespace(id=9103106613, full_name="Julio"),
                    effective_message=msg_gastos,
                ),
                SimpleNamespace(args=["12/2026"]),
            )
            self.assertIn("$24.00 USD", msg_gastos.reply_text.call_args.args[0])

            msg_facturas = MagicMock()
            msg_facturas.reply_text = AsyncMock()
            await bot_ctrl.cmd_facturas(
                SimpleNamespace(
                    effective_chat=SimpleNamespace(id=9103106613),
                    effective_user=SimpleNamespace(id=9103106613, full_name="Julio"),
                    effective_message=msg_facturas,
                ),
                SimpleNamespace(args=["12/2026"]),
            )
            self.assertIn("DigitalOcean", mock_tg_bot.send_message.call_args.kwargs["text"])

            # Verify inv_edit callback -> handle_admin_text updates amount & regenerates report
            query = MagicMock()
            query.data = "inv_edit:inv_do_1"
            query.answer = AsyncMock()
            query.message = MagicMock()
            query.message.reply_text = AsyncMock()
            await bot_ctrl.handle_callback(
                SimpleNamespace(
                    effective_chat=SimpleNamespace(id=9103106613),
                    effective_user=SimpleNamespace(id=9103106613, username="j_adamm28"),
                    callback_query=query,
                ),
                SimpleNamespace(),
            )
            self.assertEqual(bot_ctrl.awaiting_invoice_edit_by_chat.get(9103106613), "inv_do_1")

            msg_edit = MagicMock()
            msg_edit.text = "monto: 30.00"
            msg_edit.reply_text = AsyncMock()
            with patch.object(bot_ctrl, "generate_and_save_monthly_expense_report", new=AsyncMock()) as mock_regen:
                await bot_ctrl.handle_admin_text(
                    SimpleNamespace(
                        effective_chat=SimpleNamespace(id=9103106613),
                        effective_user=SimpleNamespace(id=9103106613, username="j_adamm28"),
                        effective_message=msg_edit,
                    ),
                    SimpleNamespace(),
                )
            mock_regen.assert_not_awaited()
            updated = billing_service.get_invoice_record("inv_do_1", bot_ctrl.settings.state_file_path)
            self.assertEqual(updated["total_amount"], 30.0)
            self.assertEqual(updated["status"], "CONFIRMED")

            # Verify /status shows both CM queue info and Finanzas summary
            bot_ctrl._get_reference_now = lambda: datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
            msg_status = MagicMock()
            msg_status.reply_text = AsyncMock()
            await bot_ctrl.cmd_status(
                SimpleNamespace(
                    effective_chat=SimpleNamespace(id=9103106613),
                    effective_user=SimpleNamespace(id=9103106613, full_name="Julio José Adam Martínez"),
                    effective_message=msg_status,
                ),
                SimpleNamespace(),
            )
            status_text = msg_status.reply_text.call_args.args[0]
            self.assertIn("Finanzas (12/2026):", status_text)
            self.assertIn("$30.00 USD", status_text)

    async def test_billing_report_eligibility_and_late_month_update(self) -> None:
        from billing_bot import is_billing_report_eligible

        mid_dec = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
        last_dec = datetime(2026, 12, 31, 21, 0, tzinfo=timezone.utc)
        early_jan = datetime(2027, 1, 2, 10, 0, tzinfo=timezone.utc)
        self.assertFalse(is_billing_report_eligible("2026", "12", mid_dec))
        self.assertTrue(is_billing_report_eligible("2026", "12", last_dec))
        self.assertTrue(is_billing_report_eligible("2026", "12", early_jan))
        self.assertTrue(is_billing_report_eligible("2026", "11", mid_dec))
        self.assertFalse(is_billing_report_eligible("2027", "01", mid_dec))

        # Past-month (or month-end) invoice SHOULD update the monthly report
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bot_ctrl, _mock_tg_bot = _make_bot(tmp)
            bot_ctrl._get_reference_now = lambda: last_dec
            struct = billing_service.BillingMonthStructure(
                year_str="2026",
                month_str="12",
                month_folder_id="m_12",
                finance_folder_id="fin_12",
                created_month=False,
                created_finance=False,
                created_categories=(),
                category_folders={
                    "infraestructura_ia": billing_service.CategoryFolderInfo(
                        key="infraestructura_ia",
                        canonical_name="01. Infraestructura e IA",
                        drive_name="01. Infraestructura e IA",
                        folder_id="cat_ia",
                    )
                },
            )
            pending_files = [
                {
                    "id": "inv_end_1",
                    "name": "do_end.pdf",
                    "mimeType": "application/pdf",
                    "category_key": "infraestructura_ia",
                    "category_name": "01. Infraestructura e IA",
                    "version_signature": "s1",
                }
            ]
            extracted = billing_gemini.ExtractedInvoice(
                is_valid_invoice=True,
                vendor="DigitalOcean",
                total_amount=24.0,
                currency="USD",
                usd_equivalent=24.0,
            )
            with patch("billing_bot.ensure_month_billing_structure", return_value=struct), patch(
                "billing_bot.list_month_pending_invoices", return_value=(pending_files, 1)
            ), patch(
                "billing_bot.fetch_invoice_payload_for_ai", return_value=(None, "DigitalOcean $24.00")
            ), patch(
                "billing_bot.analyze_invoice_file", return_value=extracted
            ), patch.object(
                bot_ctrl, "generate_and_save_monthly_expense_report", new=AsyncMock()
            ) as mock_gen:
                await bot_ctrl.process_billing_period(year_str="2026", month_str="12")
            mock_gen.assert_awaited_once()

    def test_parse_billing_period_args_and_manual_edits(self) -> None:
        ref = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
        self.assertEqual(billing_bot.parse_billing_period_args([], ref), ("2026", "12"))
        self.assertEqual(billing_bot.parse_billing_period_args(["anterior"], ref), ("2026", "11"))
        self.assertEqual(billing_bot.parse_billing_period_args(["2026/11"], ref), ("2026", "11"))

        updated, changes = billing_bot.apply_manual_invoice_edits(
            {"vendor": "Old", "total_amount": 10.0, "currency": "USD"},
            "monto: 45.50, proveedor: OpenAI",
        )
        self.assertEqual(updated["total_amount"], 45.5)
        self.assertEqual(updated["vendor"], "OpenAI")
        self.assertEqual(len(changes), 2)

    def test_resolve_category_from_text_and_exact_duplicates(self) -> None:
        self.assertEqual(
            billing_service.resolve_category_from_text("factura infraestructura"),
            ("infraestructura_ia", "01. Infraestructura e IA"),
        )
        self.assertEqual(
            billing_service.resolve_category_from_text("02. Diseño y Edición"),
            ("diseno_edicion", "02. Diseño y Edición"),
        )
        self.assertEqual(
            billing_service.resolve_category_from_text("compra de equipos"),
            ("compra_equipos", "06. Compra de Equipos"),
        )
        self.assertEqual(
            billing_service.resolve_category_from_text("pautas"),
            ("pautas_marketing", "03. Pautas y Marketing"),
        )
        self.assertEqual(
            billing_service.resolve_category_from_text("cat 5"),
            ("honorarios_profesionales", "05. Honorarios Profesionales"),
        )
        # Must NOT false-match substring 'ia' or brand names like 'Google AI'
        self.assertIsNone(billing_service.resolve_category_from_text("semana pasada"))
        self.assertIsNone(billing_service.resolve_category_from_text("guía del día"))
        self.assertIsNone(billing_service.resolve_category_from_text("otros comentarios"))
        self.assertIsNone(billing_service.resolve_category_from_text("factura google ai"))

        # Exact duplicate detection
        a = {
            "vendor": "Google AI",
            "invoice_date": "2026-12-05",
            "total_amount": 19.99,
            "currency": "USD",
            "invoice_number": "GPA.3311-2244",
        }
        b = {
            "vendor": "Google One",
            "invoice_date": "2026-12-05",
            "total_amount": 19.99,
            "currency": "USD",
            "invoice_number": "GPA.3311-2244",
        }
        c_diff_num = {
            "vendor": "Google AI",
            "invoice_date": "2026-12-05",
            "total_amount": 19.99,
            "currency": "USD",
            "invoice_number": "GPA.9999-8888",
        }
        self.assertTrue(billing_service.invoices_are_exact_duplicates(a, b))
        self.assertFalse(billing_service.invoices_are_exact_duplicates(a, c_diff_num))

    def test_merge_split_google_ai_screenshots_and_skip_tombstone(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            shot1 = {
                "file_id": "gai_1",
                "file_name": "google_ai_top.jpg",
                "web_view_link": "https://drive.google.com/file/d/gai_1/view",
                "version_signature": "sig1",
                "year": "2026",
                "month": "12",
                "category_key": "infraestructura_ia",
                "category_name": "01. Infraestructura e IA",
                "status": "ANALYZED",
                "vendor": "Google AI",
                "invoice_date": "2026-12-05",
                "concept": "Suscripción Google AI Pro",
                "total_amount": 19.99,
                "currency": "USD",
                "usd_equivalent": 19.99,
                "invoice_number": "",
                "payment_method": "",
                "confidence": "MEDIA",
                "telegram_messages": {"9103106613": 555},
            }
            shot2_meta = {
                "id": "gai_2",
                "name": "google_ai_bottom.jpg",
                "webViewLink": "https://drive.google.com/file/d/gai_2/view",
                "version_signature": "sig2",
            }
            shot2 = {
                "vendor": "Google AI",
                "invoice_date": "",
                "total_amount": 0.0,
                "currency": "USD",
                "invoice_number": "GPA.3311-2244-5566",
                "payment_method": "Visa •••• 4242",
                "confidence": "MEDIA",
            }
            billing_service.save_invoice_record("gai_1", shot1, state_path=state_path)
            merged = billing_service.link_merged_invoice(
                "gai_1",
                shot2_meta,
                shot2,
                merge_reason="Segunda captura de Google AI con ID y tarjeta.",
                state_path=state_path,
            )
            assert merged is not None
            self.assertEqual(merged["total_amount"], 19.99)
            self.assertEqual(merged["invoice_date"], "2026-12-05")
            self.assertEqual(merged["invoice_number"], "GPA.3311-2244-5566")
            self.assertEqual(merged["payment_method"], "Visa •••• 4242")
            self.assertEqual(merged["confidence"], "ALTA")
            self.assertEqual(len(merged["additional_files"]), 1)
            self.assertEqual(merged["additional_files"][0]["file_id"], "gai_2")

            # Active month list returns ONLY ONE invoice (not double-counted!)
            active = billing_service.get_month_invoices("2026", "12", state_path=state_path)
            self.assertEqual(len(active), 1)
            summary = billing_gemini.compute_month_expense_summary("2026/12", active)
            self.assertEqual(summary.total_usd, 19.99)
            self.assertEqual(summary.total_invoices, 1)

            # Tombstone is skipped by Drive scan
            struct = billing_service.BillingMonthStructure(
                year_str="2026",
                month_str="12",
                month_folder_id="m_12",
                finance_folder_id="fin_12",
                created_month=False,
                created_finance=False,
                created_categories=(),
                category_folders={
                    "infraestructura_ia": billing_service.CategoryFolderInfo(
                        key="infraestructura_ia",
                        canonical_name="01. Infraestructura e IA",
                        drive_name="01. Infraestructura e IA",
                        folder_id="cat_ia",
                    )
                },
            )
            drive_files = [
                {"id": "gai_1", "name": "google_ai_top.jpg", "category_key": "infraestructura_ia", "category_name": "01. Infraestructura e IA", "version_signature": "sig1"},
                {"id": "gai_2", "name": "google_ai_bottom.jpg", "category_key": "infraestructura_ia", "category_name": "01. Infraestructura e IA", "version_signature": "sig2"},
            ]
            with patch.object(billing_service, "list_category_invoices", return_value=drive_files):
                pending, total = billing_service.list_month_pending_invoices(struct, state_path=state_path)
            self.assertEqual(total, 2)
            self.assertEqual(pending, [])

            # follow_merged resolves secondary ID to primary
            resolved = billing_service.get_invoice_record("gai_2", state_path=state_path, follow_merged=True)
            assert resolved is not None
            self.assertEqual(resolved["file_id"], "gai_1")

    def test_reconcile_exact_duplicate_invoices_merges_existing_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            billing_service.save_invoice_record(
                "d1",
                {
                    "file_name": "p1.jpg",
                    "year": "2026",
                    "month": "12",
                    "category_key": "infraestructura_ia",
                    "category_name": "01. Infraestructura e IA",
                    "status": "ANALYZED",
                    "vendor": "Google AI",
                    "invoice_date": "2026-12-05",
                    "total_amount": 19.99,
                    "currency": "USD",
                    "invoice_number": "",
                },
                state_path=state_path,
            )
            billing_service.save_invoice_record(
                "d2",
                {
                    "file_name": "p2.jpg",
                    "year": "2026",
                    "month": "12",
                    "category_key": "infraestructura_ia",
                    "category_name": "01. Infraestructura e IA",
                    "status": "ANALYZED",
                    "vendor": "Google AI",
                    "invoice_date": "2026-12-05",
                    "total_amount": 19.99,
                    "currency": "USD",
                    "invoice_number": "GPA.1111-2222",
                    "payment_method": "Visa •••• 4242",
                },
                state_path=state_path,
            )
            pairs = billing_service.reconcile_exact_duplicate_invoices("2026", "12", state_path=state_path)
            self.assertEqual(pairs, [("d1", "d2")])
            active = billing_service.get_month_invoices("2026", "12", state_path=state_path)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["total_amount"], 19.99)
            self.assertEqual(active[0]["invoice_number"], "GPA.1111-2222")

    async def test_telegram_invoice_album_groups_screenshots_auto_categorizes_and_moves(self) -> None:
        import asyncio

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bot_ctrl, mock_tg_bot = _make_bot(tmp)
            bot_ctrl.capture_batch_delay_seconds = 0.02
            bot_ctrl._get_reference_now = lambda: datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)

            struct = billing_service.BillingMonthStructure(
                year_str="2026",
                month_str="12",
                month_folder_id="m_12",
                finance_folder_id="fin_12",
                created_month=False,
                created_finance=False,
                created_categories=(),
                category_folders={
                    key: billing_service.CategoryFolderInfo(
                        key=key,
                        canonical_name=name,
                        drive_name=name,
                        folder_id=f"folder_{key}",
                    )
                    for key, name in billing_service.BILLING_CATEGORIES
                },
            )

            async def _fake_get_file(fid: str):
                f = MagicMock()
                f.download_as_bytearray = AsyncMock(return_value=bytearray(f"img-{fid}".encode()))
                return f

            mock_tg_bot.get_file = AsyncMock(side_effect=_fake_get_file)
            mock_tg_bot.edit_message_text = AsyncMock()
            status_msg = MagicMock()
            status_msg.message_id = 777
            status_msg.edit_text = AsyncMock()

            def _make_photo_upd(fid: str, caption: str = "", mg_id: str = "alb_gai"):
                msg = MagicMock()
                msg.photo = [SimpleNamespace(file_id=fid)]
                msg.document = None
                msg.caption = caption
                msg.media_group_id = mg_id
                msg.reply_text = AsyncMock(return_value=status_msg)
                return SimpleNamespace(
                    effective_chat=SimpleNamespace(id=9103106613),
                    effective_user=SimpleNamespace(id=9103106613, username="j_adamm28"),
                    effective_message=msg,
                ), msg

            ctx = SimpleNamespace(bot=mock_tg_bot)
            # Caption says only "factura" (no category) so AI detects category + reasoning!
            upd1, msg1 = _make_photo_upd("shot_top", caption="factura google ai")
            upd2, msg2 = _make_photo_upd("shot_bot", caption="")

            batch_result = billing_gemini.BatchInvoiceExtraction(
                invoices=[
                    billing_gemini.GroupedInvoiceItem(
                        is_valid_invoice=True,
                        vendor="Google AI",
                        invoice_date="2026-12-05",
                        concept="Google AI Pro",
                        total_amount=19.99,
                        currency="USD",
                        usd_equivalent=19.99,
                        invoice_number="GPA.3311-2244",
                        payment_method="Visa •••• 4242",
                        billing_type="SUSCRIPCIÓN",
                        confidence="ALTA",
                        suggested_category_key="infraestructura_ia",
                        category_reasoning="Suscripción de IA de Google.",
                        file_indices=[0, 1],
                    )
                ],
                non_invoice_indices=[],
            )
            upload_counter = {"n": 0}

            def _fake_upload(_local, parent_id, fname, _mime, _creds):
                upload_counter["n"] += 1
                fid = f"drive_gai_{upload_counter['n']}_12345678901234567890123"
                return {
                    "id": fid,
                    "name": fname,
                    "mimeType": "image/jpeg",
                    "size": "1024",
                    "parent_id": parent_id,
                }

            with patch("billing_bot.ensure_month_billing_structure", return_value=struct), patch(
                "billing_bot.analyze_invoice_batch", return_value=batch_result
            ) as mock_batch_ai, patch(
                "billing_bot.upload_file_to_drive", side_effect=_fake_upload
            ) as mock_upload, patch.object(
                bot_ctrl, "generate_and_save_monthly_expense_report", new=AsyncMock()
            ) as mock_batch_report:
                await bot_ctrl.handle_admin_media_capture(upd1, ctx)
                await bot_ctrl.handle_admin_media_capture(upd2, ctx)
                self.assertEqual(msg1.reply_text.await_count, 1)
                self.assertEqual(msg2.reply_text.await_count, 0)
                batch = bot_ctrl._get_invoice_batches().get(9103106613)
                if batch is not None and batch.flush_task is not None:
                    await batch.flush_task

            # Single Gemini call analyzing BOTH screenshots together!
            self.assertEqual(mock_batch_ai.call_count, 1)
            self.assertEqual(len(mock_batch_ai.call_args.kwargs["items"]), 2)
            # Mid-month Telegram upload MUST NOT generate/update the monthly report
            mock_batch_report.assert_not_awaited()
            # Both files uploaded to AI-detected folder `folder_infraestructura_ia`
            self.assertEqual(mock_upload.call_count, 2)
            self.assertEqual(mock_upload.call_args_list[0].args[1], "folder_infraestructura_ia")
            self.assertEqual(mock_upload.call_args_list[1].args[1], "folder_infraestructura_ia")
            # State holds ONLY 1 consolidated invoice worth $19.99
            active = billing_service.get_month_invoices("2026", "12", state_path=bot_ctrl.settings.state_file_path)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["total_amount"], 19.99)
            self.assertEqual(active[0]["invoice_number"], "GPA.3311-2244")
            self.assertEqual(active[0]["payment_method"], "Visa •••• 4242")
            self.assertEqual(len(active[0]["additional_files"]), 1)
            # Status message was edited IN PLACE with the short confirmation message!
            self.assertEqual(mock_tg_bot.send_message.await_count, 0)
            final_html = status_msg.edit_text.call_args_list[-1].args[0]
            self.assertIn("Se agregó una nueva factura a la carpeta", final_html)
            self.assertIn("01. Infraestructura e IA", final_html)
            self.assertIn("$19.99 USD", final_html)
            self.assertIn("2 capturas", final_html)
            self.assertIn("(IA)", final_html)

            # Verify category picker callback_data lengths stay <= 64 bytes even with long Drive IDs
            primary_id = active[0]["file_id"]
            picker = bot_ctrl._build_category_picker_keyboard(primary_id, "infraestructura_ia")
            for row in picker.inline_keyboard:
                for btn in row:
                    self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)

            # Open category picker in place
            query_menu = MagicMock()
            query_menu.data = f"inv_catmenu:{primary_id}"
            query_menu.answer = AsyncMock()
            query_menu.edit_message_reply_markup = AsyncMock()
            await bot_ctrl.handle_callback(
                SimpleNamespace(
                    effective_chat=SimpleNamespace(id=9103106613),
                    effective_user=SimpleNamespace(id=9103106613, username="j_adamm28"),
                    callback_query=query_menu,
                ),
                SimpleNamespace(),
            )
            query_menu.edit_message_reply_markup.assert_awaited_once()

            # Select category index 5 (`compra_equipos`) -> moves BOTH files in Drive & edits card in place!
            query_set = MagicMock()
            query_set.data = f"inv_setcat:5|{primary_id}"
            query_set.answer = AsyncMock()
            query_set.edit_message_text = AsyncMock()
            with patch(
                "billing_service.ensure_month_billing_structure", return_value=struct
            ), patch(
                "billing_service.move_drive_file_to_folder", return_value={}
            ) as mock_move, patch.object(
                bot_ctrl, "generate_and_save_monthly_expense_report", new=AsyncMock()
            ):
                await bot_ctrl.handle_callback(
                    SimpleNamespace(
                        effective_chat=SimpleNamespace(id=9103106613),
                        effective_user=SimpleNamespace(id=9103106613, username="j_adamm28"),
                        callback_query=query_set,
                    ),
                    SimpleNamespace(),
                )
            self.assertEqual(mock_move.call_count, 2)
            self.assertEqual(mock_move.call_args_list[0].args[1], "folder_compra_equipos")
            self.assertEqual(mock_move.call_args_list[1].args[1], "folder_compra_equipos")
            updated = billing_service.get_invoice_record(primary_id, bot_ctrl.settings.state_file_path)
            self.assertEqual(updated["category_key"], "compra_equipos")
            self.assertIn("06. Compra de Equipos", query_set.edit_message_text.call_args.kwargs["text"])

    async def test_telegram_invoice_caption_category_forces_folder_without_ai_override(self) -> None:
        import asyncio

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bot_ctrl, mock_tg_bot = _make_bot(tmp)
            bot_ctrl.capture_batch_delay_seconds = 0.02
            bot_ctrl._get_reference_now = lambda: datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
            struct = billing_service.BillingMonthStructure(
                year_str="2026",
                month_str="12",
                month_folder_id="m_12",
                finance_folder_id="fin_12",
                created_month=False,
                created_finance=False,
                created_categories=(),
                category_folders={
                    key: billing_service.CategoryFolderInfo(
                        key=key,
                        canonical_name=name,
                        drive_name=name,
                        folder_id=f"folder_{key}",
                    )
                    for key, name in billing_service.BILLING_CATEGORIES
                },
            )
            f_mock = MagicMock()
            f_mock.download_as_bytearray = AsyncMock(return_value=bytearray(b"%PDF-1.4"))
            mock_tg_bot.get_file = AsyncMock(return_value=f_mock)
            status_msg = MagicMock()
            status_msg.message_id = 888
            status_msg.edit_text = AsyncMock()
            msg = MagicMock()
            msg.document = SimpleNamespace(
                file_id="pdf_1",
                file_name="recibo.pdf",
                mime_type="application/pdf",
                file_unique_id="u1",
            )
            msg.caption = "Diseño y Edición"
            msg.media_group_id = None
            msg.reply_text = AsyncMock(return_value=status_msg)

            batch_result = billing_gemini.BatchInvoiceExtraction(
                invoices=[
                    billing_gemini.GroupedInvoiceItem(
                        is_valid_invoice=True,
                        vendor="Canva",
                        invoice_date="2026-12-10",
                        concept="Canva Pro",
                        total_amount=14.99,
                        currency="USD",
                        usd_equivalent=14.99,
                        suggested_category_key="operaciones_otros",
                        file_indices=[0],
                    )
                ]
            )
            with patch("billing_bot.ensure_month_billing_structure", return_value=struct), patch(
                "billing_bot.analyze_invoice_batch", return_value=batch_result
            ), patch(
                "billing_bot.upload_file_to_drive",
                return_value={"id": "drv_pdf_1", "name": "recibo.pdf"},
            ) as mock_upload, patch(
                "billing_bot._extract_pdf_text", return_value="Canva Pro $14.99"
            ), patch.object(
                bot_ctrl, "generate_and_save_monthly_expense_report", new=AsyncMock()
            ):
                await bot_ctrl.handle_admin_invoice_document(
                    SimpleNamespace(
                        effective_chat=SimpleNamespace(id=9103106613),
                        effective_user=SimpleNamespace(id=9103106613, username="j_adamm28"),
                        effective_message=msg,
                    ),
                    SimpleNamespace(bot=mock_tg_bot),
                )
                batch = bot_ctrl._get_invoice_batches().get(9103106613)
                if batch is not None and batch.flush_task is not None:
                    await batch.flush_task

            # User caption overrode AI suggestion!
            self.assertEqual(mock_upload.call_args.args[1], "folder_diseno_edicion")
            rec = billing_service.get_invoice_record("drv_pdf_1", bot_ctrl.settings.state_file_path)
            self.assertEqual(rec["category_key"], "diseno_edicion")
            self.assertEqual(rec["category_source"], "MANUAL")

    async def test_drive_scan_merges_second_screenshot_and_edits_existing_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bot_ctrl, mock_tg_bot = _make_bot(tmp)
            mock_tg_bot.edit_message_text = AsyncMock()
            billing_service.save_invoice_record(
                "gai_top",
                {
                    "file_id": "gai_top",
                    "file_name": "google_ai_1.jpg",
                    "year": "2026",
                    "month": "12",
                    "category_key": "infraestructura_ia",
                    "category_name": "01. Infraestructura e IA",
                    "status": "ANALYZED",
                    "vendor": "Google AI",
                    "invoice_date": "2026-12-05",
                    "total_amount": 19.99,
                    "currency": "USD",
                    "usd_equivalent": 19.99,
                    "telegram_messages": {"9103106613": 321},
                },
                state_path=bot_ctrl.settings.state_file_path,
            )
            struct = billing_service.BillingMonthStructure(
                year_str="2026",
                month_str="12",
                month_folder_id="m_12",
                finance_folder_id="fin_12",
                created_month=False,
                created_finance=False,
                created_categories=(),
                category_folders={
                    "infraestructura_ia": billing_service.CategoryFolderInfo(
                        key="infraestructura_ia",
                        canonical_name="01. Infraestructura e IA",
                        drive_name="01. Infraestructura e IA",
                        folder_id="cat_ia",
                    )
                },
            )
            pending = [
                {
                    "id": "gai_bot",
                    "name": "google_ai_2.jpg",
                    "mimeType": "image/jpeg",
                    "category_key": "infraestructura_ia",
                    "category_name": "01. Infraestructura e IA",
                    "version_signature": "s2",
                    "webViewLink": "https://drive.google.com/file/d/gai_bot/view",
                }
            ]
            extracted_bot = billing_gemini.ExtractedInvoice(
                is_valid_invoice=True,
                vendor="Google AI",
                invoice_number="GPA.5555-6666",
                payment_method="Visa •••• 1234",
                total_amount=0.0,
                currency="USD",
                matches_existing_file_id="gai_top",
                match_reason="Parte inferior de la misma factura.",
            )
            with patch("billing_bot.ensure_month_billing_structure", return_value=struct), patch(
                "billing_bot.list_month_pending_invoices", return_value=(pending, 2)
            ), patch(
                "billing_bot.fetch_invoice_payload_for_ai", return_value=(None, "")
            ), patch(
                "billing_bot.analyze_invoice_file", return_value=extracted_bot
            ), patch.object(
                bot_ctrl, "generate_and_save_monthly_expense_report", new=AsyncMock()
            ):
                res = await bot_ctrl.process_billing_period(year_str="2026", month_str="12")

            self.assertEqual(res["valid"], 0)
            self.assertEqual(res["merged"], 1)
            # Existing Telegram card was edited in place instead of spamming a new one
            mock_tg_bot.edit_message_text.assert_awaited_once()
            self.assertEqual(mock_tg_bot.send_message.await_count, 0)
            edited_text = mock_tg_bot.edit_message_text.call_args.kwargs["text"]
            self.assertIn("GPA.5555-6666", edited_text)
            self.assertIn("Visa •••• 1234", edited_text)
            self.assertIn("19.99 USD", edited_text)


if __name__ == "__main__":
    unittest.main()
