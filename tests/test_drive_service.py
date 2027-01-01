"""Strict unit and workflow tests for Google Drive auth, Doc creation/fallback, and metrics reporting."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import httplib2
from googleapiclient.errors import HttpError

import drive_service


def _make_http_error(status: int, reason: str, message: str) -> HttpError:
    resp = httplib2.Response({"status": str(status)})
    payload = json.dumps(
        {
            "error": {
                "code": status,
                "message": message,
                "errors": [
                    {
                        "message": message,
                        "domain": "usageLimits" if status == 403 else "global",
                        "reason": reason,
                    }
                ],
            }
        }
    ).encode("utf-8")
    return HttpError(resp=resp, content=payload)


def _write_sa_json(directory: Path, name: str = "sa.json") -> Path:
    path = directory / name
    path.write_text(
        json.dumps(
            {
                "type": "service_account",
                "project_id": "test-proj",
                "private_key_id": "key1",
                "private_key": "-----BEGIN PRIVATE KEY-----\nMIIBVQIBADANBgkqhkiG9w0BAQEFAASCAT8wggE7AgEAAkEA\n-----END PRIVATE KEY-----\n",
                "client_email": "nhc-rrss-agent@test-proj.iam.gserviceaccount.com",
                "client_id": "1234567890",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_oauth_json(directory: Path, name: str = "oauth.json") -> Path:
    path = directory / name
    path.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "client-id.apps.googleusercontent.com",
                "client_secret": "client-secret",
                "refresh_token": "1//refresh-token",
            }
        ),
        encoding="utf-8",
    )
    return path


class TestDriveCredentialsAndQuota(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.sa_path = _write_sa_json(self.tmp)
        self.oauth_path = _write_oauth_json(self.tmp)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_load_google_credentials_default_service_account(self) -> None:
        env = {"GOOGLE_OAUTH_CREDENTIALS": "", "GOOGLE_DRIVE_IMPERSONATE_EMAIL": ""}
        with patch.dict(os.environ, env, clear=False), patch.object(
            drive_service.service_account.Credentials,
            "from_service_account_file",
            return_value="sa_creds",
        ) as mock_sa:
            creds = drive_service._load_google_credentials(
                drive_service.DRIVE_SCOPES, self.sa_path
            )
            self.assertEqual(creds, "sa_creds")
            mock_sa.assert_called_once_with(
                str(self.sa_path.resolve()),
                scopes=drive_service.DRIVE_SCOPES,
            )

    def test_load_google_credentials_with_impersonation(self) -> None:
        env = {
            "GOOGLE_OAUTH_CREDENTIALS": "",
            "GOOGLE_DRIVE_IMPERSONATE_EMAIL": "ceo@nelhealthcoach.com",
        }
        with patch.dict(os.environ, env, clear=False), patch.object(
            drive_service.service_account.Credentials,
            "from_service_account_file",
            return_value="dwd_creds",
        ) as mock_sa:
            creds = drive_service._load_google_credentials(
                drive_service.DOCS_SCOPES, self.sa_path
            )
            self.assertEqual(creds, "dwd_creds")
            mock_sa.assert_called_once_with(
                str(self.sa_path.resolve()),
                scopes=drive_service.DOCS_SCOPES,
                subject="ceo@nelhealthcoach.com",
            )

    def test_load_google_credentials_prefers_oauth_env_over_sa_path(self) -> None:
        env = {
            "GOOGLE_OAUTH_CREDENTIALS": str(self.oauth_path),
            "GOOGLE_DRIVE_IMPERSONATE_EMAIL": "ceo@nelhealthcoach.com",
        }
        with patch.dict(os.environ, env, clear=False), patch.object(
            drive_service.oauth2_credentials.Credentials,
            "from_authorized_user_file",
            return_value="oauth_creds",
        ) as mock_oauth:
            creds = drive_service._load_google_credentials(
                drive_service.DRIVE_SCOPES, self.sa_path
            )
            self.assertEqual(creds, "oauth_creds")
            mock_oauth.assert_called_once_with(
                str(self.oauth_path.resolve()),
                scopes=drive_service.DRIVE_SCOPES,
            )

    def test_load_google_credentials_direct_authorized_user_file(self) -> None:
        env = {"GOOGLE_OAUTH_CREDENTIALS": "", "GOOGLE_DRIVE_IMPERSONATE_EMAIL": ""}
        with patch.dict(os.environ, env, clear=False), patch.object(
            drive_service.oauth2_credentials.Credentials,
            "from_authorized_user_file",
            return_value="direct_oauth_creds",
        ) as mock_oauth:
            creds = drive_service._load_google_credentials(
                drive_service.DRIVE_SCOPES, self.oauth_path
            )
            self.assertEqual(creds, "direct_oauth_creds")
            mock_oauth.assert_called_once_with(
                str(self.oauth_path.resolve()),
                scopes=drive_service.DRIVE_SCOPES,
            )

    def test_create_or_update_google_doc_raises_storage_quota_error(self) -> None:
        mock_service = MagicMock()
        mock_service.files().list().execute.return_value = {"files": []}
        quota_exc = _make_http_error(
            403,
            "storageQuotaExceeded",
            "Service Accounts do not have storage quota. Leverage shared drives, or use OAuth delegation instead.",
        )
        mock_service.files().create().execute.side_effect = quota_exc

        with patch.object(drive_service, "_get_drive_client", return_value=mock_service):
            with self.assertRaises(drive_service.DriveStorageQuotaError) as ctx:
                drive_service.create_or_update_google_doc(
                    folder_id="18__8pcfrbQDTSldqYTAX6MSjoosRy4aT",
                    doc_title="Informe Semanal de métricas semana 3 (del 16/11 al 22/11)",
                    plain_text_content="Resumen\nTodo bien",
                    credentials_path=self.sa_path,
                )

        msg = str(ctx.exception)
        self.assertIsInstance(ctx.exception, drive_service.DriveServiceError)
        self.assertIn("storageQuotaExceeded", msg)
        self.assertIn("Unidad Compartida", msg)
        self.assertIn("GOOGLE_DRIVE_IMPERSONATE_EMAIL", msg)
        self.assertIn("GOOGLE_OAUTH_CREDENTIALS", msg)
        self.assertIn("Informe Semanal de métricas semana 3", msg)

    def test_create_monthly_guidelines_doc_raises_storage_quota_error(self) -> None:
        mock_service = MagicMock()
        quota_exc = _make_http_error(
            403,
            "storageQuotaExceeded",
            "Service Accounts do not have storage quota.",
        )
        mock_service.files().create().execute.side_effect = quota_exc

        with patch.object(drive_service, "_get_drive_client", return_value=mock_service):
            with self.assertRaises(drive_service.DriveStorageQuotaError):
                drive_service.create_monthly_guidelines_doc(
                    month_folder_id="month_folder_1",
                    plain_text_content="PAUTAS\n",
                    doc_title="Pautas",
                    credentials_path=self.sa_path,
                )

    def test_create_or_update_google_doc_creates_with_supports_all_drives(self) -> None:
        mock_service = MagicMock()
        mock_service.files().list().execute.return_value = {"files": []}
        mock_service.files().create().execute.return_value = {
            "id": "new_doc_123",
            "name": "Informe Semanal",
        }

        with patch.object(drive_service, "_get_drive_client", return_value=mock_service):
            doc_id, created = drive_service.create_or_update_google_doc(
                folder_id="week_folder_9",
                doc_title="Informe Semanal",
                plain_text_content="Resumen\nContenido",
                bold_prefixes=("Resumen",),
                credentials_path=self.sa_path,
            )

        self.assertEqual(doc_id, "new_doc_123")
        self.assertTrue(created)
        create_kwargs = mock_service.files().create.call_args.kwargs
        self.assertTrue(create_kwargs["supportsAllDrives"])
        self.assertEqual(
            create_kwargs["body"],
            {
                "name": "Informe Semanal",
                "mimeType": drive_service.GOOGLE_DOC_MIME_TYPE,
                "parents": ["week_folder_9"],
            },
        )

    def test_create_or_update_google_doc_falls_back_to_docs_api_on_update_403(self) -> None:
        mock_drive = MagicMock()
        mock_drive.files().list().execute.return_value = {
            "files": [{"id": "existing_doc_77", "name": "Informe Semanal"}]
        }
        mock_drive.files().update().execute.side_effect = _make_http_error(
            403, "storageQuotaExceeded", "Cannot update media"
        )

        mock_docs = MagicMock()
        mock_docs.documents().get().execute.return_value = {
            "body": {"content": [{"endIndex": 1}, {"endIndex": 42}]}
        }
        mock_docs.documents().batchUpdate().execute.return_value = {}

        with patch.object(drive_service, "_get_drive_client", return_value=mock_drive), patch.object(
            drive_service, "_get_docs_client", return_value=mock_docs
        ):
            doc_id, created = drive_service.create_or_update_google_doc(
                folder_id="week_folder_9",
                doc_title="Informe Semanal",
                plain_text_content="Nuevo informe completo",
                credentials_path=self.sa_path,
            )

        self.assertEqual(doc_id, "existing_doc_77")
        self.assertFalse(created)
        batch_kwargs = mock_docs.documents().batchUpdate.call_args.kwargs
        self.assertEqual(batch_kwargs["documentId"], "existing_doc_77")
        self.assertEqual(
            batch_kwargs["body"]["requests"],
            [
                {"deleteContentRange": {"range": {"startIndex": 1, "endIndex": 41}}},
                {"insertText": {"location": {"index": 1}, "text": "Nuevo informe completo"}},
            ],
        )

    def test_get_guidelines_text_uses_supports_all_drives_for_non_doc(self) -> None:
        mock_drive = MagicMock()
        mock_drive.files().get().execute.return_value = {
            "id": "txt_1",
            "name": "pautas.txt",
            "mimeType": "text/plain",
        }
        mock_drive.files().get_media().execute.return_value = b"Contenido de pautas"

        with patch.object(drive_service, "_get_drive_client", return_value=mock_drive):
            text = drive_service.get_guidelines_text("txt_1", credentials_path=self.sa_path)

        self.assertEqual(text, "Contenido de pautas")
        self.assertTrue(mock_drive.files().get_media.call_args.kwargs["supportsAllDrives"])

    def test_non_quota_403_raises_generic_drive_service_error_not_quota_error(self) -> None:
        mock_service = MagicMock()
        mock_service.files().list().execute.return_value = {"files": []}
        perm_exc = _make_http_error(
            403,
            "insufficientFilePermissions",
            "The user does not have sufficient permissions for this file.",
        )
        mock_service.files().create().execute.side_effect = perm_exc

        with patch.object(drive_service, "_get_drive_client", return_value=mock_service):
            with self.assertRaises(drive_service.DriveServiceError) as ctx:
                drive_service.create_or_update_google_doc(
                    folder_id="folder_x",
                    doc_title="Informe",
                    plain_text_content="Texto",
                    credentials_path=self.sa_path,
                )
        self.assertNotIsInstance(ctx.exception, drive_service.DriveStorageQuotaError)


class TestDriveWeeksAndGuidelinesLogic(unittest.TestCase):
    def test_compute_month_week_info_november_2026_sunday_start(self) -> None:
        tz = timezone.utc
        # Nov 1, 2026 is Sunday -> grouped into Week 1 (Nov 1..Nov 8)
        w1, s1, e1 = drive_service.compute_month_week_info(datetime(2026, 11, 1, 12, 0, tzinfo=tz))
        self.assertEqual((w1, s1.day, e1.day), (1, 1, 8))
        self.assertFalse(drive_service.is_last_weekly_report_of_month(datetime(2026, 11, 8, 20, 0, tzinfo=tz)))

        # Nov 22, 2026 is Sunday -> Week 3 (Nov 16..Nov 22), NOT month end (Nov 30 - 22 = 8 >= 7)
        w3, s3, e3 = drive_service.compute_month_week_info(datetime(2026, 11, 22, 20, 0, tzinfo=tz))
        self.assertEqual((w3, s3.day, e3.day), (3, 16, 22))
        self.assertFalse(drive_service.is_last_weekly_report_of_month(datetime(2026, 11, 22, 20, 0, tzinfo=tz)))

        # Nov 29, 2026 is Sunday -> Week 4 (Nov 23..Nov 29), month end (30 - 29 = 1 < 7)
        w4, s4, e4 = drive_service.compute_month_week_info(datetime(2026, 11, 29, 20, 0, tzinfo=tz))
        self.assertEqual((w4, s4.day, e4.day), (4, 23, 29))
        self.assertTrue(drive_service.is_last_weekly_report_of_month(datetime(2026, 11, 29, 20, 0, tzinfo=tz)))

    def test_entry_matches_ig_post_never_matches_hook_title_only(self) -> None:
        entry = drive_service.GuidelineEntry(
            header="1. Ejercitar tu mente",
            post_category="MAIN",
            short_title="Ejercitar tu mente",
            fecha_raw="20/11/2026",
            horario_raw="06:00 p.m.",
            scheduled_dt=None,
            ads_raw="No.",
            promote_in_ads=False,
            ads_daily_budget_usd=0.0,
            ads_duration_days=0,
            hook_title="Tu cerebro necesita entrenamiento diario",
            caption="Hoy hablamos de la neuroplasticidad y cómo cuidar tu memoria cada mañana.",
            hashtags="#saludcerebral #bienestar #nelhealthcoach",
            has_keyword_cta=False,
            keyword="",
            target_link="",
            raw_block="",
        )
        # Same hook_title on IG, completely different caption -> MUST NOT match
        ig_wrong = [{"caption": "Tu cerebro necesita entrenamiento diario en el parque"}]
        self.assertFalse(drive_service._entry_matches_ig_post(entry, ig_wrong))

        # Matching caption -> MUST match
        ig_right = [{"caption": "Hoy hablamos de la neuroplasticidad y cómo cuidar tu memoria cada mañana.\n#saludcerebral #bienestar #nelhealthcoach"}]
        self.assertTrue(drive_service._entry_matches_ig_post(entry, ig_right))

    def test_mark_entry_published_in_monthly_doc_docs_api_and_html_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            mock_docs = MagicMock()
            mock_docs.documents().get().execute.return_value = {
                "body": {
                    "content": [
                        {
                            "startIndex": 1,
                            "endIndex": 25,
                            "paragraph": {"elements": [{"textRun": {"content": "=== PAUTAS DEL MES ===\n"}}]},
                        },
                        {
                            "startIndex": 25,
                            "endIndex": 48,
                            "paragraph": {"elements": [{"textRun": {"content": "1. Ejercitar tu mente\n"}}]},
                        },
                    ]
                }
            }
            mock_docs.documents().batchUpdate().execute.return_value = {}

            with patch.object(
                drive_service, "get_monthly_doc_metadata", return_value={"id": "doc_pautas"}
            ), patch.object(drive_service, "_get_docs_client", return_value=mock_docs):
                mode = drive_service.mark_entry_published_in_monthly_doc(
                    "month_1", "1. Ejercitar tu mente", credentials_path=sa_path
                )
            self.assertEqual(mode, "docs_api")
            req = mock_docs.documents().batchUpdate.call_args.kwargs["body"]["requests"][0]
            self.assertEqual(req["insertText"], {"location": {"index": 47}, "text": " [PUBLICADO]"})

            # Fallback to Drive HTML when Docs API returns 403
            mock_docs_403 = MagicMock()
            mock_docs_403.documents().get().execute.side_effect = _make_http_error(403, "forbidden", "Forbidden")
            mock_drive = MagicMock()
            mock_drive.files().export().execute.return_value = (
                b"<html><body><p>=== PAUTAS DEL MES ===</p><p>1. Ejercitar tu mente</p></body></html>"
            )
            mock_drive.files().update().execute.return_value = {"id": "doc_pautas", "name": "Pautas"}

            with patch.object(
                drive_service, "get_monthly_doc_metadata", return_value={"id": "doc_pautas"}
            ), patch.object(drive_service, "_get_docs_client", return_value=mock_docs_403), patch.object(
                drive_service, "_get_drive_client", return_value=mock_drive
            ):
                mode_fb = drive_service.mark_entry_published_in_monthly_doc(
                    "month_1", "1. Ejercitar tu mente", credentials_path=sa_path
                )
            self.assertEqual(mode_fb, "drive_html_fallback")

    def test_find_unpublished_guidelines_respects_published_markers_and_ig_cross_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            guidelines = (
                "=== PAUTAS DEL MES ===\n"
                "1. Apertura [PUBLICADO]\n"
                "Fecha: 01/11/2026\nHorario: 06:00 p.m.\nPauta en Meta Ads: No.\n"
                "Título / Gancho: Bienvenida\nCaption: Primer video del mes.\nHashtags: #salud #bienestar\n\n"
                "2. Presentación\n"
                "Fecha: 05/11/2026\nHorario: 06:00 p.m.\nPauta en Meta Ads: No.\n"
                "Título / Gancho: Quién soy\nCaption: Te cuento mi historia completa como health coach.\nHashtags: #healthcoach #habitos\n\n"
                "3. Flexibilidad\n"
                "Fecha: 20/11/2026\nHorario: 06:00 p.m.\nPauta en Meta Ads: No.\n"
                "Título / Gancho: Estira cada mañana\nCaption: Cuatro ejercicios simples para tus articulaciones.\nHashtags: #movilidad #flexibilidad\n"
            )
            ig_posts = [
                {"caption": "Te cuento mi historia completa como health coach. #healthcoach #habitos"}
            ]
            items = drive_service.find_unpublished_guidelines(
                guidelines_text=guidelines,
                month_files=[],
                state_path=state_path,
                recent_ig_media=ig_posts,
                reference_now=datetime(2026, 11, 22, 20, 0, tzinfo=timezone.utc),
            )
            self.assertEqual([it.entry.header for it in items], ["3. Flexibilidad"])
            self.assertTrue(items[0].is_overdue)

    def test_read_reports_in_week_folder_supports_docx_and_pdf(self) -> None:
        import io
        import zipfile

        docx_buf = io.BytesIO()
        with zipfile.ZipFile(docx_buf, "w") as zf:
            zf.writestr(
                "word/document.xml",
                (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    "<w:body><w:p><w:r><w:t>Resumen Semana 1</w:t></w:r></w:p>"
                    "<w:p><w:r><w:t>Alcance: 2360</w:t></w:r></w:p></w:body></w:document>"
                ),
            )
        docx_bytes = docx_buf.getvalue()

        mock_drive = MagicMock()
        mock_drive.files().list().execute.return_value = {
            "files": [
                {
                    "id": "docx_1",
                    "name": "Informe_S1.docx",
                    "mimeType": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                },
                {
                    "id": "pdf_2",
                    "name": "Informe_S2.pdf",
                    "mimeType": "application/pdf",
                },
                {
                    "id": "img_3",
                    "name": "1.png",
                    "mimeType": "image/png",
                },
            ]
        }
        mock_drive.files().get_media.return_value.execute.side_effect = [docx_bytes, b"%PDF-fake"]

        with patch.object(drive_service, "_extract_pdf_text", return_value="Resumen Semana 2\nAlcance: 655"):
            reports = drive_service._read_reports_in_week_folder(
                mock_drive, "week_folder", "11/2026 - Semana 1"
            )

        self.assertEqual(len(reports), 2)
        self.assertEqual(reports[0]["title"], "Informe_S1.docx")
        self.assertIn("Alcance: 2360", reports[0]["text"])
        self.assertEqual(reports[1]["title"], "Informe_S2.pdf")
        self.assertIn("Alcance: 655", reports[1]["text"])

    def test_collect_previous_weekly_reports_reads_direct_reports_in_numbered_stats_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            mock_drive = MagicMock()
            mock_drive.files().list().execute.side_effect = [
                # find_stats_folder(month_12)
                {
                    "files": [
                        {"id": "stats_12", "name": "04. Estadísticas de Redes sociales"},
                    ]
                },
                # list_week_reports(stats_12) - direct files
                {
                    "files": [
                        {
                            "id": "doc_w1",
                            "name": "Informe Semanal de métricas semana 1 (del 01/12 al 06/12)",
                            "mimeType": drive_service.GOOGLE_DOC_MIME_TYPE,
                        },
                        {
                            "id": "doc_w2",
                            "name": "Informe Semanal de métricas semana 2 (del 07/12 al 13/12)",
                            "mimeType": drive_service.GOOGLE_DOC_MIME_TYPE,
                        },
                        {
                            "id": "doc_w3",
                            "name": "Informe Semanal de métricas semana 3 (del 14/12 al 20/12)",
                            "mimeType": drive_service.GOOGLE_DOC_MIME_TYPE,
                        },
                    ]
                },
                # _list_week_subfolders(stats_12) -> none
                {"files": []},
            ]
            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive), patch.object(
                drive_service,
                "get_guidelines_text",
                side_effect=["Texto semana 1", "Texto semana 2", "Texto semana 3"],
            ):
                collected = drive_service.collect_previous_weekly_reports(
                    root_folder_id="root_nhc",
                    month_folder_id="month_12",
                    year_str="2026",
                    month_str="12",
                    current_week_num=3,
                    credentials_path=sa_path,
                )

            self.assertEqual([r["title"] for r in collected], [
                "Informe Semanal de métricas semana 1 (del 01/12 al 06/12)",
                "Informe Semanal de métricas semana 2 (del 07/12 al 13/12)",
            ])
            self.assertEqual(collected[0]["label"], "12/2026 - Semana 1")
            self.assertEqual(collected[1]["label"], "12/2026 - Semana 2")

    def test_update_and_append_entry_apply_heading3_and_bold_keys_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            entry_lines = drive_service.format_guideline_entry_lines(
                doc_header="01. Apertura",
                scheduled_dt=datetime(2026, 11, 25, 19, 0, tzinfo=timezone.utc),
                promote_in_ads=False,
                ads_recommendation="Orgánico.",
                hook_title="Gancho fuerte 🌱",
                caption="Texto del caption",
                hashtags="#salud #bienestar",
            )
            # No double "Orgánico (Orgánico.)"
            self.assertIn("Pauta en Meta Ads: Orgánico.", entry_lines)

            mock_docs = MagicMock()
            mock_docs.documents().get().execute.return_value = {
                "body": {
                    "content": [
                        {
                            "startIndex": 1,
                            "endIndex": 20,
                            "paragraph": {"elements": [{"textRun": {"content": "=== PAUTAS DEL MES ===\n"}}]},
                        },
                        {
                            "startIndex": 20,
                            "endIndex": 34,
                            "paragraph": {"elements": [{"textRun": {"content": "01. Apertura\n"}}]},
                        },
                        {
                            "startIndex": 34,
                            "endIndex": 55,
                            "paragraph": {"elements": [{"textRun": {"content": "Fecha: 10/11/2026\n"}}]},
                        },
                    ]
                }
            }
            mock_docs.documents().batchUpdate().execute.return_value = {}

            with patch.object(drive_service, "_get_docs_client", return_value=mock_docs):
                mode = drive_service.update_entry_in_monthly_doc(
                    doc_id="doc_pautas",
                    target_header="01. Apertura",
                    new_entry_lines=entry_lines,
                    credentials_path=sa_path,
                )

            self.assertEqual(mode, "docs_api")
            reqs = mock_docs.documents().batchUpdate.call_args.kwargs["body"]["requests"]
            para_styles = [r["updateParagraphStyle"] for r in reqs if "updateParagraphStyle" in r]
            # First resets whole block to NORMAL_TEXT, second sets header to HEADING_3
            self.assertEqual(para_styles[0]["paragraphStyle"]["namedStyleType"], "NORMAL_TEXT")
            self.assertEqual(para_styles[1]["paragraphStyle"]["namedStyleType"], "HEADING_3")
            self.assertEqual(para_styles[1]["range"], {"startIndex": 20, "endIndex": 32})

            text_styles = [r["updateTextStyle"] for r in reqs if "updateTextStyle" in r]
            # Body reset clears bold + fontSize
            body_reset = [t for t in text_styles if t["textStyle"] == {"bold": False}]
            self.assertEqual(len(body_reset), 1)
            self.assertEqual(body_reset[0]["fields"], "bold,fontSize")
            # Key prefixes bolded (Fecha:, Horario:, Pauta en Meta Ads:, Título / Gancho:, Caption:, Hashtags:)
            bold_keys = [
                t for t in text_styles
                if t["textStyle"] == {"bold": True} and t["fields"] == "bold"
            ]
            self.assertEqual(len(bold_keys), 6)
            self.assertEqual(drive_service.get_next_location_label(advance=True, state_path=Path(tmpdir) / "state.json"), "California")
            self.assertEqual(drive_service.get_next_location_label(advance=True, state_path=Path(tmpdir) / "state.json"), "California")

    def test_move_unpublished_media_from_previous_month_moves_only_unpublished(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa_path = _write_sa_json(tmp)
            state_path = tmp / "state.json"

            # Seed state: pub_1 is PUBLISHED, pend_2 is ALREADY_IN_GUIDELINES, sched_3 is APPROVED
            drive_service.mark_file_state("pub_1", "PUBLISHED", {"name": "01. Apertura.mp4"}, state_path)
            drive_service.mark_file_state("pend_2", "ALREADY_IN_GUIDELINES", {"name": "14. orinar.mp4"}, state_path)
            drive_service.mark_file_state("sched_3", "APPROVED", {"name": "15. EL SOL.mp4"}, state_path)

            mock_drive = MagicMock()
            # _find_subfolder_id calls for year="2026" and month="11"
            mock_drive.files().list().execute.side_effect = [
                {"files": [{"id": "y2026", "name": "2026"}]},
                {"files": [{"id": "prev_11", "name": "11"}]},
                # _list_folder_children_media(prev_11)
                {
                    "files": [
                        {"id": "doc_pautas", "name": "Pautas", "mimeType": drive_service.GOOGLE_DOC_MIME_TYPE},
                        {"id": "stats_dir", "name": "Estadísticas", "mimeType": drive_service.GOOGLE_FOLDER_MIME_TYPE},
                        {"id": "pub_1", "name": "01. Apertura.mp4", "mimeType": "video/mp4"},
                        {"id": "pend_2", "name": "14. orinar.mp4", "mimeType": "video/mp4"},
                        {"id": "sched_3", "name": "15. EL SOL.mp4", "mimeType": "video/mp4"},
                        {"id": "car_4", "name": "(CARRUSEL) Tips", "mimeType": drive_service.GOOGLE_FOLDER_MIME_TYPE},
                    ]
                },
            ]
            mock_drive.files().update().execute.return_value = {"id": "moved", "parents": ["new_12"]}

            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive), patch.object(
                drive_service, "get_monthly_guidelines", side_effect=drive_service.DriveServiceError("no doc")
            ):
                res = drive_service.move_unpublished_media_from_previous_month(
                    root_folder_id="root_1",
                    new_month_folder_id="new_12",
                    year_str="2026",
                    month_str="12",
                    state_path=state_path,
                    credentials_path=sa_path,
                )

            self.assertEqual(res.previous_period, "2026/11")
            self.assertEqual(
                res.moved_names,
                ["14. orinar.mp4", "15. EL SOL.mp4", "(CARRUSEL) Tips"],
            )
            self.assertEqual(res.scheduled_names, ["15. EL SOL.mp4"])
            self.assertEqual(res.skipped_published_count, 1)

            # ALREADY_IN_GUIDELINES was cleared so it can be re-evaluated in 2026/12; APPROVED stayed
            new_state = drive_service.load_state(state_path)
            self.assertNotIn("pend_2", new_state["files"])
            self.assertEqual(new_state["files"]["sched_3"]["status"], "APPROVED")
            self.assertIn("2026/12", new_state["rollover_months"])

            # Idempotent: second call does nothing
            res2 = drive_service.move_unpublished_media_from_previous_month(
                root_folder_id="root_1",
                new_month_folder_id="new_12",
                year_str="2026",
                month_str="12",
                state_path=state_path,
                credentials_path=sa_path,
            )
            self.assertEqual(res2.moved_names, [])

    def test_append_and_update_sort_entries_chronologically_by_date_and_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            mock_docs = MagicMock()
            # Existing doc: 9. El sol (27/11 08:00) at idx 25..80, 10. Meditar (30/11 20:00) at idx 80..140
            mock_docs.documents().get().execute.return_value = {
                "body": {
                    "content": [
                        {"startIndex": 1, "endIndex": 25, "paragraph": {"elements": [{"textRun": {"content": "=== PAUTAS DEL MES ===\n"}}]}},
                        {"startIndex": 25, "endIndex": 35, "paragraph": {"elements": [{"textRun": {"content": "9. El sol\n"}}]}},
                        {"startIndex": 35, "endIndex": 55, "paragraph": {"elements": [{"textRun": {"content": "Fecha: Viernes 27/11/2026\n"}}]}},
                        {"startIndex": 55, "endIndex": 80, "paragraph": {"elements": [{"textRun": {"content": "Horario: 08:00 hrs\n"}}]}},
                        {"startIndex": 80, "endIndex": 92, "paragraph": {"elements": [{"textRun": {"content": "10. Meditar\n"}}]}},
                        {"startIndex": 92, "endIndex": 115, "paragraph": {"elements": [{"textRun": {"content": "Fecha: Lunes 30/11/2026\n"}}]}},
                        {"startIndex": 115, "endIndex": 140, "paragraph": {"elements": [{"textRun": {"content": "Horario: 20:00 hrs\n"}}]}},
                    ]
                }
            }
            mock_docs.documents().batchUpdate().execute.return_value = {}

            # 1. Appending Historia 1 for 26/11 06:00 MUST insert at index 25 (before 9. El sol on 27/11)
            story_lines = drive_service.format_guideline_entry_lines(
                doc_header="Historia 1: Orinar y Salud",
                scheduled_dt=datetime(2026, 11, 26, 6, 0, tzinfo=timezone.utc),
                promote_in_ads=False,
                ads_recommendation="No aplica",
                hook_title="Cómo orinas",
                caption="",
                hashtags="",
                is_story=True,
            )
            self.assertIn("Pauta en Meta Ads: No aplica (Historia de 24h en Instagram).", story_lines)
            with patch.object(drive_service, "_get_docs_client", return_value=mock_docs):
                drive_service.append_entry_to_monthly_doc("doc_pautas", story_lines, credentials_path=sa_path)

            append_reqs = mock_docs.documents().batchUpdate.call_args.kwargs["body"]["requests"]
            self.assertEqual(append_reqs[0]["insertText"]["location"]["index"], 25)

            # 2. Updating 9. El sol from 27/11 to 29/11? Still before 30/11 -> index 25.
            # Updating 9. El sol from 27/11 to 01/12 (after 30/11) -> deletes [25, 80) (len 55),
            # then inserts at end (raw 139 - 55 = 84)
            moved_lines = drive_service.format_guideline_entry_lines(
                doc_header="9. El sol",
                scheduled_dt=datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc),
                promote_in_ads=False,
                ads_recommendation="Orgánico.",
                hook_title="El sol",
                caption="Luz natural",
                hashtags="#sol",
            )
            with patch.object(drive_service, "_get_docs_client", return_value=mock_docs):
                drive_service.update_entry_in_monthly_doc(
                    "doc_pautas", "9. El sol", moved_lines, credentials_path=sa_path
                )

            upd_reqs = mock_docs.documents().batchUpdate.call_args.kwargs["body"]["requests"]
            self.assertEqual(upd_reqs[0]["deleteContentRange"]["range"], {"startIndex": 25, "endIndex": 80})
            self.assertEqual(upd_reqs[1]["insertText"]["location"]["index"], 84)

    def test_compute_next_numbering_preserves_original_filename_without_ai_title(self) -> None:
        mock_drive = MagicMock()
        mock_drive.files().list().execute.return_value = {
            "files": [
                {"id": "1", "name": "04. PREVIO.mp4", "mimeType": "video/mp4"},
            ]
        }
        guidelines = "1. Apertura\n2. Camino\n3. Sol\nPro Tip 1: Agua\n"
        with patch.object(drive_service, "_get_drive_client", return_value=mock_drive):
            # MAIN reel (unified 05. in both Pautas and Drive)
            hdr_main, fname_main = drive_service.compute_next_numbering_and_filename(
                month_folder_id="m1",
                guidelines_text=guidelines,
                post_category="MAIN",
                short_title="Fitoncidas y pies descalzos",
                original_filename="FITONCIDAS.mp4",
            )
            self.assertEqual(hdr_main, "05. FITONCIDAS")
            self.assertEqual(fname_main, "05. FITONCIDAS.mp4")

            # PRO_TIP video
            hdr_pt, fname_pt = drive_service.compute_next_numbering_and_filename(
                month_folder_id="m1",
                guidelines_text=guidelines,
                post_category="PRO_TIP",
                short_title="Tu dieta es tu biología",
                original_filename="DIETA post carrusel.mp4",
            )
            self.assertEqual(hdr_pt, "05. DIETA post carrusel")
            self.assertEqual(fname_pt, "05. DIETA post carrusel.mp4")

            # CAROUSEL folder
            hdr_car, fname_car = drive_service.compute_next_numbering_and_filename(
                month_folder_id="m1",
                guidelines_text=guidelines,
                post_category="PRO_TIP",
                short_title="Electrolitos naturales",
                original_filename="(CARRUSEL) Electrolitos v1.2",
                is_carousel=True,
            )
            self.assertEqual(hdr_car, "05. (CARRUSEL) Electrolitos v1.2")
            self.assertEqual(fname_car, "05. (CARRUSEL) Electrolitos v1.2")

    def test_three_folder_structure_ignores_videos_crudos_and_reads_publicaciones(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            mock_drive = MagicMock()
            mock_drive.files().list().execute.side_effect = [
                # list_month_media_files(month_1)
                {
                    "files": [
                        {"id": "doc_p", "name": "Pautas", "mimeType": drive_service.GOOGLE_DOC_MIME_TYPE},
                        {"id": "stats_d", "name": "Estadísticas", "mimeType": drive_service.GOOGLE_FOLDER_MIME_TYPE},
                        {"id": "raw_d", "name": "Videos crudos", "mimeType": drive_service.GOOGLE_FOLDER_MIME_TYPE},
                        {"id": "pub_d", "name": "Publicaciones", "mimeType": drive_service.GOOGLE_FOLDER_MIME_TYPE},
                        {"id": "stray_raw", "name": "crudo_en_raiz.mp4", "mimeType": "video/mp4"},
                    ]
                },
                # _list_folder_children_media(pub_d)
                {
                    "files": [
                        {"id": "final_1", "name": "FITONCIDAS.mp4", "mimeType": "video/mp4"},
                    ]
                },
            ]
            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive):
                files = drive_service.list_month_media_files("month_1", credentials_path=sa_path)
            self.assertEqual([f["id"] for f in files], ["final_1"])

    def test_ensure_month_structure_and_upload_file_to_drive(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa_path = _write_sa_json(tmp)
            vid_path = tmp / "test.mp4"
            vid_path.write_bytes(b"fake-mp4-bytes")

            mock_drive = MagicMock()
            mock_drive.files().list().execute.side_effect = [
                {"files": [{"id": "stats_1", "name": "Estadísticas"}]},
                {"files": []},  # Videos crudos missing -> create
                {"files": [{"id": "pub_1", "name": "Publicaciones"}]},
            ]
            mock_drive.files().create().execute.side_effect = [
                {"id": "raw_1", "name": "Videos crudos"},
                {"id": "up_1", "name": "01. test.mp4", "mimeType": "video/mp4", "size": "14"},
            ]
            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive):
                dirs = drive_service.ensure_month_structure("month_1", credentials_path=sa_path)
                uploaded = drive_service.upload_file_to_drive(
                    vid_path,
                    dirs["publicaciones"],
                    "01. test.mp4",
                    credentials_path=sa_path,
                )
            self.assertEqual(dirs, {"estadisticas": "stats_1", "videos_crudos": "raw_1", "publicaciones": "pub_1"})
            self.assertEqual(uploaded["id"], "up_1")
            self.assertEqual(uploaded["name"], "01. test.mp4")

    def test_unmark_published_preserves_paragraph_newline_and_resequence_orders_chronologically(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa_path = _write_sa_json(tmp)
            state_path = tmp / "state.json"

            # 1) unmark_entry_published_in_monthly_doc must NOT delete trailing \n
            mock_docs = MagicMock()
            mock_docs.documents().get().execute.return_value = {
                "body": {
                    "content": [
                        {
                            "startIndex": 1,
                            "endIndex": 25,
                            "paragraph": {"elements": [{"textRun": {"content": "=== PAUTAS DEL MES ===\n"}}]},
                        },
                        {
                            "startIndex": 25,
                            "endIndex": 64,
                            "paragraph": {"elements": [{"textRun": {"content": "02. CAMINAR Y QUEMAR GRASA [PUBLICADO]\n"}}]},
                        },
                    ]
                }
            }
            mock_docs.documents().batchUpdate().execute.return_value = {}
            with patch.object(
                drive_service, "get_monthly_doc_metadata", return_value={"id": "doc_pautas"}
            ), patch.object(drive_service, "_get_docs_client", return_value=mock_docs):
                mode = drive_service.unmark_entry_published_in_monthly_doc(
                    "month_1", "02. CAMINAR Y QUEMAR GRASA", credentials_path=sa_path
                )
            self.assertEqual(mode, "docs_api")
            del_range = mock_docs.documents().batchUpdate.call_args.kwargs["body"]["requests"][0]["deleteContentRange"]["range"]
            # Paragraph text ends at index 63 (64 includes '\n'), so deleteContentRange must stop <= 63!
            self.assertEqual(del_range["startIndex"], 51)
            self.assertEqual(del_range["endIndex"], 63)

            # 2) resequence_month_guidelines_and_drive sorts chronologically and aligns Drive filenames
            unsorted_doc = (
                "=== PAUTAS DEL MES ===\n\n"
                "05. FITONCIDAS\n"
                "Fecha: Lunes 14/12/2026\n"
                "Horario: 19:00 hrs\n"
                "Pauta en Meta Ads: Orgánico.\n"
                "Título / Gancho: Árboles\n"
                "Caption:\nTexto B.\n"
                "Hashtags: #a #b #c #d #e\n\n"
                "2. CAMINAR\n"
                "Fecha: Viernes 11/12/2026\n"
                "Horario: 19:00 hrs\n"
                "Pauta en Meta Ads: Orgánico.\n"
                "Título / Gancho: Caminar\n"
                "Caption:\nTexto A.\n"
                "Hashtags: #a #b #c #d #e\n"
            )
            drive_service.mark_file_state("f_fit", "APPROVED", {"name": "05. FITONCIDAS.mp4", "doc_header": "05. FITONCIDAS"}, state_path)
            drive_service.mark_file_state("f_cam", "APPROVED", {"name": "CAMINAR.mp4", "doc_header": "2. CAMINAR"}, state_path)
            month_files = [
                {"id": "f_fit", "name": "05. FITONCIDAS.mp4", "mimeType": "video/mp4"},
                {"id": "f_cam", "name": "CAMINAR.mp4", "mimeType": "video/mp4"},
            ]
            mock_docs.documents().get().execute.return_value = {
                "body": {
                    "content": [
                        {"startIndex": 1, "endIndex": 25, "paragraph": {"elements": [{"textRun": {"content": "=== PAUTAS DEL MES ===\n"}}]}},
                        {"startIndex": 25, "endIndex": 40, "paragraph": {"elements": [{"textRun": {"content": "05. FITONCIDAS\n"}}]}},
                        {"startIndex": 40, "endIndex": 64, "paragraph": {"elements": [{"textRun": {"content": "Fecha: Lunes 14/12/2026\n"}}]}},
                    ]
                }
            }
            with patch.object(drive_service, "get_monthly_doc_metadata", return_value={"id": "doc_pautas"}), patch.object(
                drive_service, "get_guidelines_text", return_value=unsorted_doc
            ), patch.object(drive_service, "list_month_media_files", return_value=month_files), patch.object(
                drive_service, "_get_docs_client", return_value=mock_docs
            ), patch.object(
                drive_service, "rename_drive_file", side_effect=lambda fid, new_name, credentials_path=None: new_name
            ) as ren_mock:
                out = drive_service.resequence_month_guidelines_and_drive("m12", credentials_path=sa_path, state_path=state_path)

            self.assertTrue(out["doc_updated"])
            self.assertEqual(out["header_map"], {"05. FITONCIDAS": "02. FITONCIDAS", "2. CAMINAR": "01. CAMINAR"})
            self.assertEqual(
                [(c.args[0], c.args[1]) for c in ren_mock.call_args_list],
                [("f_cam", "01. CAMINAR.mp4"), ("f_fit", "02. FITONCIDAS.mp4")],
            )
            st = drive_service.load_state(state_path)
            self.assertEqual(st["files"]["f_cam"]["name"], "01. CAMINAR.mp4")
            self.assertEqual(st["files"]["f_cam"]["doc_header"], "01. CAMINAR")
            self.assertEqual(st["files"]["f_fit"]["name"], "02. FITONCIDAS.mp4")
            self.assertEqual(st["files"]["f_fit"]["doc_header"], "02. FITONCIDAS")

    def test_entry_matches_ig_post_avoids_brand_hashtag_false_positives_and_inspects_all(self) -> None:
        primitivos = drive_service.GuidelineEntry(
            header="10. PRIMITIVOS",
            post_category="MAIN",
            short_title="PRIMITIVOS",
            fecha_raw="Viernes 11/12/2026",
            horario_raw="19:30 hrs",
            scheduled_dt=None,
            ads_raw="No.",
            promote_in_ads=False,
            ads_daily_budget_usd=0.0,
            ads_duration_days=0,
            hook_title="Biología ancestral",
            caption=(
                "¿Sientes cansancio crónico o neblina mental después de los 40? "
                "Eres un ser con biología ancestral viviendo en un mundo artificial. "
                "Guarda este video y compártelo con alguien de tu familia que lo necesite. "
                "Tu comida es tu mejor medicina real."
            ),
            hashtags="#nelhealthcoach #saludmetabolica #nutricionancestral #longevidadsaludable #vitalidad",
            has_keyword_cta=True,
            keyword="PRIMITIVO",
            target_link="",
            raw_block="",
        )
        # Unrelated DOMINADAS post sharing all 4 brand hashtags + common CTA/health vocabulary (~37%)
        dominadas_ig = [
            {
                "id": "ig_dom",
                "caption": (
                    "¿Crees que después de los 50 o 60 años ya es tarde para ganar fuerza real? "
                    "Esta barra fija cumple un año en casa. Recuperar energía y vitalidad para alguien de tu familia. "
                    "Guarda este video y compártelo cuando quieras mejorar tu cuerpo. "
                    "Comenta la palabra FUERZA y te envío el mensaje privado. Recuerda comida real mejor medicina. "
                    "#nelhealthcoach #saludmetabolica #nutricionancestral #longevidadsaludable #calistenia"
                ),
            }
        ]
        self.assertFalse(drive_service._entry_matches_ig_post(primitivos, dominadas_ig))

        # Inspect returns both published and unpublished entries with reasons
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            doc_text = (
                "=== PAUTAS DEL MES ===\n"
                "01. DOMINADAS [PUBLICADO]\n"
                "Fecha: Lunes 07/12/2026\nHorario: 19:30 hrs\nPauta en Meta Ads: Orgánico.\n"
                "Título / Gancho: Fuerza\nCaption: ¿Crees que después de los 50 o 60 años ya es tarde para ganar fuerza real?\n"
                "Hashtags: #nelhealthcoach #calistenia\n\n"
                "02. PRIMITIVOS\n"
                "Fecha: Viernes 11/12/2026\nHorario: 19:30 hrs\nPauta en Meta Ads: Orgánico.\n"
                "Título / Gancho: Biología ancestral\nCaption: ¿Sientes cansancio crónico o neblina mental después de los 40?\n"
                "Hashtags: #nelhealthcoach #saludmetabolica #nutricionancestral #longevidadsaludable\n"
            )
            files = [
                {"id": "f1", "name": "01. DOMINADAS.mp4", "mimeType": "video/mp4"},
                {"id": "f2", "name": "02. PRIMITIVOS.mp4", "mimeType": "video/mp4"},
            ]
            all_items = drive_service.inspect_guidelines(
                guidelines_text=doc_text,
                month_files=files,
                state_path=state_path,
                recent_ig_media=dominadas_ig,
            )
            self.assertEqual(len(all_items), 2)
            self.assertTrue(all_items[0].is_published)
            self.assertIn("PUBLICADO", all_items[0].published_reason)
            self.assertFalse(all_items[1].is_published)
            self.assertEqual(all_items[1].entry.header, "02. PRIMITIVOS")

    def test_resequence_skips_deleted_file_entries_without_creating_numbering_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            state_path = Path(tmpdir) / "state.json"
            mock_docs = MagicMock()
            doc_with_gap = (
                "=== PAUTAS DEL MES ===\n"
                "01. historia diciembre [PUBLICADO]\n"
                "Fecha: Martes 01/12/2026\nHorario: 07:00 hrs\nPauta en Meta Ads: Orgánico.\n"
                "Título / Gancho: H1\nCaption:\nTexto.\nHashtags: #a #b #c #d #e\n\n"
                "02. Adicción al azúcar [PUBLICADO]\n"
                "Fecha: Miércoles 02/12/2026\nHorario: 19:15 hrs\nPauta en Meta Ads: Orgánico.\n"
                "Título / Gancho: Adiccion\nCaption:\nTexto.\nHashtags: #a #b #c #d #e\n\n"
                "03. HISTORIA-EL SUEÑO [PUBLICADO]\n"
                "Fecha: Jueves 03/12/2026\nHorario: 06:00 hrs\nPauta en Meta Ads: Orgánico.\n"
                "Título / Gancho: Sueno\nCaption:\nTexto.\nHashtags: #a #b #c #d #e\n"
            )
            month_files = [
                {"id": "f_h1", "name": "01. historia diciembre.mp4", "mimeType": "video/mp4"},
                {"id": "f_sueno", "name": "03. HISTORIA-EL SUEÑO.mp4", "mimeType": "video/mp4"},
            ]
            mock_docs.documents().get().execute.return_value = {
                "body": {
                    "content": [
                        {"startIndex": 1, "endIndex": 25, "paragraph": {"elements": [{"textRun": {"content": "=== PAUTAS DEL MES ===\n"}}]}},
                        {"startIndex": 25, "endIndex": 60, "paragraph": {"elements": [{"textRun": {"content": "01. historia diciembre [PUBLICADO]\n"}}]}},
                    ]
                }
            }
            with patch.object(drive_service, "get_monthly_doc_metadata", return_value={"id": "doc_pautas"}), patch.object(
                drive_service, "get_guidelines_text", return_value=doc_with_gap
            ), patch.object(drive_service, "list_month_media_files", return_value=month_files), patch.object(
                drive_service, "_get_docs_client", return_value=mock_docs
            ), patch.object(
                drive_service, "rename_drive_file", side_effect=lambda fid, new_name, credentials_path=None: new_name
            ) as ren_mock:
                out = drive_service.resequence_month_guidelines_and_drive("m12", credentials_path=sa_path, state_path=state_path)

            self.assertTrue(out["doc_updated"])
            self.assertEqual(
                out["header_map"],
                {
                    "01. historia diciembre": "01. historia diciembre",
                    "02. Adicción al azúcar": "[Sin archivo] Adicción al azúcar",
                    "03. HISTORIA-EL SUEÑO": "02. HISTORIA-EL SUEÑO",
                },
            )
            self.assertEqual(
                [(c.args[0], c.args[1]) for c in ren_mock.call_args_list],
                [("f_sueno", "02. HISTORIA-EL SUEÑO.mp4")],
            )
            # Also ensure parser still recognizes [Sin archivo] entries
            parsed = drive_service.parse_guidelines_entries(
                "=== PAUTAS DEL MES ===\n[Sin archivo] Adicción al azúcar [PUBLICADO]\nFecha: Miércoles 02/12/2026\n"
            )
            self.assertEqual(len(parsed), 1)
            self.assertTrue(parsed[0].is_marked_published)

    def test_parse_guidelines_entries_ignores_numbered_lists_inside_caption_and_dm_message(self) -> None:
        doc_text = (
            "=== PAUTAS DEL MES ===\n\n"
            "11. RESPUESTA DOMINADAS - REEL\n"
            "Fecha: Viernes 18/12/2026\n"
            "Horario: 19:00 hrs\n"
            "Pauta en Meta Ads: Orgánico.\n"
            "Título / Gancho: Gancho\n"
            "Caption:\n"
            "Tres claves rápidas:\n"
            "1. Tiempo.\n"
            "2. Eficiencia.\n"
            "3. Fuerza.\n"
            "Hashtags: #NelHealthCoach #Fuerza\n"
            "DM automático: Palabra clave 'FUERZA' -> https://nelhealthcoach.com\n"
            "Respuesta pública: ¡Revisa tu DM!\n"
            "Mensaje DM:\n"
            "¡Hola! Pasos:\n"
            "1. Empieza sin barra: practica sentadillas.\n"
            "2. Si tienes barra, cuélgate 15 segundos.\n"
            "3. Dale materia prima al músculo.\n\n"
            "12. CAMINATA 10ª - HISTORIA\n"
            "Fecha: Sábado 19/12/2026\n"
            "Horario: 07:30 hrs\n"
            "Pauta en Meta Ads: No aplica.\n"
            "Título / Gancho: Caminata\n"
        )
        entries = drive_service.parse_guidelines_entries(doc_text)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].header, "11. RESPUESTA DOMINADAS - REEL")
        self.assertIn("1. Tiempo.", entries[0].caption)
        self.assertIn("3. Fuerza.", entries[0].caption)
        self.assertIn("1. Empieza sin barra", entries[0].dm_message)
        self.assertIn("3. Dale materia prima al músculo.", entries[0].dm_message)
        self.assertEqual(entries[1].header, "12. CAMINATA 10ª - HISTORIA")

    def test_create_or_update_google_doc_embeds_chart_images_and_cleans_up_temp_files(self) -> None:
        from metrics_charts import generate_weekly_metrics_charts

        charts = generate_weekly_metrics_charts(
            period_label="semana 3: del 14/12 al 20/12",
            ig_metrics={
                "profile": {"username": "nelhealthcoach", "followers_count": 864},
                "account_insights": {"reach": 184, "views": 379, "accounts_engaged": 29, "total_interactions": 84, "profile_views": 12},
                "daily_reach": [{"date": "14/12", "reach": 74}, {"date": "15/12", "reach": 50}, {"date": "16/12", "reach": 47}],
                "posts": [
                    {"id": "p1", "media_type": "REELS", "caption_preview": "Biología ancestral", "likes": 14, "comments": 3, "insights": {"reach": 41, "views": 66, "saved": 2, "shares": 1, "total_interactions": 20}},
                ],
            },
            meta_ads_metrics=[{"campaign_name": "Promo Test", "clicks": 25, "spend": 12.5}],
        )
        self.assertEqual(len(charts), 3)
        for _, _, png_bytes in charts:
            self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            mock_drive = MagicMock()
            mock_drive.files().list().execute.return_value = {"files": []}
            mock_drive.files().create().execute.side_effect = [
                {"id": "doc_charts_1", "name": "Informe Semanal"},
                {"id": "tmp_img_1"},
                {"id": "tmp_img_2"},
                {"id": "tmp_img_3"},
            ]
            mock_docs = MagicMock()
            mock_docs.documents().get().execute.return_value = {
                "body": {
                    "content": [
                        {"startIndex": 1, "endIndex": 20, "paragraph": {"elements": [{"textRun": {"content": "Resumen Ejecutivo\n"}}]}},
                        {"startIndex": 20, "endIndex": 46, "paragraph": {"elements": [{"textRun": {"content": "Desempeño en Instagram\n"}}]}},
                    ]
                }
            }
            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive), patch.object(
                drive_service, "_get_docs_client", return_value=mock_docs
            ):
                doc_id, created = drive_service.create_or_update_google_doc(
                    "stats_folder",
                    "Informe Semanal",
                    "Resumen Ejecutivo\nDesempeño en Instagram\nDetalles.",
                    credentials_path=sa_path,
                    chart_images=charts,
                )

            self.assertEqual(doc_id, "doc_charts_1")
            self.assertTrue(created)
            batch_reqs = mock_docs.documents().batchUpdate.call_args.kwargs["body"]["requests"]
            inline_imgs = [r["insertInlineImage"] for r in batch_reqs if "insertInlineImage" in r]
            self.assertEqual(len(inline_imgs), 3)
            self.assertEqual(inline_imgs[0]["uri"], "https://drive.google.com/uc?export=view&id=tmp_img_1")
            # Ensure temporary uploaded PNGs are trashed after embedding
            trashed_calls = [
                c.kwargs["fileId"]
                for c in mock_drive.files().update.call_args_list
                if c.kwargs.get("body") == {"trashed": True}
            ]
            self.assertEqual(trashed_calls, ["tmp_img_1", "tmp_img_2", "tmp_img_3"])

    def test_carryover_scheduled_entries_to_new_month_doc_only_copies_future_month_unpublished(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            prev_doc = (
                "18. Piel chocolate [PUBLICADO]\n"
                "Fecha: Lunes 28/12/2026\n"
                "Horario: 08:00 hrs\n"
                "Caption: Ya publicada.\n\n"
                "19. Año nuevo en diciembre\n"
                "Fecha: Miércoles 30/12/2026\n"
                "Horario: 12:30 hrs\n"
                "Caption: Sigue siendo diciembre.\n\n"
                "20. Arranca enero 2027\n"
                "Fecha: Viernes 01/01/2027\n"
                "Horario: 08:00 hrs\n"
                "Pauta en Meta Ads: No\n"
                "Título / Gancho: Empieza fuerte\n"
                "Caption: Nos vemos en enero.\n"
                "Hashtags: #NelHealthCoach #Salud #Habitos #Energia #Bienestar\n\n"
                "21. Ya estaba en enero\n"
                "Fecha: Lunes 04/01/2027\n"
                "Horario: 08:00 hrs\n"
                "Caption: Duplicado a ignorar.\n"
            )
            new_doc = (
                "21. Ya estaba en enero\n"
                "Fecha: Lunes 04/01/2027\n"
                "Horario: 08:00 hrs\n"
                "Caption: Duplicado a ignorar.\n"
            )
            with patch.object(
                drive_service,
                "ensure_current_month_folder",
                return_value=drive_service.MonthFolderResolution("m_2026_12", False),
            ), patch.object(
                drive_service,
                "get_monthly_doc_metadata",
                return_value={"id": "doc_2027_01", "name": "Pautas"},
            ), patch.object(
                drive_service,
                "get_monthly_guidelines",
                return_value=prev_doc,
            ), patch.object(
                drive_service,
                "get_guidelines_text",
                return_value=new_doc,
            ), patch.object(
                drive_service,
                "append_entry_to_monthly_doc",
            ) as mock_append:
                copied = drive_service.carryover_scheduled_entries_to_new_month_doc(
                    root_folder_id="root_1",
                    new_month_folder_id="m_2027_01",
                    year_str="2027",
                    month_str="01",
                    credentials_path=sa_path,
                )

            self.assertEqual(copied, ["20. Arranca enero 2027"])
            mock_append.assert_called_once()
            passed_lines = mock_append.call_args.kwargs["entry_lines"]
            self.assertEqual(passed_lines[0], "20. Arranca enero 2027")
            self.assertIn("Fecha: Viernes 01/01/2027", passed_lines)
            self.assertTrue(mock_append.call_args.kwargs["sort_chronologically"])

    def test_diff_guideline_snapshots_ignores_google_docs_newline_and_unicode_quirks(self) -> None:
        local_entry = drive_service.GuidelineEntry(
            header="20. CERTIFICACIÓN - REEL",
            post_category="MAIN",
            short_title="CERTIFICACIÓN - REEL",
            fecha_raw="Viernes 01/01/2027",
            horario_raw="19:00 hrs",
            scheduled_dt=None,
            ads_raw="No",
            promote_in_ads=False,
            ads_daily_budget_usd=0.0,
            ads_duration_days=0,
            hook_title="Gancho",
            caption="Párrafo uno.\n\nPárrafo dos.\n\nRecuerda, tu comida, tu mejor medicina.",
            hashtags="#NelHealthCoach #Salud",
            has_keyword_cta=False,
            keyword="",
            target_link="",
            raw_block="",
            dm_message="Hola\n\nGracias",
            public_reply_text="Listo",
            is_marked_published=False,
        )
        # Simulate Google Docs text/plain export: triple newlines, \xa0, trailing spaces, NFD accent
        exported_entry = drive_service.GuidelineEntry(
            header="20. CERTIFICACIO\u0301N - REEL",
            post_category="MAIN",
            short_title="CERTIFICACIO\u0301N - REEL",
            fecha_raw="Viernes 01/01/2027",
            horario_raw="19:00 hrs",
            scheduled_dt=None,
            ads_raw="No",
            promote_in_ads=False,
            ads_daily_budget_usd=0.0,
            ads_duration_days=0,
            hook_title="Gancho",
            caption="Párrafo uno. \n\n\nPárrafo dos.\xa0\n\n\nRecuerda, tu comida, tu mejor medicina.",
            hashtags="#NelHealthCoach   #Salud",
            has_keyword_cta=False,
            keyword="",
            target_link="",
            raw_block="",
            dm_message="Hola\n\n\nGracias",
            public_reply_text="Listo",
            is_marked_published=False,
        )
        old_snap = drive_service.guideline_entry_snapshot(local_entry)
        new_snap = drive_service.guideline_entry_snapshot(exported_entry)
        self.assertEqual(drive_service.diff_guideline_snapshots(old_snap, new_snap), [])
        self.assertEqual(old_snap["fingerprint"], new_snap["fingerprint"])

        # Real edit MUST still be detected
        edited_snap = dict(new_snap)
        edited_snap["caption"] = "Texto realmente distinto."
        self.assertEqual(drive_service.diff_guideline_snapshots(old_snap, edited_snap), ["Caption"])

    def test_parse_guidelines_entries_compacts_blank_lines_and_strips_trailing_footer(self) -> None:
        bloat_32 = "\n" * 33
        bloat_huge = "\n" * 200
        doc_text = (
            "=== PAUTAS DEL MES 12/2026 ===\n\n"
            "22. CERTIFICACIO\u0301N - REEL\n"
            "Fecha: Viernes 01/01/2027\n"
            "Horario: 19:00 hrs\n"
            "Pauta en Meta Ads: Orgánico.\n"
            "Título / Gancho: Gancho\n"
            "Caption:\n"
            f"Párrafo uno.{bloat_32}Párrafo dos.\n"
            "Hashtags: #NelHealthCoach #Salud\n"
            f"{bloat_huge}"
            "Si sientes cansancio o quieres ordenar tu nutrición, agenda aquí:\n"
            "https://nelhealthcoach.com\n"
            f"{bloat_huge}"
            "Recuerda, tu comida, tu mejor medicina.\n"
        )
        entries = drive_service.parse_guidelines_entries(doc_text)
        self.assertEqual(len(entries), 1)
        raw_lines = entries[0].raw_block.splitlines()
        self.assertNotIn("https://nelhealthcoach.com", entries[0].raw_block)
        self.assertNotIn("Si sientes cansancio", entries[0].raw_block)
        # No two consecutive blank lines allowed
        for idx in range(len(raw_lines) - 1):
            self.assertFalse(raw_lines[idx] == "" and raw_lines[idx + 1] == "")
        self.assertEqual(raw_lines[-1], "Hashtags: #NelHealthCoach #Salud")

    def test_resequence_heals_bloated_blank_lines_even_when_headers_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_path = _write_sa_json(Path(tmpdir))
            state_path = Path(tmpdir) / "state.json"
            bloated_doc = (
                "=== PAUTAS DEL MES ===\n"
                "01. CERTIFICACION\n"
                "Fecha: Viernes 01/01/2027\n"
                "Horario: 19:00 hrs\n"
                "Pauta en Meta Ads: Orgánico.\n"
                "Título / Gancho: Gancho\n"
                "Caption:\n"
                "Párrafo uno." + ("\n" * 10) + "Párrafo dos.\n"
                "Hashtags: #a #b #c #d #e\n"
            )
            month_files = [{"id": "f_cert", "name": "01. CERTIFICACION.mp4", "mimeType": "video/mp4"}]
            mock_docs = MagicMock()
            mock_docs.documents().get().execute.return_value = {
                "body": {
                    "content": [
                        {"startIndex": 1, "endIndex": 25, "paragraph": {"elements": [{"textRun": {"content": "=== PAUTAS DEL MES ===\n"}}]}},
                        {"startIndex": 25, "endIndex": 44, "paragraph": {"elements": [{"textRun": {"content": "01. CERTIFICACION\n"}}]}},
                        {"startIndex": 44, "endIndex": 70, "paragraph": {"elements": [{"textRun": {"content": "Fecha: Viernes 01/01/2027\n"}}]}},
                    ]
                }
            }
            with patch.object(drive_service, "get_monthly_doc_metadata", return_value={"id": "doc_pautas"}), patch.object(
                drive_service, "get_guidelines_text", return_value=bloated_doc
            ), patch.object(drive_service, "list_month_media_files", return_value=month_files), patch.object(
                drive_service, "_get_docs_client", return_value=mock_docs
            ):
                out = drive_service.resequence_month_guidelines_and_drive(
                    "m01", credentials_path=sa_path, state_path=state_path
                )
            self.assertTrue(out["doc_updated"])
            reqs = mock_docs.documents().batchUpdate.call_args.kwargs["body"]["requests"]
            inserted_text = next(r["insertText"]["text"] for r in reqs if "insertText" in r)
            self.assertNotIn("\n\n\n", inserted_text)

    def test_rollover_protects_ig_matched_and_duplicate_siblings_and_self_heals_app_props(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa_path = _write_sa_json(tmp)
            state_path = tmp / "state.json"

            # Simulate 2026/12 -> 2027/01 with:
            # - 11. RESPUESTA DOMINADAS - REEL.mp4: no appProps, matched via IG caption
            # - 16. MENSAJE NAVIDAD - Post.mp4: no appProps, matched via [PUBLICADO] in Pautas
            # - MENSAJE NAVIDAD.mp4: unnumbered duplicate of 16., no appProps
            # - 23. FELIZ AÑO NUEVO - POST.mp4: has appProps=published
            # - 21. FELIZ AÑO NUEVO - REEL.mp4: NFD accent sibling of 23., no appProps
            # - 05. DOMINADAS conteo reel.mp4: distinct title from 11., no appProps (should move!)
            # - 22. CERTIFICACIÓN - REEL.mp4: genuinely unpublished, scheduled for 2027/01 (should move!)
            children = [
                {"id": "f11", "name": "11. RESPUESTA DOMINADAS - REEL.mp4", "mimeType": "video/mp4"},
                {"id": "f16", "name": "16. MENSAJE NAVIDAD - Post.mp4", "mimeType": "video/mp4"},
                {"id": "fdup", "name": "MENSAJE NAVIDAD.mp4", "mimeType": "video/mp4"},
                {"id": "f23", "name": "23. FELIZ AN\u0303O NUEVO - POST.mp4", "mimeType": "video/mp4", "appProperties": {"status": "published"}},
                {"id": "f21", "name": "21. FELIZ AN\u0303O NUEVO - REEL.mp4", "mimeType": "video/mp4"},
                {"id": "f05", "name": "05. DOMINADAS conteo reel.mp4", "mimeType": "video/mp4"},
                {"id": "f22", "name": "22. CERTIFICACIO\u0301N - REEL.mp4", "mimeType": "video/mp4"},
            ]
            prev_doc = (
                "=== PAUTAS DEL MES ===\n"
                "11. RESPUESTA DOMINADAS - REEL\n"
                "Fecha: Viernes 18/12/2026\n"
                "Horario: 19:00 hrs\n"
                "Caption:\n"
                "¿Por qué elegir dominadas después de los 50 o 60 años? Por tres razones simples: tiempo, eficiencia y complejidad.\n"
                "Hashtags: #NelHealthCoach #Fuerza\n\n"
                "16. MENSAJE NAVIDAD - Post [PUBLICADO]\n"
                "Fecha: Jueves 24/12/2026\n"
                "Horario: 10:00 hrs\n"
                "Caption:\n"
                "Regalo de Navidad para toda la familia.\n"
                "Hashtags: #NelHealthCoach #Navidad\n\n"
                "22. CERTIFICACIO\u0301N - REEL\n"
                "Fecha: Viernes 01/01/2027\n"
                "Horario: 19:00 hrs\n"
                "Caption:\n"
                "Pagué dos certificaciones de nutrición para volver a lo básico.\n"
                "Hashtags: #NelHealthCoach #Nutricion\n"
            )
            ig_media = [
                {
                    "id": "ig_dom",
                    "caption": "¿Por qué elegir dominadas después de los 50 o 60 años? Por tres razones simples: tiempo, eficiencia y complejidad. #NelHealthCoach",
                }
            ]
            mock_drive = MagicMock()
            mock_drive.files().list().execute.side_effect = [
                {"files": [{"id": "y2026", "name": "2026"}]},
                {"files": [{"id": "prev_12", "name": "12"}]},
                {"files": children},
            ]
            mock_drive.files().update().execute.return_value = {"id": "moved", "parents": ["new_01"]}

            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive), patch.object(
                drive_service, "get_monthly_guidelines", return_value=prev_doc
            ), patch.object(drive_service, "mark_drive_file_published") as mock_heal:
                res = drive_service.move_unpublished_media_from_previous_month(
                    root_folder_id="root_1",
                    new_month_folder_id="new_01",
                    year_str="2027",
                    month_str="01",
                    state_path=state_path,
                    credentials_path=sa_path,
                    recent_ig_media=ig_media,
                )

            self.assertEqual(res.warning, "")
            self.assertEqual(
                res.moved_names,
                ["05. DOMINADAS conteo reel.mp4", "22. CERTIFICACIO\u0301N - REEL.mp4"],
            )
            self.assertEqual(res.skipped_published_count, 5)
            healed_ids = {c.args[0] for c in mock_heal.call_args_list}
            self.assertEqual(healed_ids, {"f11", "f16", "fdup", "f21"})

    def test_rollover_reports_warning_when_prev_pautas_fails_and_still_uses_siblings_and_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa_path = _write_sa_json(tmp)
            state_path = tmp / "state.json"
            drive_service.mark_guideline_header_published(
                "16. MENSAJE NAVIDAD - Post", "prev_12", "f16", state_path
            )
            children = [
                {"id": "f16", "name": "16. MENSAJE NAVIDAD - Post.mp4", "mimeType": "video/mp4"},
                {"id": "fdup", "name": "MENSAJE NAVIDAD.mp4", "mimeType": "video/mp4"},
                {"id": "f23", "name": "23. FELIZ AÑO NUEVO - POST.mp4", "mimeType": "video/mp4", "appProperties": {"status": "published"}},
                {"id": "f21", "name": "21. FELIZ AÑO NUEVO - REEL.mp4", "mimeType": "video/mp4"},
                {"id": "f22", "name": "22. CERTIFICACIÓN - REEL.mp4", "mimeType": "video/mp4"},
            ]
            mock_drive = MagicMock()
            mock_drive.files().list().execute.side_effect = [
                {"files": [{"id": "y2026", "name": "2026"}]},
                {"files": [{"id": "prev_12", "name": "12"}]},
                {"files": children},
            ]
            mock_drive.files().update().execute.return_value = {"id": "moved", "parents": ["new_01"]}

            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive), patch.object(
                drive_service, "get_monthly_guidelines", side_effect=TimeoutError("export timed out")
            ), patch.object(drive_service, "mark_drive_file_published") as mock_heal:
                res = drive_service.move_unpublished_media_from_previous_month(
                    root_folder_id="root_1",
                    new_month_folder_id="new_01",
                    year_str="2027",
                    month_str="01",
                    state_path=state_path,
                    credentials_path=sa_path,
                )

            self.assertIn("2026/12", res.warning)
            self.assertIn("export timed out", res.warning)
            self.assertEqual(res.moved_names, ["22. CERTIFICACIÓN - REEL.mp4"])
            self.assertEqual(res.skipped_published_count, 4)
            healed_ids = {c.args[0] for c in mock_heal.call_args_list}
            self.assertEqual(healed_ids, {"f16", "fdup", "f21"})

    def test_plan_toggle_and_apply_pending_rollover_marks_rejected_items_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa_path = _write_sa_json(tmp)
            state_path = tmp / "state.json"

            drive_service.mark_file_state("f_pend", "ALREADY_IN_GUIDELINES", {"name": "05. DOMINADAS.mp4"}, state_path)
            drive_service.mark_file_state("f_sched", "APPROVED", {"name": "08. FUTURO.mp4"}, state_path)

            children = [
                {"id": "f_pend", "name": "05. DOMINADAS.mp4", "mimeType": "video/mp4"},
                {"id": "f_sched", "name": "08. FUTURO.mp4", "mimeType": "video/mp4"},
            ]
            prev_doc = (
                "=== PAUTAS DEL MES ===\n"
                "05. DOMINADAS\n"
                "Fecha: Viernes 15/01/2027\n"
                "Horario: 19:00 hrs\n"
                "Caption:\nEntrena fuerza.\n"
                "Hashtags: #NelHealthCoach #Fuerza\n"
            )
            mock_drive = MagicMock()
            mock_drive.files().list().execute.side_effect = [
                {"files": [{"id": "y2027", "name": "2027"}]},
                {"files": [{"id": "prev_01", "name": "01"}]},
                {"files": children},
            ]
            mock_drive.files().update().execute.return_value = {"id": "moved", "parents": ["pub_02"]}

            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive), patch.object(
                drive_service, "get_monthly_guidelines", return_value=prev_doc
            ):
                plan = drive_service.plan_unpublished_media_rollover(
                    root_folder_id="root_1",
                    new_month_folder_id="m_02",
                    year_str="2027",
                    month_str="02",
                    state_path=state_path,
                    credentials_path=sa_path,
                    target_publications_folder_id="pub_02",
                )

            # Nothing moved yet during planning!
            self.assertEqual(mock_drive.files().update().execute.call_count, 0)
            self.assertEqual(len(plan.candidates), 2)
            self.assertEqual(plan.candidates[0]["matched_header"], "05. DOMINADAS")

            # Toggle item 0 ("05. DOMINADAS.mp4") -> "published"
            updated = drive_service.toggle_pending_rollover_item("202702", 0, state_path=state_path)
            self.assertIsNotNone(updated)
            assert updated is not None
            self.assertEqual(updated["items"][0]["decision"], "published")
            self.assertEqual(updated["items"][1]["decision"], "move")

            # Apply decisions
            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive), patch.object(
                drive_service, "mark_drive_file_published"
            ) as mock_mark_drive, patch.object(
                drive_service, "mark_entry_published_in_monthly_doc"
            ) as mock_mark_doc:
                res = drive_service.apply_pending_rollover(
                    "202702",
                    credentials_path=sa_path,
                    state_path=state_path,
                )

            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["moved_names"], ["08. FUTURO.mp4"])
            self.assertEqual(res["marked_published_names"], ["05. DOMINADAS.mp4"])
            self.assertEqual(res["marked_published_file_ids"], ["f_pend"])
            mock_mark_drive.assert_called_once_with("f_pend", credentials_path=sa_path)
            mock_mark_doc.assert_called_once_with("prev_01", "05. DOMINADAS", credentials_path=sa_path)

            st = drive_service.load_state(state_path)
            self.assertEqual(st["files"]["f_pend"]["status"], "PUBLISHED")
            self.assertEqual(st["files"]["f_sched"]["status"], "APPROVED")
            self.assertIn("05. dominadas", st["published_guideline_headers"])
            self.assertIn("2027/02", st["rollover_months"])
            self.assertNotIn("2027/02", st["pending_rollover"])

            # Idempotent: applying a second time returns None
            self.assertIsNone(
                drive_service.apply_pending_rollover("202702", credentials_path=sa_path, state_path=state_path)
            )


if __name__ == "__main__":
    unittest.main()
