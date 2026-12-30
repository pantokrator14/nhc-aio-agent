"""Unit tests for connected `/tendencias` (raw videos, publications, Pautas, stats, framework hook)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from apscheduler.schedulers.asyncio import AsyncIOScheduler

import drive_service
import gemini_agent
from config import Settings
from telegram_bot import NelHealthCoachBot


def _make_settings(tmp_dir: Path) -> Settings:
    sa = tmp_dir / "sa.json"
    sa.write_text("{}", encoding="utf-8")
    return Settings(
        gemini_api_key="gem-key",
        gemini_model="gemini-2.5-flash",
        google_application_credentials=sa,
        drive_root_folder_id="root_1",
        telegram_bot_token="123:abc",
        telegram_admin_chat_id=1001,
        telegram_extra_admin_chat_ids=(),
        meta_access_token="meta_tok",
        ig_user_id="ig_1",
        base_dir=tmp_dir,
        state_file_path=tmp_dir / "state.json",
    )


class TestDriveTrendsHelpers(unittest.TestCase):
    def test_raw_video_catalog_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            self.assertEqual(drive_service.get_raw_video_catalog(state_path), {})

            entry = {
                "name": "20261226_160216.mp4",
                "version_signature": "100:2026-12-28T00:00:00Z",
                "summary": "Manuel explica por qué caminar tras comer baja la glucosa.",
                "key_topics": "caminar, glucosa, metabolismo",
                "has_presenter_on_camera": True,
                "suggested_angle": "Gancho mito vs. realidad en 3 segundos.",
            }
            drive_service.save_raw_video_summary("raw_1", entry, state_path)
            loaded = drive_service.get_raw_video_catalog(state_path)
            self.assertEqual(loaded["raw_1"]["summary"], entry["summary"])
            self.assertTrue(loaded["raw_1"]["has_presenter_on_camera"])

    def test_list_raw_videos_filters_video_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa = Path(tmpdir) / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            mock_drive = MagicMock()
            mock_drive.files().list().execute.side_effect = [
                {
                    "files": [
                        {"id": "raw_dir", "name": "02. Videos crudos", "mimeType": drive_service.GOOGLE_FOLDER_MIME_TYPE},
                        {"id": "pub_dir", "name": "03. Publicaciones", "mimeType": drive_service.GOOGLE_FOLDER_MIME_TYPE},
                    ]
                },
                {
                    "files": [
                        {"id": "v1", "name": "clip1.mp4", "mimeType": "video/mp4", "size": "1024"},
                        {"id": "v2", "name": "clip2.mov", "mimeType": "application/octet-stream", "size": "2048"},
                        {"id": "n1", "name": "notas.txt", "mimeType": "text/plain"},
                        {"id": "sub", "name": "subfolder", "mimeType": drive_service.GOOGLE_FOLDER_MIME_TYPE},
                    ]
                },
            ]
            with patch.object(drive_service, "_get_drive_client", return_value=mock_drive):
                videos = drive_service.list_raw_videos("month_12", credentials_path=sa)
            self.assertEqual([v["id"] for v in videos], ["v1", "v2"])

    def test_summarize_publications_inventory_labels_statuses(self) -> None:
        media_files = [
            {"id": "p1", "name": "01. Apertura.mp4", "appProperties": {"status": "published"}},
            {"id": "p2", "name": "02. Electrolitos.mp4"},
            {"id": "p3", "name": "(CARRUSEL) Sueño", "is_carousel": True, "carousel_items": [{}, {}, {}]},
            {"id": "p4", "name": "04. Pendiente.mp4"},
        ]
        state = {
            "files": {
                "p2": {"status": "APPROVED"},
                "p3": {"status": "PUBLISHED"},
            }
        }
        text = drive_service.summarize_publications_inventory(media_files, state)
        self.assertIn("01. Apertura.mp4 — PUBLICADO", text)
        self.assertIn("02. Electrolitos.mp4 — APROBADO/EN COLA", text)
        self.assertIn("(CARRUSEL) Sueño [CARRUSEL 3 slides] — PUBLICADO", text)
        self.assertIn("04. Pendiente.mp4 — LISTO SIN PAUTA/PENDIENTE", text)

    def test_collect_recent_weekly_reports_backfills_from_prev_month_and_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sa = Path(tmpdir) / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            fake_service = MagicMock()

            def _fake_read_reports(_svc, folder_id, label, credentials_path=None):
                if folder_id == "stats_12":
                    return [
                        {"label": label, "title": "Informe Semanal semana 1", "text": "Alcance 100"},
                        {"label": label, "title": "Informe Semanal semana 2", "text": "Alcance 200"},
                    ]
                if folder_id == "stats_11":
                    return [
                        {"label": label, "title": "Informe Semanal semana 2", "text": "Nov S2"},
                        {"label": label, "title": "Informe Semanal semana 3", "text": "Nov S3"},
                        {"label": label, "title": "Informe Semanal semana 4", "text": "Nov S4"},
                    ]
                return []

            fake_service.files().list().execute.side_effect = [
                {"files": [{"id": "stats_12", "name": "04. Estadísticas de Redes sociales"}]},
                {"files": [{"id": "stats_11", "name": "04. Estadísticas de Redes sociales"}]},
            ]
            with patch.object(drive_service, "_get_drive_client", return_value=fake_service), patch.object(
                drive_service, "_find_subfolder_id", side_effect=["y2026", "m11"]
            ), patch.object(
                drive_service, "_list_week_subfolders", return_value=[]
            ), patch.object(
                drive_service, "_read_reports_in_week_folder", side_effect=_fake_read_reports
            ):
                reports = drive_service.collect_recent_weekly_reports(
                    root_folder_id="root_1",
                    month_folder_id="m12",
                    year_str="2026",
                    month_str="12",
                    max_reports=4,
                    credentials_path=sa,
                )

            self.assertEqual(len(reports), 4)
            self.assertEqual(
                [r["label"] for r in reports],
                [
                    "11/2026 - Semana 3",
                    "11/2026 - Semana 4",
                    "12/2026 - Semana 1",
                    "12/2026 - Semana 2",
                ],
            )


class TestGeminiTrendsConnected(unittest.TestCase):
    def test_generate_trend_ideas_includes_all_sources_and_framework_hook(self) -> None:
        fake_report = gemini_agent.TrendReport(
            market_summary="Los Reels cortos con mito vs realidad están subiendo.",
            weekly_insights_applied="Los videos de sueño y glucosa duplicaron guardados.",
            raw_video_opportunities=[
                gemini_agent.RawVideoOpportunity(
                    file_name=" 20261226_160216.mp4 ",
                    content_detected="Manuel explica caminata post-comida.",
                    trend_angle="Abrir con mito sobre quemar grasa.",
                    editing_plan="Cortar primeros 4s y añadir subtítulos grandes.",
                    viral_hook="¿Caminar 10 minutos cambia tu glucosa?",
                    suggested_format="REELS",
                    post_category="MAIN",
                    stats_rationale="En Semana 3 los Reels de metabolismo tuvieron +45% guardados.",
                )
            ],
            repurpose_from_publications=["Crear parte 2 de 05. DOMINADAS conteo reel.mp4."],
            viral_formats_to_replicate=["Mito vs Realidad en 25s"],
            new_post_ideas=[
                gemini_agent.TrendPostIdea(
                    title="Error común al hidratarte",
                    post_category="PRO_TIP",
                    viral_hook="Si tomas agua así, te deshidratas.",
                    why_it_trends="Tema de alto guardado en adultos 35+.",
                    recording_guide="Carrusel 4 slides.",
                    suggested_caption="Primer gancho.\n\nExplicación.\n\nRecuerda, tu comida, tu mejor medicina.",
                    hashtags="#NelHealthCoach #Hidratacion #Salud #Metabolismo #Bienestar #Extra",
                    source_asset="Grabación nueva",
                    stats_rationale="Semanas 2-4 muestran buen rendimiento en carruseles prácticos.",
                )
            ],
        )
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=fake_report,
            text=json.dumps(fake_report.model_dump()),
        )

        with patch("gemini_agent.fetch_social_trends_brief", return_value="Brief viral"), patch(
            "gemini_agent._resolve_client_and_model", return_value=(fake_client, "gemini-2.5-flash")
        ):
            result = gemini_agent.generate_trend_ideas(
                guidelines_text="01. Sueño [PUBLICADO]",
                current_time=datetime(2026, 12, 29, 14, 0, tzinfo=timezone.utc),
                raw_videos_context="- 20261226_160216.mp4: caminata",
                publications_context="- 05. DOMINADAS conteo reel.mp4 — PUBLICADO",
                weekly_reports_context="--- Semana 3 ---\nGuardados altos en metabolismo",
                strategy_framework="Regla Manuel: priorizar guardados en 35-65+.",
            )

        sent_prompt = fake_client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("FRAMEWORK ESTRATÉGICO DE MANUEL", sent_prompt)
        self.assertIn("Regla Manuel: priorizar guardados", sent_prompt)
        self.assertIn("20261226_160216.mp4", sent_prompt)
        self.assertIn("05. DOMINADAS conteo reel.mp4", sent_prompt)
        self.assertIn("Guardados altos en metabolismo", sent_prompt)
        self.assertEqual(result.raw_video_opportunities[0].file_name, "20261226_160216.mp4")
        self.assertEqual(len(result.new_post_ideas[0].hashtags.split()), 5)
        self.assertEqual(result.repurpose_from_publications, ["Crear parte 2 de 05. DOMINADAS conteo reel.mp4."])


class TestBotRunTrendsConnected(unittest.IsolatedAsyncioTestCase):
    async def test_run_trends_analysis_caches_raw_videos_and_adds_buttons(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            settings = _make_settings(tmp)
            scheduler = MagicMock(spec=AsyncIOScheduler)
            scheduler.get_jobs.return_value = []
            bot = NelHealthCoachBot(settings=settings, scheduler=scheduler)
            bot.application = SimpleNamespace(bot=MagicMock())
            bot._send_long_html_message = AsyncMock()
            bot._safe_delete_message_obj = AsyncMock()

            fake_vid = tmp / "raw_tmp.mp4"
            fake_vid.write_bytes(b"mp4")

            status_msg = MagicMock()
            status_msg.edit_text = AsyncMock()
            reply_target = MagicMock()
            reply_target.reply_text = AsyncMock(return_value=status_msg)

            fake_raw_summary = gemini_agent.RawVideoSummary(
                summary="Manuel habla de luz solar matutina.",
                key_topics="sol, ritmo circadiano",
                has_presenter_on_camera=True,
                suggested_angle="Abrir con el error de ver el móvil al despertar.",
            )
            fake_report = gemini_agent.TrendReport(
                market_summary="Panorama",
                weekly_insights_applied="Los Reels matutinos ganaron retención.",
                raw_video_opportunities=[
                    gemini_agent.RawVideoOpportunity(
                        file_name="20261228_085424.mp4",
                        content_detected="Manuel habla de luz solar.",
                        trend_angle="Mito matutino",
                        editing_plan="Zoom + subtítulos.",
                        viral_hook="¿Miras el teléfono apenas despiertas?",
                        suggested_format="REELS",
                        post_category="MAIN",
                        stats_rationale="Semana 4: +30% alcance.",
                    )
                ],
                repurpose_from_publications=["Secuela de 09. FITONCIDAS.mp4"],
                viral_formats_to_replicate=["POV matutino"],
                new_post_ideas=[
                    gemini_agent.TrendPostIdea(
                        title="Hidratación con sal marina",
                        post_category="PRO_TIP",
                        viral_hook="Tu agua necesita esto.",
                        why_it_trends="Viral en adultos.",
                        recording_guide="Carrusel 4 slides.",
                        suggested_caption="Hook.\n\nCuerpo.\n\nRecuerda, tu comida, tu mejor medicina.",
                        hashtags="#NelHealthCoach #Agua #Sal #Metabolismo #Salud",
                        source_asset="Grabación nueva",
                    )
                ],
            )

            raw_files = [
                {
                    "id": "raw_cached",
                    "name": "20261226_160216.mp4",
                    "size": "1000",
                    "modifiedTime": "2026-12-28T00:00:00Z",
                },
                {
                    "id": "raw_new",
                    "name": "20261228_085424.mp4",
                    "size": "2000",
                    "modifiedTime": "2026-12-28T01:00:00Z",
                },
            ]
            drive_service.save_raw_video_summary(
                "raw_cached",
                {
                    "name": "20261226_160216.mp4",
                    "version_signature": "1000:2026-12-28T00:00:00Z",
                    "summary": "Resumen ya guardado en caché.",
                    "key_topics": "caminata",
                    "has_presenter_on_camera": True,
                    "suggested_angle": "Gancho rápido",
                },
                settings.state_file_path,
            )

            with patch(
                "telegram_bot.ensure_current_month_folder",
                return_value=drive_service.MonthFolderResolution("m12", False),
            ), patch(
                "telegram_bot.get_monthly_guidelines",
                return_value="01. Sueño [PUBLICADO]",
            ), patch(
                "telegram_bot.list_month_media_files",
                return_value=[{"id": "p1", "name": "09. FITONCIDAS.mp4"}],
            ), patch(
                "telegram_bot.list_raw_videos",
                return_value=raw_files,
            ), patch(
                "telegram_bot.download_drive_file_to_temp",
                return_value=fake_vid,
            ) as mock_dl, patch(
                "telegram_bot.summarize_raw_video_for_trends",
                return_value=fake_raw_summary,
            ) as mock_sum, patch(
                "telegram_bot.collect_recent_weekly_reports",
                return_value=[{"label": "12/2026 - Semana 4", "title": "Informe S4", "text": "Alcance 5000"}],
            ), patch(
                "telegram_bot.generate_trend_ideas",
                return_value=fake_report,
            ) as mock_gen:
                await bot._run_trends_analysis(reply_target=reply_target, force_refresh=True)

            # Cached raw video was NOT re-downloaded; only raw_new was analyzed
            mock_dl.assert_called_once_with("raw_new", "20261228_085424.mp4", settings.google_application_credentials)
            mock_sum.assert_called_once()
            self.assertIn(
                "raw_new",
                drive_service.get_raw_video_catalog(settings.state_file_path),
            )
            gen_kwargs = mock_gen.call_args.kwargs
            self.assertIn("Resumen ya guardado en caché.", gen_kwargs["raw_videos_context"])
            self.assertIn("Manuel habla de luz solar matutina.", gen_kwargs["raw_videos_context"])
            self.assertIn("09. FITONCIDAS.mp4", gen_kwargs["publications_context"])
            self.assertIn("Alcance 5000", gen_kwargs["weekly_reports_context"])

            sent_html = bot._send_long_html_message.call_args.args[0]
            markup = bot._send_long_html_message.call_args.kwargs["reply_markup"]
            self.assertIn("2 crudos (2 analizados)", sent_html)
            self.assertIn("Qué dicen tus métricas semanales", sent_html)
            self.assertIn("Ideas para tus Videos crudos", sent_html)
            self.assertIn("Reaprovechar de Publicaciones", sent_html)
            callbacks = [btn.callback_data for row in markup.inline_keyboard for btn in row]
            self.assertEqual(callbacks, ["raw_idea:0", "script_idea:0", "trends:refresh"])

    async def test_weekly_report_appends_trends_section_and_sends_interactive_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            settings = _make_settings(tmp)
            scheduler = MagicMock(spec=AsyncIOScheduler)
            scheduler.get_jobs.return_value = []
            bot = NelHealthCoachBot(settings=settings, scheduler=scheduler)
            bot.application = SimpleNamespace(bot=MagicMock())
            bot._broadcast_admin_photos = AsyncMock()
            bot._send_admin_message = AsyncMock()
            bot._send_long_html_message = AsyncMock()

            fake_weekly = gemini_agent.WeeklyMetricsReport(
                executive_summary="Alcance +25%.",
                report_document_text="Resumen Ejecutivo\nAlcance semanal subió 25%.",
                winning_insights="Reels matutinos rindieron mejor.",
            )
            fake_trends = gemini_agent.TrendReport(
                market_summary="Suben ganchos cortos de mito vs realidad.",
                weekly_insights_applied="Los Reels de metabolismo tuvieron más guardados.",
                raw_video_opportunities=[
                    gemini_agent.RawVideoOpportunity(
                        file_name="20261226_160216.mp4",
                        content_detected="Caminata post-comida.",
                        trend_angle="Mito de quemar grasa.",
                        editing_plan="Cortar inicio y subtítulos.",
                        viral_hook="¿Caminar 10 minutos cambia tu glucosa?",
                        suggested_format="REELS",
                        post_category="MAIN",
                    )
                ],
                repurpose_from_publications=["Parte 2 de 05. DOMINADAS conteo reel.mp4."],
                viral_formats_to_replicate=["Mito vs Realidad 25s"],
                new_post_ideas=[
                    gemini_agent.TrendPostIdea(
                        title="Hidratación matutina",
                        post_category="PRO_TIP",
                        viral_hook="Tu agua necesita sal marina.",
                        why_it_trends="Alto guardado.",
                        recording_guide="Carrusel 4 slides.",
                        suggested_caption="Hook.\n\nCuerpo.\n\nRecuerda, tu comida, tu mejor medicina.",
                        hashtags="#NelHealthCoach #Agua #Sal #Metabolismo #Salud",
                        source_asset="Grabación nueva",
                    )
                ],
            )
            drive_service.save_raw_video_summary(
                "raw_1",
                {
                    "name": "20261226_160216.mp4",
                    "version_signature": "500:2026-12-28T00:00:00Z",
                    "summary": "Caminata post-comida.",
                    "key_topics": "caminata, glucosa",
                    "has_presenter_on_camera": True,
                    "suggested_angle": "Gancho rápido",
                },
                settings.state_file_path,
            )

            with patch(
                "telegram_bot.ensure_current_month_folder",
                return_value=drive_service.MonthFolderResolution("m12", False),
            ), patch(
                "telegram_bot.ensure_statistics_folder",
                return_value=("stats12", False),
            ), patch(
                "telegram_bot.collect_previous_weekly_reports",
                return_value=[{"label": "12/2026 - Semana 3", "title": "Informe S3", "text": "Alcance 3000"}],
            ), patch(
                "telegram_bot.get_monthly_guidelines",
                return_value="01. Sueño [PUBLICADO]",
            ), patch(
                "telegram_bot.fetch_instagram_weekly_metrics",
                AsyncMock(return_value={"profile": {}, "posts": []}),
            ), patch(
                "telegram_bot.fetch_meta_ads_weekly_insights",
                AsyncMock(return_value=[]),
            ), patch(
                "telegram_bot.fetch_tiktok_recent_videos",
                AsyncMock(return_value=[]),
            ), patch(
                "telegram_bot.generate_weekly_metrics_report",
                return_value=fake_weekly,
            ), patch(
                "telegram_bot.list_month_media_files",
                return_value=[{"id": "p1", "name": "05. DOMINADAS conteo reel.mp4"}],
            ), patch(
                "telegram_bot.list_raw_videos",
                return_value=[
                    {"id": "raw_1", "name": "20261226_160216.mp4", "size": "500", "modifiedTime": "2026-12-28T00:00:00Z"}
                ],
            ), patch(
                "telegram_bot.generate_trend_ideas",
                return_value=fake_trends,
            ) as mock_trends, patch(
                "telegram_bot.create_or_update_google_doc",
                return_value=("doc_week4", True),
            ) as mock_doc:
                await bot.generate_and_save_weekly_report(
                    reference_dt=datetime(2026, 12, 27, 20, 0, tzinfo=timezone.utc)
                )

            # Trends call received the freshly generated weekly report AND previous week
            trends_kwargs = mock_trends.call_args.kwargs
            self.assertIn("Alcance semanal subió 25%.", trends_kwargs["weekly_reports_context"])
            self.assertIn("Alcance 3000", trends_kwargs["weekly_reports_context"])
            self.assertIn("Caminata post-comida.", trends_kwargs["raw_videos_context"])
            self.assertIn("05. DOMINADAS conteo reel.mp4", trends_kwargs["publications_context"])

            # Google Doc includes the appended trends section
            doc_text = mock_doc.call_args.args[2]
            self.assertIn("Resumen Ejecutivo", doc_text)
            self.assertIn("Tendencias e Ideas Concretas para Producción", doc_text)
            self.assertIn("20261226_160216.mp4", doc_text)
            self.assertIn("Hidratación matutina", doc_text)

            # Interactive Telegram trends message was sent with buttons
            bot._send_admin_message.assert_awaited_once()
            self.assertIn("Tendencias e ideas de producción", bot._send_admin_message.call_args.args[0])
            bot._send_long_html_message.assert_awaited_once()
            markup = bot._send_long_html_message.call_args.kwargs["reply_markup"]
            callbacks = [btn.callback_data for row in markup.inline_keyboard for btn in row]
            self.assertEqual(callbacks, ["raw_idea:0", "script_idea:0", "trends:refresh"])


if __name__ == "__main__":
    unittest.main()
