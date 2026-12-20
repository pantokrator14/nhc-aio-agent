"""Tests for editable DM messages, webhook rendering without links, and DM edit learning."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi.testclient import TestClient

import drive_service
import gemini_agent
import instagram_webhook
import meta_publisher
from tests.test_bot_workflows import _make_bot, _make_settings


def _sample_proposal(**overrides) -> gemini_agent.PostProposal:
    base = dict(
        content_summary="Manuel explica cómo reducir picos de glucosa.",
        has_presenter_on_camera=True,
        post_category="MAIN",
        short_title="Control de glucosa",
        hook_title="El hábito de 10 minutos tras comer",
        caption=(
            "¿Sientes cansancio después de almorzar?\n\n"
            "Caminar 10 minutos mejora la sensibilidad a la insulina.\n\n"
            "Comenta GLUCOSA para conversar por privado y guarda este video.\n\n"
            "Recuerda: tu comida, tu mejor medicina."
        ),
        hashtags="#SaludMetabolica #Glucosa #HabitosSaludables #Bienestar #NelHealthCoach",
        trend_alignment="Gancho directo con micro-hábito accionable.",
        media_type="REELS",
        scheduled_time="2026-11-28T18:00:00-04:00",
        schedule_reasoning="Horario ideal tras la tarde laboral.",
        promote_in_ads=False,
        ads_daily_budget_usd=0.0,
        ads_duration_days=0,
        ads_recommendation="Orgánico.",
        has_keyword_cta=True,
        keyword="GLUCOSA",
        target_link="",
        dm_message="¡Hola! 💚 Gracias por comentar GLUCOSA. ¿Qué horario te cuesta más cuidar en tus comidas?",
        public_reply_text="¡Te escribí al privado! 💚",
        publish_to_tiktok=True,
        tiktok_caption="Caminar 10 minutos tras comer cambia tu energía.",
    )
    base.update(overrides)
    return gemini_agent.PostProposal(**base)


class TestDmMessageNormalizationAndDrivePersistence(unittest.TestCase):
    def test_normalize_proposal_enforces_website_cta_without_pdf_and_with_pdf(self) -> None:
        raw_no_pdf = _sample_proposal(dm_message="", target_link="")
        file_meta = {"id": "f1", "name": "glucosa.mp4", "mimeType": "video/mp4"}
        norm_no_pdf = gemini_agent._normalize_proposal(
            raw_no_pdf,
            file_meta,
            datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc),
        )
        self.assertTrue(norm_no_pdf.has_keyword_cta)
        self.assertIn("GLUCOSA", norm_no_pdf.dm_message)
        self.assertEqual(norm_no_pdf.target_link, "https://nelhealthcoach.com")
        self.assertTrue(norm_no_pdf.dm_message.endswith("https://nelhealthcoach.com"))

        raw_with_pdf = _sample_proposal(
            dm_message="¡Hola! 💚 Aquí tienes tu guía en PDF.",
            target_link="https://drive.google.com/file/d/pdf123/view",
        )
        norm_with_pdf = gemini_agent._normalize_proposal(
            raw_with_pdf,
            file_meta,
            datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(norm_with_pdf.target_link, "https://drive.google.com/file/d/pdf123/view")
        self.assertIn("https://drive.google.com/file/d/pdf123/view", norm_with_pdf.dm_message)
        self.assertIn("https://nelhealthcoach.com", norm_with_pdf.dm_message)

        raw_disabled = _sample_proposal(has_keyword_cta=False, keyword="GLUCOSA", dm_message="Hola")
        norm_disabled = gemini_agent._normalize_proposal(
            raw_disabled,
            file_meta,
            datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc),
        )
        self.assertFalse(norm_disabled.has_keyword_cta)
        self.assertEqual(norm_disabled.dm_message, "")

    def test_guideline_entry_roundtrips_dm_message_and_public_reply(self) -> None:
        lines = drive_service.format_guideline_entry_lines(
            doc_header="11. Control de glucosa",
            scheduled_dt=datetime(2026, 11, 28, 18, 0, tzinfo=timezone.utc),
            promote_in_ads=False,
            ads_recommendation="Orgánico.",
            hook_title="El hábito de 10 minutos",
            caption="Cuerpo del caption.\n\nRecuerda: tu comida, tu mejor medicina.",
            hashtags="#Salud #Glucosa #Bienestar #Habitos #NelHealthCoach",
            has_keyword_cta=True,
            keyword="GLUCOSA",
            target_link="",
            dm_message="¡Hola! Gracias por comentar GLUCOSA.\n¿Quieres que revisemos tu rutina?",
            public_reply_text="¡Revisa tu DM! 💚",
        )
        doc_text = "=== PAUTAS DEL MES ===\n\n" + "\n".join(lines) + "\n"
        entries = drive_service.parse_guidelines_entries(doc_text)
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries[0].has_keyword_cta)
        self.assertEqual(entries[0].keyword, "GLUCOSA")
        self.assertEqual(entries[0].public_reply_text, "¡Revisa tu DM! 💚")
        self.assertEqual(
            entries[0].dm_message,
            "¡Hola! Gracias por comentar GLUCOSA.\n¿Quieres que revisemos tu rutina?",
        )

    def test_dm_learning_memory_upserts_by_proposal_and_formats_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            drive_service.record_dm_learning_example(
                proposal_id="prop_1",
                previous_dm="Borrador inicial IA",
                updated_dm="Primera edición de Manuel",
                feedback="Hazlo más cercano",
                keyword="GLUCOSA",
                post_title="Control de glucosa",
                state_path=state_path,
            )
            drive_service.record_dm_learning_example(
                proposal_id="prop_1",
                previous_dm="Primera edición de Manuel",
                updated_dm="Versión final aprobada por Manuel 💚",
                feedback="Sin enlaces, pregunta directa",
                keyword="GLUCOSA",
                post_title="Control de glucosa",
                state_path=state_path,
            )
            mem = drive_service.get_dm_learning_memory(state_path)
            self.assertEqual(len(mem["examples"]), 1)
            ex = mem["examples"][0]
            self.assertEqual(ex["initial_dm"], "Borrador inicial IA")
            self.assertEqual(ex["approved_dm"], "Versión final aprobada por Manuel 💚")
            self.assertEqual(len(ex["feedback_notes"]), 2)

            ctx = drive_service.format_dm_learning_context(mem)
            self.assertIn("Versión final aprobada por Manuel 💚", ctx)
            self.assertIn("GLUCOSA", ctx)


class TestWebhookCustomDmSending(unittest.IsolatedAsyncioTestCase):
    def test_render_dm_message_handles_custom_text_placeholders_and_legacy_fallback(self) -> None:
        rendered = instagram_webhook._render_dm_message(
            dm_message="¡Hola {username}! Gracias por comentar GLUCOSA.",
            keyword="GLUCOSA",
            target_link="",
            username="ana_fit",
            website_url="https://nelhealthcoach.com",
        )
        self.assertIn("¡Hola @ana_fit! Gracias por comentar GLUCOSA.", rendered)
        self.assertTrue(rendered.endswith("https://nelhealthcoach.com"))

        rendered_no_user = instagram_webhook._render_dm_message(
            dm_message="¡Hola {username}! Gracias por comentar GLUCOSA.",
            keyword="GLUCOSA",
            target_link="https://drive.google.com/file/d/guia/view",
            username="",
            website_url="https://nelhealthcoach.com",
        )
        self.assertIn("¡Hola! Gracias por comentar GLUCOSA.", rendered_no_user)
        self.assertIn("https://drive.google.com/file/d/guia/view", rendered_no_user)
        self.assertIn("https://nelhealthcoach.com", rendered_no_user)

        legacy = instagram_webhook._render_dm_message(
            dm_message="",
            keyword="PLAN",
            target_link="https://drive.google.com/file/d/plan/view",
            username="luis",
            website_url="https://nelhealthcoach.com",
        )
        self.assertIn("Gracias por comentar PLAN", legacy)
        self.assertIn("https://drive.google.com/file/d/plan/view", legacy)
        self.assertIn("https://nelhealthcoach.com", legacy)

    async def test_process_comment_event_sends_custom_dm_even_without_target_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa = tmp / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            settings = _make_settings(tmp, sa)

            drive_service.save_published_media(
                media_id="media_99",
                has_keyword_cta=True,
                keyword="GLUCOSA",
                target_link="",
                public_reply_text="¡Te escribí por DM! 💚",
                dm_message="¡Hola {username}! 💚 Cuéntame cuál es tu duda sobre la glucosa.",
                file_id="f99",
                state_path=settings.state_file_path,
            )

            with patch.object(
                instagram_webhook,
                "_send_private_dm",
                new=AsyncMock(return_value=True),
            ) as mock_dm, patch.object(
                instagram_webhook,
                "_send_public_reply",
                new=AsyncMock(return_value=True),
            ) as mock_reply:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="cmt_123",
                    media_id="media_99",
                    comment_text="Quiero info GLUCOSA por favor",
                    username="maria_salud",
                    from_id="user_55",
                )

            mock_dm.assert_awaited_once()
            self.assertIn(
                "¡Hola @maria_salud! 💚 Cuéntame cuál es tu duda sobre la glucosa.",
                mock_dm.await_args.kwargs["message_text"],
            )
            self.assertIn("https://nelhealthcoach.com", mock_dm.await_args.kwargs["message_text"])
            mock_reply.assert_awaited_once()
            self.assertTrue(drive_service.is_comment_processed("cmt_123", settings.state_file_path))

    async def test_send_private_dm_falls_back_to_linked_page_on_400_and_404(self) -> None:
        for error_status in (400, 404):
            with self.subTest(error_status=error_status):
                post_calls: list[tuple[str, dict]] = []

                async def _mock_post(url: str, json: dict | None = None, **kwargs):
                    post_calls.append((url, dict(json or {})))
                    if "/ig_123/messages" in url:
                        return httpx.Response(
                            status_code=error_status,
                            json={"error": {"message": "Unsupported post request", "code": 100}},
                            request=httpx.Request("POST", url),
                        )
                    if "/page_999/messages" in url:
                        return httpx.Response(
                            status_code=200,
                            json={"message_id": "mid_fallback_ok"},
                            request=httpx.Request("POST", url),
                        )
                    raise AssertionError(f"Unexpected POST URL: {url}")

                client = MagicMock(spec=httpx.AsyncClient)
                client.post = AsyncMock(side_effect=_mock_post)

                with patch.object(
                    instagram_webhook,
                    "_resolve_linked_page_credentials",
                    new=AsyncMock(return_value=("page_999", "page_tok_xyz")),
                ) as mock_resolve:
                    ok = await instagram_webhook._send_private_dm(
                        client=client,
                        ig_user_id="ig_123",
                        access_token="ig_tok_abc",
                        comment_id="cmt_fallback_1",
                        message_text="¡Hola! 💚",
                    )

                self.assertTrue(ok)
                mock_resolve.assert_awaited_once()
                self.assertEqual(len(post_calls), 2)
                self.assertTrue(post_calls[0][0].endswith("/ig_123/messages"))
                self.assertEqual(post_calls[0][1]["recipient"], {"comment_id": "cmt_fallback_1"})
                self.assertTrue(post_calls[1][0].endswith("/page_999/messages"))
                self.assertEqual(post_calls[1][1]["recipient"], {"comment_id": "cmt_fallback_1"})
                self.assertEqual(post_calls[1][1]["access_token"], "page_tok_xyz")

    async def test_keyword_comment_runs_unattended_and_respects_single_private_reply_idempotency(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa = tmp / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            settings = _make_settings(tmp, sa)

            drive_service.save_published_media(
                media_id="media_auto_1",
                has_keyword_cta=True,
                keyword="GLUCOSA",
                target_link="",
                public_reply_text="¡Te escribí por privado! 💚",
                dm_message="¡Hola {username}! 💚",
                file_id="f_auto",
                state_path=settings.state_file_path,
            )

            interaction_cb = AsyncMock()
            with patch.object(
                instagram_webhook,
                "_send_private_dm",
                new=AsyncMock(return_value=True),
            ) as mock_dm, patch.object(
                instagram_webhook,
                "_send_public_reply",
                new=AsyncMock(return_value=True),
            ) as mock_reply:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="cmt_once_1",
                    media_id="media_auto_1",
                    comment_text="GLUCOSA",
                    username="carlos",
                    from_id="user_88",
                    interaction_callback=interaction_cb,
                )
                # Duplicate delivery for the same comment_id must not send a second Private Reply
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="cmt_once_1",
                    media_id="media_auto_1",
                    comment_text="GLUCOSA",
                    username="carlos",
                    from_id="user_88",
                    interaction_callback=interaction_cb,
                )

            interaction_cb.assert_not_awaited()
            mock_dm.assert_awaited_once()
            mock_reply.assert_awaited_once()

    def test_webhook_logs_changes_messaging_and_standby_traceability(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa = tmp / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            settings = _make_settings(tmp, sa)
            app = instagram_webhook.create_webhook_app(settings)

            payload = {
                "entry": [
                    {
                        "changes": [
                            {
                                "field": "comments",
                                "value": {
                                    "id": "cmt_log_1",
                                    "text": "GLUCOSA",
                                    "media": {"id": "media_log_1"},
                                    "from": {"id": "user_1", "username": "ana"},
                                },
                            },
                            {
                                "field": "mentions",
                                "value": {"comment_id": "x"},
                            },
                        ],
                        "messaging": [
                            {
                                "sender": {"id": "user_2"},
                                "message": {"mid": "mid_msg_1", "text": "Hola"},
                            }
                        ],
                        "standby": [
                            {
                                "sender": {"id": "ig-123"},
                                "message": {"mid": "mid_own_1", "text": "Eco", "is_echo": True},
                            },
                            {
                                "sender": {"id": "user_3"},
                                "message": {"mid": "mid_stby_1", "text": "Info"},
                            },
                        ],
                    }
                ]
            }

            with patch.object(
                instagram_webhook,
                "_process_comment_event",
                new=AsyncMock(),
            ), patch.object(
                instagram_webhook,
                "_process_dm_event",
                new=AsyncMock(),
            ), self.assertLogs(instagram_webhook.logger, level="INFO") as logs:
                client = TestClient(app)
                resp = client.post("/webhook/instagram", json=payload)

            self.assertEqual(resp.status_code, 200)
            joined = "\n".join(logs.output)
            self.assertIn("changes/comments encolado", joined)
            self.assertIn("cmt_log_1", joined)
            self.assertIn("changes/mentions descartado", joined)
            self.assertIn("evento messaging encolado", joined)
            self.assertIn("mid_msg_1", joined)
            self.assertIn("evento standby descartado", joined)
            self.assertIn("evento standby encolado", joined)
            self.assertIn("mid_stby_1", joined)

    async def test_fetch_dm_messages_logs_clean_warning_on_zero_threads_and_standard_access(self) -> None:
        async def _mock_get_empty(url: str, params: dict | None = None):
            if "/me/accounts" in url:
                return httpx.Response(200, json={"data": []}, request=httpx.Request("GET", url))
            return httpx.Response(200, json={"data": []}, request=httpx.Request("GET", url))

        mock_client = MagicMock()
        mock_client.get = AsyncMock(side_effect=_mock_get_empty)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=mock_client)
        cm.__aexit__ = AsyncMock(return_value=False)

        with patch("meta_publisher.httpx.AsyncClient", return_value=cm), self.assertLogs(
            meta_publisher.logger, level="WARNING"
        ) as logs_empty:
            msgs, threads_count, err = await meta_publisher.fetch_instagram_dm_messages_detailed(
                ig_user_id="ig-123",
                access_token="tok",
            )
        self.assertEqual(msgs, [])
        self.assertEqual(threads_count, 0)
        self.assertIsNone(err)
        self.assertIn("has_keyword_cta", "\n".join(logs_empty.output))

        async def _mock_get_perm_err(url: str, params: dict | None = None):
            if "/me/accounts" in url:
                return httpx.Response(200, json={"data": []}, request=httpx.Request("GET", url))
            return httpx.Response(
                403,
                json={"error": {"message": "Requires instagram_manage_messages", "code": 200}},
                request=httpx.Request("GET", url),
            )

        mock_client_err = MagicMock()
        mock_client_err.get = AsyncMock(side_effect=_mock_get_perm_err)
        cm_err = MagicMock()
        cm_err.__aenter__ = AsyncMock(return_value=mock_client_err)
        cm_err.__aexit__ = AsyncMock(return_value=False)

        with patch("meta_publisher.httpx.AsyncClient", return_value=cm_err), self.assertLogs(
            meta_publisher.logger, level="WARNING"
        ) as logs_err:
            msgs2, threads2, err2 = await meta_publisher.fetch_instagram_dm_messages_detailed(
                ig_user_id="ig-123",
                access_token="tok",
            )
        self.assertEqual(msgs2, [])
        self.assertEqual(threads2, 0)
        self.assertIn("instagram_manage_messages", err2 or "")
        self.assertIn("Acceso Estándar", "\n".join(logs_err.output))


class TestBrandVoiceAndManualMaestroAlignment(unittest.TestCase):
    def test_brand_voice_context_and_closing_normalization(self) -> None:
        self.assertEqual(
            gemini_agent.MANDATORY_CAPTION_CLOSING,
            "Recuerda, tu comida, tu mejor medicina.",
        )
        for instr in (
            gemini_agent.PROPOSAL_SYSTEM_INSTRUCTION,
            gemini_agent.REVISION_SYSTEM_INSTRUCTION,
            gemini_agent.TRENDS_IDEAS_SYSTEM_INSTRUCTION,
        ):
            self.assertIn("Manuel de Jesús Martínez", instr)
            self.assertIn("Reto 3S Nel", instr)
            self.assertIn("Eje Intestino-Cerebro", instr)
            self.assertIn("7:00 AM", instr)

        legacy_colon_cap, _ = gemini_agent._enforce_caption_and_hashtags(
            "Texto educativo corto.\n\nRecuerda: tu comida, tu mejor medicina.",
            "#Salud #Metabolismo",
        )
        self.assertTrue(legacy_colon_cap.endswith("Recuerda, tu comida, tu mejor medicina."))
        self.assertEqual(legacy_colon_cap.lower().count("tu comida, tu mejor medicina"), 1)

        comma_cap, _ = gemini_agent._enforce_caption_and_hashtags(
            "Texto educativo corto.\n\nRecuerda, tu comida, tu mejor medicina.",
            "#Salud #Metabolismo",
        )
        self.assertEqual(comma_cap.lower().count("tu comida, tu mejor medicina"), 1)

    def test_ig_reply_and_script_pass_brand_voice_system_instruction(self) -> None:
        fake_reply_res = gemini_agent.IgReplySuggestions(
            intent_summary="Consulta de precios",
            options=["¡Hola! La Consulta 1 a 1 está en $60 USD lanzamiento."],
        )
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=fake_reply_res,
            text="",
        )
        with patch.object(
            gemini_agent,
            "_resolve_client_and_model",
            return_value=(fake_client, "gemini-2.5-flash"),
        ):
            res = gemini_agent.generate_ig_reply_suggestions(
                interaction_type="DM",
                sender_label="@maria",
                message_text="¿Cuánto cuesta la consulta?",
            )
        self.assertEqual(len(res.options), 1)
        cfg = fake_client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(cfg.system_instruction, gemini_agent.NEL_BRAND_VOICE_CONTEXT)

        fake_script_res = gemini_agent.VideoScriptResult(
            title="Luz solar al amanecer",
            format_type="MAIN",
            hook_0_3s="A mis 60 años hago esto cada mañana.",
            body_3_45s="La luz solar sincroniza tu biología circadiana.",
            cta_45_60s="Comenta LUZ. Recuerda, tu comida, tu mejor medicina. M.",
            recording_notes="Luz natural frente a cámara.",
            caption="La luz del amanecer regula tus hormonas.",
            hashtags="#BiologiaCircadiana #Salud #Habitos #Energia #NelHealthCoach",
        )
        fake_client.models.generate_content.reset_mock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=fake_script_res,
            text="",
        )
        with patch.object(
            gemini_agent,
            "_resolve_client_and_model",
            return_value=(fake_client, "gemini-2.5-flash"),
        ):
            script_out = gemini_agent.generate_video_script("Luz solar")
        self.assertTrue(
            script_out.caption.endswith("Recuerda, tu comida, tu mejor medicina.")
        )
        cfg_script = fake_client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(cfg_script.system_instruction, gemini_agent.NEL_BRAND_VOICE_CONTEXT)


class TestTelegramDmDisplayEditAndLearningLoop(unittest.IsolatedAsyncioTestCase):
    async def test_edit_dm_button_updates_proposal_records_learning_and_feeds_next_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bot_ctrl, mock_tg_bot = _make_bot(tmp)
            proposal = _sample_proposal()
            from telegram_bot import ProposalSession

            session = ProposalSession(
                proposal_id="p_dm_1",
                month_folder_id="month_1",
                file_metadata={"id": "f1", "name": "glucosa.mp4", "mimeType": "video/mp4"},
                guidelines_text="=== PAUTAS DEL MES ===",
                proposal=proposal,
                initial_dm_message=proposal.dm_message,
            )
            bot_ctrl.pending_proposals["p_dm_1"] = session

            # Card HTML shows the DM message and keyboard includes the edit DM button
            card_html = bot_ctrl._format_session_html(session)
            self.assertIn("Mensaje DM automático:", card_html)
            self.assertIn("¿Qué horario te cuesta más cuidar en tus comidas?", card_html)
            kb = bot_ctrl._build_session_keyboard(session)
            cb_data = [btn.callback_data for row in kb.inline_keyboard for btn in row]
            self.assertIn("edit_dm:p_dm_1", cb_data)

            # Admin taps "✉️ Editar mensaje DM"
            query = MagicMock()
            query.data = "edit_dm:p_dm_1"
            query.answer = AsyncMock()
            query.message = MagicMock()
            query.message.reply_text = AsyncMock()
            update_cb = SimpleNamespace(
                effective_chat=SimpleNamespace(id=1001),
                effective_user=SimpleNamespace(id=1001, username="manuel", full_name="Manuel"),
                callback_query=query,
            )
            await bot_ctrl.handle_callback(update_cb, SimpleNamespace())
            self.assertEqual(bot_ctrl.awaiting_dm_edit_by_chat.get(1001), "p_dm_1")

            # Admin replies with exact DM text
            msg = MagicMock()
            msg.text = "¡Hola! Qué gusto saludarte 💚 ¿En qué comida del día sientes más ansiedad por dulce?"
            msg.reply_text = AsyncMock()
            update_txt = SimpleNamespace(
                effective_chat=SimpleNamespace(id=1001),
                effective_user=SimpleNamespace(id=1001, username="manuel", full_name="Manuel"),
                effective_message=msg,
            )
            await bot_ctrl.handle_admin_text(update_txt, SimpleNamespace())

            self.assertIn(
                "¡Hola! Qué gusto saludarte 💚 ¿En qué comida del día sientes más ansiedad por dulce?",
                session.proposal.dm_message,
            )
            self.assertIn("https://nelhealthcoach.com", session.proposal.dm_message)
            mem = drive_service.get_dm_learning_memory(bot_ctrl.settings.state_file_path)
            self.assertEqual(len(mem["examples"]), 1)
            self.assertIn("ansiedad por dulce", mem["examples"][0]["approved_dm"])

            # Subsequent proposal generation passes learned DM style context to Gemini
            captured_dm_ctx: list[str] = []

            def _fake_generate(*args, **kwargs):
                # 11th positional arg or keyword arg `dm_learning_context`
                dm_ctx = kwargs.get("dm_learning_context")
                if dm_ctx is None and len(args) >= 11:
                    dm_ctx = args[10]
                captured_dm_ctx.append(str(dm_ctx or ""))
                return _sample_proposal(short_title="Nuevo video")

            with patch("telegram_bot.fetch_social_trends_brief", return_value="Tendencia"), patch(
                "telegram_bot.download_drive_file_to_temp",
                side_effect=RuntimeError("skip download"),
            ), patch(
                "telegram_bot.generate_post_proposal",
                side_effect=_fake_generate,
            ):
                await bot_ctrl.propose_pending_files(
                    month_folder_id="month_1",
                    pending_files=[{"id": "f2", "name": "nuevo.mp4", "mimeType": "video/mp4"}],
                    guidelines_text="=== PAUTAS DEL MES ===",
                )

            self.assertEqual(len(captured_dm_ctx), 1)
            self.assertIn("ansiedad por dulce", captured_dm_ctx[0])

    async def test_rejecting_suggested_pdf_removes_pdf_link_and_keeps_website_cta(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bot_ctrl, _ = _make_bot(tmp)
            pdf_url = "https://drive.google.com/file/d/pdf_guia_1/view"
            proposal = _sample_proposal(
                target_link=pdf_url,
                dm_message=(
                    "¡Hola! 💚 Aquí tienes tu guía en PDF:\n"
                    f"{pdf_url}\n\n"
                    "✨ Te invito a visitar nuestra página:\nhttps://nelhealthcoach.com"
                ),
            )
            from telegram_bot import ProposalSession

            session = ProposalSession(
                proposal_id="p_no_pdf",
                month_folder_id="month_1",
                file_metadata={"id": "f1", "name": "glucosa.mp4", "mimeType": "video/mp4"},
                guidelines_text="=== PAUTAS DEL MES ===",
                proposal=proposal,
                initial_dm_message=proposal.dm_message,
            )
            bot_ctrl.pending_proposals["p_no_pdf"] = session
            bot_ctrl.awaiting_dm_edit_by_chat[1001] = "p_no_pdf"

            msg = MagicMock()
            msg.text = "¡Hola! 💚 Gracias por comentar GLUCOSA. Cuéntame qué hábito quieres mejorar."
            msg.reply_text = AsyncMock()
            update_txt = SimpleNamespace(
                effective_chat=SimpleNamespace(id=1001),
                effective_user=SimpleNamespace(id=1001, username="manuel", full_name="Manuel"),
                effective_message=msg,
            )
            await bot_ctrl.handle_admin_text(update_txt, SimpleNamespace())

            self.assertEqual(session.proposal.target_link, "https://nelhealthcoach.com")
            self.assertNotIn(pdf_url, session.proposal.dm_message)
            self.assertIn("https://nelhealthcoach.com", session.proposal.dm_message)

            # Also verify revise_post_proposal deterministic PDF-rejection guard
            fake_rev = gemini_agent.RevisionResult(
                ai_assessment="ALTERNATIVE_SUGGESTED",
                reasoning_message="Prueba",
                proposal=proposal,  # Simula IA olvidando limpiar el PDF
            )
            fake_resp = SimpleNamespace(parsed=fake_rev, text="")
            fake_client = MagicMock()
            fake_client.models.generate_content.return_value = fake_resp
            with patch.object(
                gemini_agent,
                "_resolve_client_and_model",
                return_value=(fake_client, "gemini-2.5-flash"),
            ):
                res = gemini_agent.revise_post_proposal(
                    guidelines_text="=== PAUTAS ===",
                    file_metadata={"id": "f1", "name": "glucosa.mp4", "mimeType": "video/mp4"},
                    previous_proposal=proposal,
                    feedback="No envíes esa guía PDF en este post",
                )
            self.assertEqual(res.ai_assessment, "ACCEPTED")
            self.assertEqual(res.proposal.target_link, "https://nelhealthcoach.com")
            self.assertNotIn(pdf_url, res.proposal.dm_message)
            self.assertIn("https://nelhealthcoach.com", res.proposal.dm_message)

    def test_keyword_frequency_note_limits_to_once_per_week_and_requires_non_copy_dm(self) -> None:
        now = datetime(2026, 12, 10, 12, 0)
        doc_with_recent_dm = (
            "=== PAUTAS DEL MES ===\n"
            "08. MITO ELECTROLITOS CAROS post carrusel\n"
            "Fecha: Jueves 10/12/2026\n"
            "Horario: 07:30 hrs\n"
            "DM automático: Sí (palabra clave: SUERO)\n"
        )
        note_hit = gemini_agent._build_keyword_frequency_note(doc_with_recent_dm, now)
        self.assertIn("LÍMITE SEMANAL ALCANZADO", note_hit)
        self.assertIn("has_keyword_cta = false", note_hit)

        doc_without_recent_dm = (
            "=== PAUTAS DEL MES ===\n"
            "01. Apertura\n"
            "Fecha: Lunes 02/11/2026\n"
            "Horario: 07:30 hrs\n"
            "DM automático: Sí (palabra clave: SALUD)\n"
        )
        note_open = gemini_agent._build_keyword_frequency_note(doc_without_recent_dm, now)
        self.assertIn("MÁX. ~1 POR SEMANA", note_open)
        self.assertIn("NO calquen ni repitan el caption", note_open)


class TestAutomatedCommentHandling(unittest.IsolatedAsyncioTestCase):
    def test_emoji_detection_and_deterministic_fallback(self) -> None:
        self.assertTrue(gemini_agent.is_emoji_or_reaction_only("👏👏👍"))
        self.assertTrue(gemini_agent.is_emoji_or_reaction_only("  @amigo ❤️🔥  "))
        self.assertTrue(gemini_agent.is_emoji_or_reaction_only("jajaja 😂"))
        self.assertTrue(gemini_agent.is_emoji_or_reaction_only("Fu🔥😂"))
        self.assertFalse(gemini_agent.is_emoji_or_reaction_only("Hola me gustaría saber más"))
        self.assertFalse(gemini_agent.is_emoji_or_reaction_only("Gracias"))

        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="👏👏", api_key=""
                ).category,
                "EMOJI_ONLY",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="Hola me gustaría tener más información", api_key=""
                ).category,
                "GENERAL_INFO",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="¿Dónde se encuentran ubicados?", api_key=""
                ).category,
                "LOCATION_INQUIRY",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="¿Cuánto cuesta la consulta y qué horarios tienen?", api_key=""
                ).category,
                "PLANS_INQUIRY",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="¿Qué me aconsejas para dormir mejor?", api_key=""
                ).category,
                "ADVICE_INQUIRY",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="¿Me puedes ayudar con mis análisis de laboratorio?", api_key=""
                ).category,
                "ADVICE_INQUIRY",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="Muchas gracias por el video!", api_key=""
                ).category,
                "THANKS",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="Felicitaciones Manuel, excelente!", api_key=""
                ).category,
                "PRAISE",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="Estoy contigo amigo, totalmente de acuerdo!", api_key=""
                ).category,
                "COMMUNITY_AGREEMENT",
            )
            self.assertEqual(
                gemini_agent.classify_ig_comment_for_automation(
                    comment_text="Ya pagué mi consulta pero no me llegó el correo", api_key=""
                ).category,
                "SPECIFIC_QUESTION",
            )

    async def test_emoji_only_comment_likes_without_reply_or_telegram_notification(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa = tmp / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            settings = _make_settings(tmp, sa)

            interaction_cb = AsyncMock()
            with patch.object(
                instagram_webhook, "_like_comment", new=AsyncMock(return_value=True)
            ) as mock_like, patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply, patch.object(
                instagram_webhook, "_send_private_dm", new=AsyncMock(return_value=True)
            ) as mock_dm:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="cmt_emoji_1",
                    media_id="media_any",
                    comment_text="👏👏👍",
                    username="laura_fit",
                    from_id="u1",
                    interaction_callback=interaction_cb,
                )

            mock_like.assert_awaited_once()
            mock_reply.assert_not_awaited()
            mock_dm.assert_not_awaited()
            interaction_cb.assert_not_awaited()
            self.assertTrue(drive_service.is_comment_processed("cmt_emoji_1", settings.state_file_path))

            # GIF / sticker comments arrive with empty text and should follow the exact same silent like flow
            interaction_cb_gif = AsyncMock()
            with patch.object(
                instagram_webhook, "_like_comment", new=AsyncMock(return_value=True)
            ) as mock_like_gif, patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply_gif:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="cmt_gif_1",
                    media_id="media_any",
                    comment_text="",
                    username="gif_fan",
                    from_id="u_gif",
                    interaction_callback=interaction_cb_gif,
                )
            mock_like_gif.assert_awaited_once()
            mock_reply_gif.assert_not_awaited()
            interaction_cb_gif.assert_not_awaited()
            self.assertTrue(drive_service.is_comment_processed("cmt_gif_1", settings.state_file_path))

            # Verify auto-reply pools avoid repetitive "real" clichés
            for cat_pool in gemini_agent._AUTO_REPLY_POOLS.values():
                for phrase in cat_pool:
                    low = phrase.lower()
                    self.assertNotIn("comida real", low)
                    self.assertNotIn("contenido real", low)
                    self.assertNotIn("nutrición real", low)

    async def test_auto_reply_categories_and_specific_question_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa = tmp / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            settings = _make_settings(tmp, sa)

            cases = [
                ("cmt_info_1", "Hola me gustaría saber más información", "fulano", "GENERAL_INFO", "bio", ""),
                ("cmt_loc_1", "¿Dónde se encuentran?", "sofia_m", "LOCATION_INQUIRY", "california", ""),
                ("cmt_plans_1", "¿Qué horarios y planes de consulta tienen?", "pedro_g", "PLANS_INQUIRY", "planes", ""),
                (
                    "cmt_adv_1",
                    "¿Qué me aconsejas para dormir mejor?",
                    "luis_v",
                    "ADVICE_INQUIRY",
                    "sesión individual",
                    "¡Hola {mention}! Cuidar la luz natural en la mañana y evitar pantallas de noche ayuda mucho ☀️ Pero lo ideal es ver tu caso puntual: entra a la página de nuestra bio y solicita una sesión individual conmigo. ¡Te espero! 💚",
                ),
                ("cmt_thanks_1", "Muchas gracias!", "ana_m", "THANKS", "bio", ""),
                ("cmt_praise_1", "Felicitaciones, excelente contenido!", "carlos", "PRAISE", "gracias", ""),
            ]
            for cid, text, uname, cat, expected_substr, advice_txt in cases:
                interaction_cb = AsyncMock()
                with patch.object(
                    instagram_webhook,
                    "classify_ig_comment_for_automation",
                    return_value=gemini_agent.IgCommentClassification(
                        category=cat, reason="test", advice_reply=advice_txt
                    ),
                ), patch.object(
                    instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
                ) as mock_reply, patch.object(
                    instagram_webhook, "_send_private_dm", new=AsyncMock(return_value=True)
                ) as mock_dm:
                    await instagram_webhook._process_comment_event(
                        settings=settings,
                        comment_id=cid,
                        media_id="media_any",
                        comment_text=text,
                        username=uname,
                        from_id="u2",
                        interaction_callback=interaction_cb,
                    )
                mock_reply.assert_awaited_once()
                sent_reply = mock_reply.await_args.kwargs["reply_text"]
                self.assertIn(f"@{uname}", sent_reply)
                self.assertIn(expected_substr, sent_reply.lower())
                if cat == "PRAISE":
                    self.assertNotIn("bio", sent_reply.lower())
                mock_dm.assert_not_awaited()
                interaction_cb.assert_not_awaited()
                self.assertTrue(drive_service.is_comment_processed(cid, settings.state_file_path))

            # Concrete question MUST still notify Telegram admins without auto-reply
            interaction_cb_q = AsyncMock()
            with patch.object(
                instagram_webhook,
                "classify_ig_comment_for_automation",
                return_value=gemini_agent.IgCommentClassification(
                    category="SPECIFIC_QUESTION", reason="Pregunta concreta de salud"
                ),
            ), patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply_q:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="cmt_concrete_1",
                    media_id="media_any",
                    comment_text="¿Cuánto cuesta la consulta y sirve para hipotiroidismo?",
                    username="elena",
                    from_id="u3",
                    interaction_callback=interaction_cb_q,
                )
            mock_reply_q.assert_not_awaited()
            interaction_cb_q.assert_awaited_once()
            self.assertFalse(drive_service.is_comment_processed("cmt_concrete_1", settings.state_file_path))

            # Community agreement comment ("Toma sol. Duerme bien. CAMINAAAA.") -> like + 1-2 word natural reply, NO Telegram alert
            interaction_cb_comm = AsyncMock()
            with patch.object(
                instagram_webhook,
                "classify_ig_comment_for_automation",
                return_value=gemini_agent.IgCommentClassification(
                    category="COMMUNITY_AGREEMENT", reason="Apoyo", community_reply="¡Exacto! 💪"
                ),
            ), patch.object(
                instagram_webhook, "_like_comment", new=AsyncMock(return_value=True)
            ) as mock_like_comm, patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply_comm:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="cmt_comm_1",
                    media_id="media_any",
                    comment_text="Toma sol. Duerme bien. CAMINAAAA.",
                    username="karemcoro",
                    from_id="u_comm",
                    interaction_callback=interaction_cb_comm,
                )
            mock_like_comm.assert_awaited_once()
            mock_reply_comm.assert_awaited_once()
            self.assertEqual(mock_reply_comm.await_args.kwargs["reply_text"], "¡Exacto! 💪")
            interaction_cb_comm.assert_not_awaited()
            self.assertTrue(drive_service.is_comment_processed("cmt_comm_1", settings.state_file_path))


class TestCommentFollowUpTree(unittest.IsolatedAsyncioTestCase):
    async def test_follow_up_tree_location_in_person_other_country_link_ack_and_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sa = tmp / "sa.json"
            sa.write_text("{}", encoding="utf-8")
            settings = _make_settings(tmp, sa)
            from dataclasses import replace
            settings = replace(settings, gemini_api_key="")

            # Step 1: initial location comment gets stored with reply_text and auto_category
            with patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply_loc:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="c_loc_1",
                    media_id="m_1",
                    comment_text="¿Dónde están ubicados?",
                    username="laura",
                    from_id="u_laura",
                    interaction_callback=AsyncMock(),
                )
            mock_reply_loc.assert_awaited_once()
            parent_rec = drive_service.get_processed_comment_record("c_loc_1", settings.state_file_path)
            self.assertIsNotNone(parent_rec)
            self.assertEqual(parent_rec["auto_category"], "LOCATION_INQUIRY")
            self.assertIn("California", parent_rec["reply_text"])

            # Step 2a: follow-up preferring in-person -> California + WhatsApp + web fallback
            cb_in_person = AsyncMock()
            with patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply_pres:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="c_loc_2",
                    media_id="m_1",
                    comment_text="Prefiero que sea en persona",
                    username="laura",
                    from_id="u_laura",
                    interaction_callback=cb_in_person,
                    parent_id="c_loc_1",
                )
            cb_in_person.assert_not_awaited()
            pres_text = mock_reply_pres.await_args.kwargs["reply_text"]
            self.assertIn("California", pres_text)
            self.assertIn("WhatsApp", pres_text)

            # Step 2b: follow-up from another country -> warm invite to web + WhatsApp if visiting California
            with patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply_country:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="c_country_1",
                    media_id="m_1",
                    comment_text="Soy de México, no estoy en California",
                    username="carlos",
                    from_id="u_carlos",
                    interaction_callback=AsyncMock(),
                    parent_id="c_loc_1",
                )
            country_text = mock_reply_country.await_args.kwargs["reply_text"]
            self.assertIn("WhatsApp", country_text)
            self.assertIn("bio", country_text)

            # Step 2c: follow-up asking where the link is -> LINK_HELP
            with patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply_link:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="c_link_1",
                    media_id="m_1",
                    comment_text="No veo el link en la bio",
                    username="ana",
                    from_id="u_ana",
                    interaction_callback=AsyncMock(),
                    parent_id="c_loc_1",
                )
            self.assertIn("nelhealthcoach.com", mock_reply_link.await_args.kwargs["reply_text"])

            # Step 3: follow-up closing ack ("Ok perfecto, ya entro") -> like + ultra-short reply, no Telegram alert
            cb_ack = AsyncMock()
            with patch.object(
                instagram_webhook, "_like_comment", new=AsyncMock(return_value=True)
            ) as mock_like_ack, patch.object(
                instagram_webhook, "_send_public_reply", new=AsyncMock(return_value=True)
            ) as mock_reply_ack:
                await instagram_webhook._process_comment_event(
                    settings=settings,
                    comment_id="c_ack_1",
                    media_id="m_1",
                    comment_text="Ok perfecto, ya entro",
                    username="laura",
                    from_id="u_laura",
                    interaction_callback=cb_ack,
                    parent_id="c_loc_1",
                )
            mock_like_ack.assert_awaited_once()
            self.assertLessEqual(len(mock_reply_ack.await_args.kwargs["reply_text"].split()), 8)
            ack_rec = drive_service.get_processed_comment_record("c_ack_1", settings.state_file_path)
            self.assertEqual(ack_rec["auto_category"], "FOLLOWUP_ACK")
            cb_ack.assert_not_awaited()

            # Step 4: clinical follow-up escalates to Telegram with parent thread_context attached
            cb_clinical = AsyncMock()
            await instagram_webhook._process_comment_event(
                settings=settings,
                comment_id="c_clin_1",
                media_id="m_1",
                comment_text="Tomo metformina, ¿cómo hago en ese caso?",
                username="laura",
                from_id="u_laura",
                interaction_callback=cb_clinical,
                parent_id="c_loc_1",
            )
            cb_clinical.assert_awaited_once()
            self.assertIn("¿Dónde están ubicados?", cb_clinical.await_args.kwargs["thread_context"])

    async def test_fetch_media_comments_for_polling_collects_unanswered_follow_up_replies(self) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {
            "data": [
                {
                    "id": "top_1",
                    "text": "¿Dónde están ubicados?",
                    "timestamp": now_iso,
                    "from": {"id": "u_follower", "username": "laura"},
                    "replies": {
                        "data": [
                            {
                                "id": "rep_own_1",
                                "text": "Operamos en California y online.",
                                "timestamp": now_iso,
                                "from": {"id": "ig_biz_1", "username": "nelhealthcoach"},
                            },
                            {
                                "id": "rep_follow_1",
                                "text": "Prefiero consulta presencial",
                                "timestamp": now_iso,
                                "from": {"id": "u_follower", "username": "laura"},
                            },
                        ]
                    },
                },
                {
                    "id": "top_2",
                    "text": "Info por favor",
                    "timestamp": now_iso,
                    "from": {"id": "u_2", "username": "pedro"},
                    "replies": {
                        "data": [
                            {
                                "id": "rep_own_2",
                                "text": "Chequea el link en nuestra bio.",
                                "timestamp": now_iso,
                                "from": {"id": "ig_biz_1", "username": "nelhealthcoach"},
                            }
                        ]
                    },
                },
            ]
        }
        mock_resp = MagicMock()
        mock_resp.is_error = False
        mock_resp.json.return_value = payload
        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client.get = AsyncMock(return_value=mock_resp)

        with patch("meta_publisher.httpx.AsyncClient", return_value=mock_client):
            items = await meta_publisher.fetch_media_comments_for_polling(
                media_ids=["m_1"],
                ig_user_id="ig_biz_1",
                access_token="tok",
            )

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["comment_id"], "rep_follow_1")
        self.assertEqual(items[0]["parent_id"], "top_1")
        self.assertIn("Operamos en California y online.", items[0]["thread_context"])


if __name__ == "__main__":
    unittest.main()
