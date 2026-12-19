"""Tests for transient error retries in `meta_publisher._publish_container`."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import meta_publisher


def _json_response(status_code: int, payload: dict) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        json=payload,
        request=httpx.Request("POST", "https://graph.facebook.com/v21.0/ig1/media_publish"),
    )


class TestPublishContainerRetries(unittest.IsolatedAsyncioTestCase):
    async def test_retries_on_transient_2207032_and_succeeds(self) -> None:
        transient_resp = _json_response(
            400,
            {
                "error": {
                    "message": "Fatal",
                    "code": -1,
                    "error_subcode": 2207032,
                    "error_user_title": "No se puede crear el contenido multimedia",
                    "error_user_msg": "Error al crear el contenido multimedia. Vuelve a intentarlo.",
                }
            },
        )
        ok_resp = _json_response(200, {"id": "179999999"})

        client = MagicMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(side_effect=[transient_resp, ok_resp])

        with patch("meta_publisher.asyncio.sleep", new=AsyncMock()) as mock_sleep:
            media_id = await meta_publisher._publish_container(
                client=client,
                ig_user_id="ig1",
                creation_id="18116376707179891",
                access_token="tok",
                retry_delays=(5.0, 10.0),
            )

        self.assertEqual(media_id, "179999999")
        self.assertEqual(client.post.await_count, 2)
        mock_sleep.assert_awaited_once_with(5.0)

    async def test_does_not_retry_on_non_transient_error(self) -> None:
        auth_resp = _json_response(
            400,
            {
                "error": {
                    "message": "Invalid OAuth access token.",
                    "code": 190,
                    "error_subcode": 463,
                }
            },
        )

        client = MagicMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(return_value=auth_resp)

        with patch("meta_publisher.asyncio.sleep", new=AsyncMock()) as mock_sleep:
            with self.assertRaises(meta_publisher.MetaPublisherError) as ctx:
                await meta_publisher._publish_container(
                    client=client,
                    ig_user_id="ig1",
                    creation_id="18116376707179891",
                    access_token="tok",
                    retry_delays=(5.0, 10.0),
                )

        self.assertIn("code=190", str(ctx.exception))
        self.assertEqual(client.post.await_count, 1)
        mock_sleep.assert_not_awaited()

    async def test_raises_after_exhausting_transient_retries(self) -> None:
        transient_resp = _json_response(
            400,
            {
                "error": {
                    "message": "Fatal",
                    "code": -1,
                    "error_subcode": 2207032,
                }
            },
        )

        client = MagicMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(return_value=transient_resp)

        with patch("meta_publisher.asyncio.sleep", new=AsyncMock()) as mock_sleep:
            with self.assertRaises(meta_publisher.MetaPublisherError) as ctx:
                await meta_publisher._publish_container(
                    client=client,
                    ig_user_id="ig1",
                    creation_id="18116376707179891",
                    access_token="tok",
                    retry_delays=(5.0, 10.0),
                )

        self.assertIn("subcode=2207032", str(ctx.exception))
        self.assertEqual(client.post.await_count, 3)
        self.assertEqual(mock_sleep.await_count, 2)


class TestContainerPollingTimeoutAndRetries(unittest.IsolatedAsyncioTestCase):
    async def test_wait_for_container_ready_retries_transient_errors(self) -> None:
        transient_500 = _json_response(500, {"error": {"message": "Internal error"}})
        in_progress = _json_response(200, {"status_code": "IN_PROGRESS"})
        finished = _json_response(200, {"status_code": "FINISHED"})

        client = MagicMock(spec=httpx.AsyncClient)
        client.get = AsyncMock(
            side_effect=[
                httpx.ReadTimeout("timed out"),
                transient_500,
                in_progress,
                finished,
            ]
        )

        with patch("meta_publisher.asyncio.sleep", new=AsyncMock()) as mock_sleep:
            await meta_publisher._wait_for_container_ready(
                client=client,
                creation_id="18119958593179891",
                access_token="tok",
                poll_interval=10,
                timeout_seconds=600,
            )

        self.assertEqual(client.get.await_count, 4)
        self.assertEqual(mock_sleep.await_count, 3)

    async def test_wait_for_container_ready_fails_immediately_on_non_transient_4xx(self) -> None:
        bad_token = _json_response(
            400,
            {"error": {"message": "Invalid OAuth access token.", "code": 190}},
        )
        client = MagicMock(spec=httpx.AsyncClient)
        client.get = AsyncMock(return_value=bad_token)

        with patch("meta_publisher.asyncio.sleep", new=AsyncMock()) as mock_sleep:
            with self.assertRaises(meta_publisher.MetaPublisherError) as ctx:
                await meta_publisher._wait_for_container_ready(
                    client=client,
                    creation_id="18119958593179891",
                    access_token="tok",
                    poll_interval=10,
                    timeout_seconds=600,
                )

        self.assertIn("code=190", str(ctx.exception))
        self.assertEqual(client.get.await_count, 1)
        mock_sleep.assert_not_awaited()

    async def test_publish_to_instagram_extends_timeout_for_videos_and_reels(self) -> None:
        cases = [
            ("REELS", False, meta_publisher.DEFAULT_VIDEO_POLL_TIMEOUT_SECONDS),
            ("STORIES", True, meta_publisher.DEFAULT_VIDEO_POLL_TIMEOUT_SECONDS),
            ("IMAGE", False, meta_publisher.DEFAULT_POLL_TIMEOUT_SECONDS),
        ]
        for media_type, is_video, expected_timeout in cases:
            with self.subTest(media_type=media_type, is_video=is_video):
                with (
                    patch("meta_publisher._create_media_container", new=AsyncMock(return_value="c1")),
                    patch("meta_publisher._wait_for_container_ready", new=AsyncMock()) as mock_wait,
                    patch("meta_publisher._publish_container", new=AsyncMock(return_value="m1")),
                    patch("meta_publisher.save_published_media"),
                ):
                    media_id = await meta_publisher.publish_to_instagram(
                        ig_user_id="ig1",
                        access_token="tok",
                        media_url="https://example.com/file.mp4",
                        media_type=media_type,  # type: ignore[arg-type]
                        caption="caption",
                        is_video=is_video,
                    )
                self.assertEqual(media_id, "m1")
                self.assertEqual(
                    mock_wait.await_args.kwargs["timeout_seconds"],
                    expected_timeout,
                )

    async def test_publish_carousel_extends_timeout_only_for_video_items_and_parent(self) -> None:
        mock_client = MagicMock(spec=httpx.AsyncClient)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client.post = AsyncMock(
            side_effect=[
                _json_response(200, {"id": "child_img"}),
                _json_response(200, {"id": "child_vid"}),
                _json_response(200, {"id": "parent_carousel"}),
            ]
        )

        with (
            patch("meta_publisher.httpx.AsyncClient", return_value=mock_client),
            patch("meta_publisher._wait_for_container_ready", new=AsyncMock()) as mock_wait,
            patch("meta_publisher._publish_container", new=AsyncMock(return_value="m_car")),
            patch("meta_publisher.save_published_media"),
        ):
            media_id = await meta_publisher.publish_carousel_to_instagram(
                ig_user_id="ig1",
                access_token="tok",
                media_items=[
                    ("https://example.com/1.jpg", False),
                    ("https://example.com/2.mp4", True),
                ],
                caption="carousel caption",
            )

        self.assertEqual(media_id, "m_car")
        timeouts = [call.kwargs["timeout_seconds"] for call in mock_wait.await_args_list]
        self.assertEqual(
            timeouts,
            [
                meta_publisher.DEFAULT_POLL_TIMEOUT_SECONDS,
                meta_publisher.DEFAULT_VIDEO_POLL_TIMEOUT_SECONDS,
                meta_publisher.DEFAULT_VIDEO_POLL_TIMEOUT_SECONDS,
            ],
        )


if __name__ == "__main__":
    unittest.main()
