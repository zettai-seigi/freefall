"""WebSocket connect for lanes that send an API key."""

from __future__ import annotations

from websockets.asyncio.client import connect as _connect


class connect(_connect):
    """websockets' connect without redirects: it would resend the key header,
    then the frames and audio, to whatever host the redirect names. The HTTP
    lanes do not follow redirects either."""

    def process_redirect(self, exc: Exception) -> Exception | str:
        return exc
