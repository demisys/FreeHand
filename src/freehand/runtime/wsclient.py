"""A WebSocket client for the Responses API's WebSocket mode, standard library only (the runtime runs on Python 3.9
with no packages). Text frames of JSON in both directions; enough of RFC 6455 for that: the handshake, masked client
frames, fragmentation, optional permessage-deflate, ping and close."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import socket
import ssl
import struct
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Callable

try:
    import zlib
except ImportError:  # Optional even on builds with ssl.
    zlib = None

try:
    from .tcp import connect_tcp
except ImportError:  # standalone runtime
    from tcp import connect_tcp

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
FRAGMENT_BYTES = 1024 * 1024
MAX_INFLATED_BYTES = 64 * 1024 * 1024  # One incoming event, not the size of a whole streamed response.
DEFLATE_TAIL = b"\x00\x00\xff\xff"
# Only a quoted parameter can escape either digit with a backslash (RFC 6455 §9.1).
_SERVER_WINDOW_BITS = r'server_max_window_bits\s*=\s*(?:[89]|1[0-5]|"\\?(?:[89]|1\\?[0-5])")'


class HandshakeError(Exception):
    """The server did not switch protocols: *status* and *body* are its HTTP answer."""

    def __init__(self, status: int, body: str, headers: dict[str, str]) -> None:
        super().__init__(f"HTTP {status}")
        self.status, self.body, self.headers = status, body, headers


class Closed(Exception):
    """The connection ended (a close frame, or the socket went away)."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class MessageTooLarge(Exception):
    """A known message limit or an explicit size rejection, not a lost connection."""


class ProtocolError(Closed):
    """A malformed handshake or frame, rather than a transient disconnect."""


def _server_no_context_takeover(extension: str) -> bool:
    """Validate the answer to our one offer. We always reset our writer, but the server may keep its window."""
    name, *params = (part.strip() for part in extension.split(";"))
    if name != "permessage-deflate":
        raise ProtocolError("unexpected WebSocket extension")
    seen = set()
    for param in params:
        key = param.partition("=")[0].strip()
        # A smaller server window is safe with our 15-bit reader. We didn't offer client_max_window_bits.
        if key in seen or not (param in ("client_no_context_takeover", "server_no_context_takeover")
                               or re.fullmatch(_SERVER_WINDOW_BITS, param)):
            raise ProtocolError("invalid permessage-deflate negotiation")
        seen.add(key)
    return "server_no_context_takeover" in seen


def _proxy_for(scheme: str, host: str) -> str | None:
    """Return an HTTP(S) proxy URL for *host* when configured and not bypassed by NO_PROXY."""
    if not host or host in ("127.0.0.1", "localhost", "::1") or urllib.request.proxy_bypass(host):
        return None
    proxies = urllib.request.getproxies()
    http_scheme = "https" if scheme in ("wss", "https") else "http"
    proxy = proxies.get(http_scheme) or proxies.get("http")
    return proxy if proxy and proxy.startswith(("http://", "https://")) else None


def _connect(host: str, port: int, scheme: str, timeout: float,
             on_socket: Callable[[socket.socket], Any] | None = None,
             check_cancel: Callable[[], None] | None = None) -> socket.socket:
    proxy_url = _proxy_for(scheme, host)
    if not proxy_url:
        raw = connect_tcp((host, port), timeout, check_cancel=check_cancel)
        if on_socket is not None:
            on_socket(raw)
        return raw
    p = urllib.parse.urlparse(proxy_url)
    phost, pport = p.hostname or "", p.port or (443 if p.scheme == "https" else 8080)
    raw = connect_tcp((phost, pport), timeout, check_cancel=check_cancel)
    if on_socket is not None:
        on_socket(raw)
    if p.scheme == "https":
        raw = ssl.create_default_context().wrap_socket(raw, server_hostname=phost)
        if on_socket is not None:
            on_socket(raw)
    authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    req = [f"CONNECT {authority} HTTP/1.1", f"Host: {authority}"]
    if p.username is not None:
        creds = f"{urllib.parse.unquote(p.username)}:{urllib.parse.unquote(p.password or '')}".encode("utf-8")
        req.append("Proxy-Authorization: Basic " + base64.b64encode(creds).decode("ascii"))
    raw.sendall(("\r\n".join(req) + "\r\n\r\n").encode("utf-8"))
    buf = b""
    while not buf.endswith(b"\r\n\r\n"):
        # Read 1 byte at a time so we never consume tunnel payload bytes past the CONNECT header boundary.
        chunk = raw.recv(1)
        if not chunk:
            raw.close()
            raise Closed("the proxy closed during CONNECT")
        buf += chunk
        if len(buf) > 65536:
            raw.close()
            raise ProtocolError("proxy CONNECT response too large")
    first = buf.split(b"\r\n", 1)[0].decode("latin-1")
    parts = first.split()
    code = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    if code != 200:
        raw.close()
        raise HandshakeError(code or 502, first, {})
    return raw


class WebSocket:
    def __init__(self, url: str, headers: dict[str, str], timeout: float = 1800.0,
                 handshake_timeout: float = 15.0,
                 on_socket: Callable[[socket.socket], Any] | None = None,
                 check_cancel: Callable[[], None] | None = None, *,
                 fragmentation: bool = False, compression: bool = False) -> None:
        u = urllib.parse.urlparse(url)
        secure = u.scheme in ("wss", "https")
        host, port = u.hostname or "", u.port or (443 if secure else 80)
        ht = min(timeout, handshake_timeout)
        raw = _connect(host, port, u.scheme, ht, on_socket=on_socket, check_cancel=check_cancel)
        self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host) if secure else raw
        if secure and on_socket is not None:
            on_socket(self.sock)
        self.sock.settimeout(ht)
        self._send_lock = threading.Lock()
        self._buf = b""
        self.last_json_bytes: int | None = None
        self.last_payload_bytes = self.last_frames = 0
        self._fragmentation = fragmentation
        self.compression: str | None = None
        if compression and zlib is None:
            self.compression = "unavailable"
            compression = False
        self._reset_inflater = False
        self._inflater: Any = None
        self.closed = False
        try:
            key = base64.b64encode(os.urandom(16)).decode()
            path = (u.path or "/") + (f"?{u.query}" if u.query else "")
            lines = [f"GET {path} HTTP/1.1", f"Host: {u.netloc}", "Upgrade: websocket", "Connection: Upgrade",
                     f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13"]
            if compression:
                self.compression = "declined"
                lines.append("Sec-WebSocket-Extensions: permessage-deflate; client_no_context_takeover")
            lines += [f"{k}: {v}" for k, v in headers.items()]
            self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8"))
            while b"\r\n\r\n" not in self._buf:
                chunk = self.sock.recv(65536)
                if not chunk:
                    raise Closed("the connection closed during the handshake")
                self._buf += chunk
            head, _, self._buf = self._buf.partition(b"\r\n\r\n")
            first, *rest = head.decode("latin-1").split("\r\n")
            got = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in rest)}
            status = int(first.split()[1]) if len(first.split()) > 1 and first.split()[1].isdigit() else 0
            if status != 101:
                body = self._buf
                want = int(got.get("content-length") or 0)
                while len(body) < want:
                    chunk = self.sock.recv(65536)
                    if not chunk:
                        break
                    body += chunk
                self.close()
                raise HandshakeError(status, body.decode("utf-8", "replace"), got)
            accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
            if got.get("sec-websocket-accept") != accept:
                self.close()
                raise ProtocolError("the server's handshake did not match")
            if "sec-websocket-extensions" in got:
                if not compression or sum(h.partition(":")[0].strip().lower() == "sec-websocket-extensions"
                                          for h in rest) != 1:
                    raise ProtocolError("unexpected WebSocket extensions")
                self._reset_inflater = _server_no_context_takeover(got["sec-websocket-extensions"])
                self.compression = "permessage-deflate"
            limit = got.get("x-codex-websocket-max-message-bytes", "")
            self.max_message_bytes = (int(limit) or None) if re.fullmatch(r"[0-9]{1,19}", limit) else None
            self.sock.settimeout(timeout)
        except BaseException:
            self.close()
            raise

    @property
    def deflate(self) -> bool:
        return self.compression == "permessage-deflate"

    def send_json(self, obj: Any) -> int:
        payload = json.dumps(obj).encode("utf-8")
        self.last_json_bytes = len(payload)
        if self.max_message_bytes is not None and len(payload) > self.max_message_bytes:
            raise MessageTooLarge(f"WebSocket message of {len(payload)} bytes exceeds limit {self.max_message_bytes}.")
        self._send(0x1, payload)
        return len(payload)

    def _send(self, opcode: int, data: bytes) -> None:
        # Keep a concurrent steer out of the middle of a fragmented message.
        with self._send_lock:
            if self.closed:
                raise Closed("the connection is closed")
            if opcode != 0x1:
                self._send_frame(0x80 | opcode, data)  # Control frames are never compressed or split.
                return
            if self.deflate:
                encoder = zlib.compressobj(wbits=-15)
                # RFC 7692 omits the sync-flush tail and sets RSV1 only on the first frame.
                data = encoder.compress(data) + encoder.flush(zlib.Z_SYNC_FLUSH)[:-len(DEFLATE_TAIL)]
                opcode |= 0x40
            step = FRAGMENT_BYTES if self._fragmentation else len(data)
            frames = 0
            for start in range(0, len(data), step):
                end = start + step
                self._send_frame(opcode | (0x80 if end >= len(data) else 0), data[start:end])
                opcode = 0  # continuation
                frames += 1
            self.last_payload_bytes, self.last_frames = len(data), frames

    def _send_frame(self, flags: int, data: bytes) -> None:
        n, mask = len(data), os.urandom(4)
        if n < 126:
            head = struct.pack("!BB", flags, 0x80 | n)
        elif n < 65536:
            head = struct.pack("!BBH", flags, 0x80 | 126, n)
        else:
            head = struct.pack("!BBQ", flags, 0x80 | 127, n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data)) if n < 4096 else _mask(data, mask)
        self.sock.sendall(head + mask + masked)

    def _inflate(self, data: bytes, limit: int) -> bytes:
        if self._inflater is None:
            self._inflater = zlib.decompressobj(-15)
        inflater = self._inflater
        try:
            decoded = inflater.decompress(data, limit + 1)
            if len(decoded) > limit:
                raise ProtocolError("compressed WebSocket message exceeds decompression limit")
            if inflater.eof:
                # Only an empty stored block header may follow BFINAL. Both its final bit and the five
                # alignment bits are immaterial; only BTYPE must be zero (RFC 1951 §3.2.4).
                if len(inflater.unused_data) != 1 or inflater.unused_data[0] & 0x06:
                    raise ProtocolError("invalid compressed WebSocket message ending")
            else:
                # Truncated data can consume the flush tail as output, or leave zlib mid-block.
                # Probe the boundary on a copy so we don't finish the server's takeover context.
                if inflater.decompress(DEFLATE_TAIL, 1) or inflater.unused_data:
                    raise ProtocolError("invalid compressed WebSocket flush")
                if not inflater.eof:
                    probe = inflater.copy()
                    if probe.decompress(b"\x01" + DEFLATE_TAIL, 1) or not probe.eof or probe.unused_data:
                        raise ProtocolError("incomplete compressed WebSocket message")
        except zlib.error:
            raise ProtocolError("invalid compressed WebSocket message") from None
        if self._reset_inflater or inflater.eof:
            self._inflater = None
        return decoded

    def _read(self, n: int, deadline: float | None = None) -> bytes:
        while len(self._buf) < n:
            if deadline is not None:
                self.sock.settimeout(max(0.001, deadline - time.monotonic()))
            chunk = self.sock.recv(65536)
            if not chunk:
                raise Closed("the connection closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def ready(self) -> bool:
        """Before reuse, rule out a half-open connection and stray events from the last request.
        A failed probe (including a partial frame) means discard, never resume reading this stream."""
        timeout = self.sock.gettimeout()
        limit = min(timeout, 3.0) if timeout is not None else 3.0
        deadline = time.monotonic() + limit
        nonce = os.urandom(8)
        try:
            self.sock.settimeout(limit)
            self._send(0x9, nonce)
            while time.monotonic() < deadline:
                frame, size = self._read(2, deadline)
                if frame not in (0x89, 0x8A) or size > 125:   # only unmasked, complete ping/pong frames
                    return False
                data = self._read(size, deadline)
                if frame == 0x8A:
                    return data == nonce and not self._buf
                self._send(0xA, data)
            return False
        finally:
            self.sock.settimeout(timeout)

    def pending_rejection(self) -> int | dict[str, Any] | None:
        """A broken pipe can hide a close or error already sent by the server. This socket is being
        discarded: never wait for more data, answer pings or accept output from a failed upload."""
        budget = 65536
        buf = bytearray(self._buf[:budget])
        try:
            self.sock.setblocking(False)
            while len(buf) < budget:
                chunk = self.sock.recv(budget - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
        except OSError:
            pass  # Even after a reset we may have buffered the reply.
        pos = 0
        text_frames = (0x81, 0xC1) if self.deflate else (0x81,)
        remaining = budget
        while pos + 2 <= len(buf):
            frame, size = buf[pos:pos + 2]
            pos += 2
            # Only complete, unmasked text and control frames that fit the scan budget.
            if frame in text_frames and size == 126 and pos + 2 <= len(buf):
                size = struct.unpack_from("!H", buf, pos)[0]
                pos += 2
            elif frame not in (*text_frames, 0x88, 0x89, 0x8A) or size > 125:
                break
            end = pos + size
            if end > len(buf):
                break
            if frame == 0x88:
                return struct.unpack_from("!H", buf, pos)[0] if size >= 2 else None
            if frame in text_frames:
                try:
                    data = bytes(buf[pos:end])
                    if frame == 0xC1:
                        data = self._inflate(data, remaining)
                        remaining -= len(data)
                    event = json.loads(data.decode("utf-8"))
                except (ProtocolError, ValueError, RecursionError):
                    break
                kind = event.get("type") if isinstance(event, dict) else None
                if kind in ("error", "response.failed"):
                    return event
                if not isinstance(kind, str) or kind.startswith("response."):
                    break
            pos = end
        return None

    def recv_json(self) -> Any:
        message = bytearray()
        opcode = 0
        compressed = False
        while True:
            b1, b2 = self._read(2)
            op = b1 & 0x0F
            if b1 & 0x30 or (b1 & 0x40 and (not self.deflate or op not in (1, 2))):
                raise ProtocolError("unexpected WebSocket extension bits")
            if op in (0x1, 0x2) and not opcode:
                opcode = op
                compressed = bool(b1 & 0x40)
            elif op not in (0x8, 0x9, 0xA) and (op != 0 or not opcode):
                raise ProtocolError("unexpected WebSocket fragment")
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read(8))[0]
            if op >= 8 and (n > 125 or not b1 & 0x80):
                raise ProtocolError("invalid WebSocket control frame")
            if compressed and op < 8 and len(message) + n > MAX_INFLATED_BYTES:
                raise ProtocolError("compressed WebSocket message too large")
            mask = self._read(4) if b2 & 0x80 else b""
            payload = self._read(n)
            if mask:
                payload = _mask(payload, mask)
            if op == 0x9:                         # ping: answer, keep reading
                self._send(0xA, payload)
                continue
            if op == 0xA:
                continue
            if op == 0x8:
                code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 0
                reason = payload[2:].decode("utf-8", "replace")
                raise Closed(f"closed by the server ({code}) {reason}".strip(), code=code or None)
            message.extend(payload)
            if b1 & 0x80:
                # Even a binary event we ignore can advance the server's compression context.
                data = self._inflate(bytes(message), MAX_INFLATED_BYTES) if compressed else message
                return json.loads(data.decode("utf-8")) if opcode == 0x1 else None

    def close(self) -> None:
        with self._send_lock:
            if self.closed:
                return
            self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)      # unblocks a read waiting in another thread
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def _mask(data: bytes, mask: bytes) -> bytes:
    """XOR with the 4-byte mask, a word at a time (a request carries the whole transcript)."""
    n = len(data)
    key = int.from_bytes((mask * (n // 4 + 1))[:n], "big") if n else 0
    return (int.from_bytes(data, "big") ^ key).to_bytes(n, "big") if n else b""
