"""Live capture from a TI DCA1000 capture board over Ethernet (UDP).

First principles
----------------
The DCA1000 FPGA streams raw ADC words to the PC as UDP packets on port 4098.
Each packet is

    bytes 0-3   packet sequence number   (uint32, little-endian, starts at 1)
    bytes 4-9   byte count               (uint48, little-endian): how many ADC
                bytes were sent *before* this packet
    bytes 10-   ADC payload              (signed 16-bit words, typically 1456 bytes)

So every packet says exactly where its payload belongs in the endless ADC byte
stream. Frames are consecutive fixed-size slices of that stream
(``n_samples * n_chirps * n_tx * n_rx * 2 words * 2 bytes``). The assembler
here writes each payload at its byte offset, so frames are rebuilt correctly
even when a frame boundary falls in the middle of a packet; packets lost on the
network leave zero-filled gaps and are counted per frame.

Commands go to the FPGA on port 4096 as ``5A A5 | code (uint16 LE) | length
(uint16 LE) | body | AA EE``. Starting the radar itself (chirp configuration)
is done with TI's tools (mmWave Studio or the DCA1000EVM CLI); this module
handles the data path and the basic FPGA commands.

Protocol details were checked against OpenRadar's ``mmwave/dataloader/adc.py``
(Apache-2.0); this is an independent implementation that reads the ADC words
as signed integers and assembles frames by byte offset.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from .datasets import organize_ti_frame

DATA_PORT = 4098
CONFIG_PORT = 4096
HEADER_BYTES = 10

CMD = {
    "reset_fpga": 0x01,
    "reset_ar_device": 0x02,
    "config_fpga": 0x03,
    "config_eeprom": 0x04,
    "record_start": 0x05,
    "record_stop": 0x06,
    "system_connect": 0x09,
    "config_packet_data": 0x0B,
    "read_fpga_version": 0x0E,
}


def parse_packet(data: bytes) -> tuple[int, int, bytes]:
    """``(sequence_number, byte_offset, payload)`` of one DCA1000 data packet."""
    seq = struct.unpack_from("<I", data, 0)[0]
    offset = int.from_bytes(data[4:10], "little")
    return seq, offset, data[HEADER_BYTES:]


def make_packet(seq: int, offset: int, payload: bytes) -> bytes:
    """Build a data packet (used by the simulated FPGA in tests)."""
    return struct.pack("<I", seq) + int(offset).to_bytes(6, "little") + payload


def make_command(name: str, body: bytes = b"") -> bytes:
    """Build an FPGA command message."""
    return b"\x5a\xa5" + struct.pack("<HH", CMD[name], len(body)) + body + b"\xaa\xee"


@dataclass
class FrameAssembler:
    """Rebuild fixed-size frames from (byte_offset, payload) pieces.

    Frame k covers stream bytes ``[k * frame_bytes, (k+1) * frame_bytes)``. A
    frame is emitted once a piece beyond its end arrives (later packets mean
    earlier ones are either here or lost), together with the number of payload
    bytes that never arrived.
    """

    frame_bytes: int
    _frames: dict = field(default_factory=dict)  # k -> [bytearray, received_bytes]
    _emitted: int = -1

    def add(self, offset: int, payload: bytes) -> list[tuple[int, bytes, int]]:
        pos, out = offset, []
        view = memoryview(payload)
        while len(view):
            k, start = divmod(pos, self.frame_bytes)
            take = min(len(view), self.frame_bytes - start)
            if k > self._emitted:
                buf = self._frames.setdefault(k, [bytearray(self.frame_bytes), 0])
                buf[0][start : start + take] = view[:take]
                buf[1] += take
            view, pos = view[take:], pos + take
        newest = (offset + len(payload) - 1) // self.frame_bytes
        for k in sorted(self._frames):
            if k < newest or self._frames[k][1] >= self.frame_bytes:
                buf, got = self._frames.pop(k)
                if k > self._emitted:
                    out.append((k, bytes(buf), self.frame_bytes - got))
                    self._emitted = k
        return out


class DCA1000Stream:
    """Receive frames from a DCA1000 over UDP.

    Parameters describe the chirp configuration set in TI's tools. ``host_ip``
    is this computer's address on the capture network (TI default
    192.168.33.30), ``fpga_ip`` the board's (192.168.33.180).

    Example::

        with DCA1000Stream(n_samples=256, n_chirps=128, n_rx=4, n_tx=3, layout="physical") as cap:
            for frame_index, cube, lost_bytes in cap.frames():
                result = pipeline.process(cube)
    """

    def __init__(
        self,
        n_samples: int,
        n_chirps: int,
        n_rx: int = 4,
        n_tx: int = 1,
        layout: str = "virtual",
        host_ip: str = "192.168.33.30",
        fpga_ip: str = "192.168.33.180",
        data_port: int = DATA_PORT,
        config_port: int = CONFIG_PORT,
    ):
        self.shape_args = (n_samples, n_chirps, n_rx, n_tx, layout)
        self.frame_bytes = n_samples * n_chirps * n_rx * n_tx * 2 * 2
        self.fpga = (fpga_ip, config_port)
        self.data_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.data_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 23)
        self.data_sock.bind((host_ip, data_port))
        self.cfg_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cfg_sock.bind((host_ip, config_port))
        self.assembler = FrameAssembler(self.frame_bytes)
        self.last_seq = None
        self.lost_packets = 0

    @property
    def data_address(self):
        return self.data_sock.getsockname()

    def command(self, name: str, body: bytes = b"", timeout: float = 1.0) -> bytes | None:
        """Send an FPGA command and return its reply (None on timeout)."""
        self.cfg_sock.settimeout(timeout)
        self.cfg_sock.sendto(make_command(name, body), self.fpga)
        try:
            return self.cfg_sock.recvfrom(4096)[0]
        except TimeoutError:
            return None

    def frames(self, timeout: float = 1.0, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray, int]]:
        """Yield ``(frame_index, cube, lost_bytes)`` until a timeout or ``max_frames``."""
        self.data_sock.settimeout(timeout)
        n = 0
        while max_frames is None or n < max_frames:
            try:
                data = self.data_sock.recv(65536)
            except TimeoutError:
                return
            seq, offset, payload = parse_packet(data)
            if self.last_seq is not None and seq > self.last_seq + 1:
                self.lost_packets += seq - self.last_seq - 1
            self.last_seq = seq
            for k, buf, lost in self.assembler.add(offset, payload):
                words = np.frombuffer(buf, dtype="<i2")  # signed: TI ADC is two's complement
                yield k, organize_ti_frame(words, *self.shape_args), lost
                n += 1
                if max_frames is not None and n >= max_frames:
                    return

    def close(self):
        self.data_sock.close()
        self.cfg_sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def simulate_dca1000(frames_int16: list, dest: tuple, packet_bytes: int = 1456, drop: set = frozenset()) -> int:
    """Send frames as a DCA1000 would (to ``dest`` = (ip, port)); returns packets sent.

    ``frames_int16`` are flat int16 arrays in TI order; packets whose sequence
    numbers are in ``drop`` are skipped, to test loss handling.
    """
    stream = b"".join(np.asarray(f, dtype="<i2").tobytes() for f in frames_int16)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sent, seq = 0, 1
    for off in range(0, len(stream), packet_bytes):
        if seq not in drop:
            s.sendto(make_packet(seq, off, stream[off : off + packet_bytes]), dest)
            sent += 1
        seq += 1
    s.close()
    return sent
