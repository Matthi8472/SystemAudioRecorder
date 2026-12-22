from collections.abc import Sequence
from typing import Any, Protocol

import soundcard as sc


class DeviceError(RuntimeError):
    pass


class NamedDevice(Protocol):
    name: str
    id: str


def pick_device[T: NamedDevice](candidates: Sequence[T], query: str) -> T:
    exact = [d for d in candidates if query in (d.name, d.id)]
    matches = exact or [d for d in candidates if query.casefold() in d.name.casefold()]
    if not matches:
        raise DeviceError(f"No device matches {query!r}")
    if len(matches) > 1:
        names = ", ".join(repr(d.name) for d in matches)
        raise DeviceError(f"{query!r} matches several devices: {names}")
    return matches[0]


def list_microphones() -> list[Any]:
    return list(sc.all_microphones(include_loopback=False))


def list_loopbacks() -> list[Any]:
    return [d for d in sc.all_microphones(include_loopback=True) if d.isloopback]


def default_system_device(query: str | None = None) -> Any:
    if query is not None:
        return pick_device(list_loopbacks(), query)
    try:
        speaker = sc.default_speaker()
    except RuntimeError as exc:
        raise DeviceError("No default playback device found") from exc
    try:
        return sc.get_microphone(id=speaker.id, include_loopback=True)
    except RuntimeError as exc:
        raise DeviceError(f"No loopback device for {speaker.name!r}") from exc


def default_microphone(query: str | None = None) -> Any:
    if query is not None:
        return pick_device(list_microphones(), query)
    try:
        return sc.default_microphone()
    except RuntimeError as exc:
        raise DeviceError("No microphone found") from exc
