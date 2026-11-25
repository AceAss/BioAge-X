"""Minimal SAS XPORT (v5) writer used to build format-faithful NHANES fixtures.

NHANES public-use files are SAS transport files. A reader that only ever saw CSV
fixtures would not prove anything about them, so the tests write real XPT bytes and
read them back through ``pandas.read_sas(format="xport")``, the same call the loader uses.

Only numeric columns are supported (all NHANES variables used by BioAge-X are numeric).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

_CARD = 80


def _card(text: str) -> bytes:
    return text.ljust(_CARD).encode("ascii")[:_CARD]


def _pad_to_cards(raw: bytes) -> bytes:
    rem = len(raw) % _CARD
    return raw + (b" " * (_CARD - rem) if rem else b"")


def ibm_float(x: float) -> bytes:
    """Encode a float as an 8-byte IBM System/360 hexadecimal float; NaN -> SAS missing '.'."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return b"\x2e" + b"\x00" * 7
    if x == 0:
        return b"\x00" * 8
    sign = 0x80 if x < 0 else 0x00
    a = abs(float(x))
    e = int(math.floor(math.log(a, 16))) + 1
    m = a / (16.0 ** e)
    while m >= 1.0:
        m /= 16.0
        e += 1
    while m < 1.0 / 16.0:
        m *= 16.0
        e -= 1
    frac = int(round(m * (1 << 56)))
    if frac >= (1 << 56):
        frac >>= 4
        e += 1
    return bytes([sign | (e + 64)]) + frac.to_bytes(7, "big")


def write_xpt(path: Path | str, df: pd.DataFrame, labels: Optional[Dict[str, str]] = None) -> Path:
    labels = labels or {}
    names = [str(c).upper() for c in df.columns]
    if any(len(n) > 8 for n in names):
        raise ValueError("XPORT v5 variable names are limited to 8 characters.")
    n_vars = len(names)
    stamp = "13APR89:10:20:06"

    out = bytearray()
    out += _card("HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!" + "0" * 30)
    out += _card("SAS     SAS     SASLIB  6.06    bsd4.2" + " " * 16 + stamp)
    out += _card(stamp)
    out += _card("HEADER RECORD*******MEMBER  HEADER RECORD!!!!!!!000000000000000001600000000140")
    out += _card("HEADER RECORD*******DSCRPTR HEADER RECORD!!!!!!!" + "0" * 30)
    out += _card("SAS     DATA    SASDATA 6.06    bsd4.2" + " " * 16 + stamp)
    out += _card(stamp + " " * 16 + "".ljust(40) + "".ljust(8))
    out += _card("HEADER RECORD*******NAMESTR HEADER RECORD!!!!!!!000000" + f"{n_vars:04d}" + "0" * 20)

    namestrs = bytearray()
    pos = 0
    for i, name in enumerate(names):
        lab = labels.get(name, labels.get(df.columns[i], name))
        namestrs += struct.pack(
            ">hhhh8s40s8shhh2s8shhl52s",
            1, 0, 8, i + 1,
            name.ljust(8).encode("ascii"), str(lab)[:40].ljust(40).encode("ascii"),
            b" " * 8, 0, 0, 0, b"\x00\x00", b" " * 8, 0, 0, pos, b"\x00" * 52,
        )
        pos += 8
    out += _pad_to_cards(bytes(namestrs))
    out += _card("HEADER RECORD*******OBS     HEADER RECORD!!!!!!!" + "0" * 30)

    rows = bytearray()
    values = df.to_numpy(dtype=float)
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            rows += ibm_float(values[r, c])
    out += _pad_to_cards(bytes(rows))
    Path(path).write_bytes(bytes(out))
    return Path(path)
