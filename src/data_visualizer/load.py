"""Read an uploaded file into a clean DataFrame.

Real-world files are messy, so text files are read as plain strings first and
each column is converted only when nearly all of its values agree on a type.
"""

import csv
import io
import re
from collections import Counter
from pathlib import Path

import pandas as pd

TEXT_TYPES = {".csv", ".tsv", ".txt"}
SUPPORTED = TEXT_TYPES | {".xlsx", ".parquet", ".json"}
DELIMITERS = [",", ";", "\t", "|"]
NA_VALUES = ["-", "—", "n/a", "#n/a", "na", "nan", "none", "null", "?"]

# Share of non-empty values that must convert before a column changes type.
AGREE = 0.95

_SUFFIX = {"k": 1e3, "m": 1e6, "b": 1e9}


class LoadError(ValueError):
    """The file can't be turned into a table. The message is shown to the user."""


def read_table(data: bytes, name: str, sheet: str | None = None) -> pd.DataFrame:
    """Read and tidy a file. What was fixed is listed in `df.attrs["notes"]`."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise LoadError("Upload a CSV, TSV, Excel (.xlsx), Parquet or JSON file.")
    if not data.strip():
        raise LoadError("The file is empty.")
    notes: list[str] = []
    try:
        if ext in TEXT_TYPES:
            df, decimal = _read_text(data, notes)
        elif ext == ".xlsx":
            df, decimal = pd.read_excel(io.BytesIO(data), sheet_name=sheet or 0), "."
        elif ext == ".parquet":
            df, decimal = pd.read_parquet(io.BytesIO(data)), "."
        else:
            df, decimal = _read_json(data), "."
    except LoadError:
        raise
    except Exception as exc:
        raise LoadError(f"Couldn't read {name}. Is it a valid {ext[1:].upper()} file?") from exc

    df = clean(df, decimal, notes)
    if df.empty or len(df.columns) == 0:
        raise LoadError("The file has headers but no rows of data.")
    df.attrs["notes"] = notes
    return df


def excel_sheets(data: bytes) -> list[str]:
    return pd.ExcelFile(io.BytesIO(data)).sheet_names


def _decode(data: bytes, notes: list[str]) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    notes.append("The file isn't UTF-8, so it was read as Windows/Latin-1 text")
    try:
        return data.decode("cp1252")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def sniff_delimiter(text: str) -> str:
    """Pick the delimiter that splits the first lines into the most consistent columns."""
    lines = [line for line in text.splitlines() if line.strip()][:50]
    best, best_score = ",", (0.0, 0)
    for delimiter in DELIMITERS:
        widths = [len(row) for row in csv.reader(lines, delimiter=delimiter)]
        width, hits = Counter(widths).most_common(1)[0]
        if width < 2:
            continue
        score = (hits / len(widths), width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


DELIMITER_NAMES = {";": "semicolons", "\t": "tabs", "|": "pipes"}


def _read_text(data: bytes, notes: list[str]) -> tuple[pd.DataFrame, str]:
    text = _decode(data, notes)
    delimiter = sniff_delimiter(text)
    if delimiter in DELIMITER_NAMES:
        notes.append(f"Columns are separated by {DELIMITER_NAMES[delimiter]}")
    # In semicolon files "1,5" almost always means 1.5.
    decimal = "," if delimiter != "," and re.search(r"\d,\d", text) else "."
    if decimal == ",":
        notes.append('Numbers use commas for decimals ("2,75" read as 2.75)')
    raw = pd.read_csv(
        io.StringIO(text),
        sep=delimiter,
        header=None,
        dtype=str,
        # Only truly empty cells are missing here; "N/A" and friends are handled per
        # column later so the cleanup notes can say how many there were.
        keep_default_na=False,
        na_values=[""],
        skip_blank_lines=True,
        on_bad_lines="skip",
    )
    blank = int(raw.isna().all(axis=1).sum())
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    if blank:
        notes.append(f"Skipped {blank} blank row{'s' if blank > 1 else ''}")
    if raw.empty:
        raise LoadError("The file is empty.")
    header, body = raw.iloc[0], raw.iloc[1:]
    body.columns = header.tolist()
    return body.reset_index(drop=True), decimal


def _read_json(data: bytes) -> pd.DataFrame:
    try:
        return pd.read_json(io.BytesIO(data))
    except ValueError:
        return pd.read_json(io.BytesIO(data), lines=True)


def clean_headers(columns, notes: list[str] | None = None) -> list[str]:
    names, seen = [], Counter()
    for i, col in enumerate(columns, start=1):
        name = " ".join(str(col).split()) if pd.notna(col) else ""
        if not name or name.startswith("Unnamed:"):
            name = f"column_{i}"
            if notes is not None:
                notes.append(f"Column {i} had no header, so it's called {name}")
        seen[name] += 1
        if seen[name] > 1:
            renamed = f"{name}_{seen[name]}"
            if notes is not None:
                notes.append(f'Two columns were called "{name}", the second is now {renamed}')
            name = renamed
        names.append(name)
    return names


def clean(df: pd.DataFrame, decimal: str = ".", notes: list[str] | None = None) -> pd.DataFrame:
    notes = [] if notes is None else notes
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    df.columns = clean_headers(df.columns, notes)
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = _convert(df[col], decimal, col, notes)
    return df


def _convert(col: pd.Series, decimal: str, name: str, notes: list[str]) -> pd.Series:
    text = col.astype("str").str.strip().where(col.notna())
    placeholders = text.str.lower().isin(["", *NA_VALUES]) & text.notna()
    text = text.mask(placeholders)
    if text.isna().all():
        return text
    number = to_number(text, decimal)
    if number is not None:
        example = text.dropna().iloc[0]
        if re.search(r"[^\d.\-]", example):
            notes.append(f'{name}: text like "{example}" read as numbers')
        _note_missing(name, col, placeholders, notes)
        return number
    date = to_date(text)
    if date is not None:
        notes.append(f'{name}: read as dates (like "{text.dropna().iloc[0]}")')
        _note_missing(name, col, placeholders, notes)
        return date
    return text


def _note_missing(name: str, raw: pd.Series, placeholders: pd.Series, notes: list[str]) -> None:
    n = int(placeholders.sum())
    if n:
        word = raw[placeholders].astype(str).str.strip().mode().iloc[0] or "blank"
        notes.append(f'{name}: {n} "{word}" cell{"s" if n > 1 else ""} treated as missing')


def to_number(text: pd.Series, decimal: str = ".") -> pd.Series | None:
    """'$1,234.50', '12%', '1.2k', '(500)' -> floats. None if the column isn't numeric."""
    present = text.dropna()
    # Codes like zip codes keep their leading zeros as text.
    if present.str.match(r"^0\d").mean() > 0.1:
        return None
    s = text.str.replace(r"[\s$€£¥]", "", regex=True)
    negative = s.str.match(r"^\(.*\)$", na=False)
    s = s.str.strip("()").str.rstrip("%")
    unit = s.str.extract(r"(?i)([kmb])$")[0].str.lower().map(_SUFFIX).fillna(1.0)
    s = s.str.replace(r"(?i)[kmb]$", "", regex=True)
    if decimal == ",":
        s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        s = s.str.replace(",", "", regex=False)
    number = pd.to_numeric(s, errors="coerce") * unit
    number = number.where(~negative, -number)
    if number.notna().sum() < AGREE * len(present):
        return None
    whole = number.dropna()
    if len(whole) == len(number) and (whole % 1 == 0).all() and whole.abs().max() < 2**53:
        return number.astype("int64")
    return number.astype("float64")


def to_date(text: pd.Series) -> pd.Series | None:
    present = text.dropna()
    sample = present.head(500)
    if not sample.str.contains(r"\d", regex=True).all():
        return None
    if pd.to_datetime(sample, format="mixed", errors="coerce").notna().mean() < AGREE:
        return None
    parsed = pd.to_datetime(text, format="mixed", errors="coerce")
    if parsed.notna().sum() < AGREE * len(present):
        return None
    return parsed
