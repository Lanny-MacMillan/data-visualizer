import io

import pandas as pd
import pytest

from data_visualizer.load import LoadError, excel_sheets, read_table


def csv(text: str, encoding: str = "utf-8") -> bytes:
    return text.encode(encoding)


def test_reads_a_plain_csv():
    df = read_table(csv("city,trips\nNYC,10\nLA,7\n"), "trips.csv")
    assert list(df.columns) == ["city", "trips"]
    assert df["trips"].tolist() == [10, 7]
    assert pd.api.types.is_numeric_dtype(df["trips"])


def test_semicolons_and_comma_decimals():
    df = read_table(csv("name;price\nA;1.234,50\nB;2,75\n"), "prices.csv")
    assert df["price"].tolist() == [1234.5, 2.75]


def test_tabs_and_pipes():
    assert list(read_table(csv("a\tb\n1\t2\n"), "x.tsv").columns) == ["a", "b"]
    assert list(read_table(csv("a|b\n1|2\n"), "x.txt").columns) == ["a", "b"]


def test_latin1_file():
    df = read_table(csv("café,score\nZoë,3\n", "latin-1"), "names.csv")
    assert list(df.columns) == ["café", "score"]
    assert df["café"].iloc[0] == "Zoë"


def test_currency_percent_and_suffixes_become_numbers():
    text = 'a,b,c,d\n"$1,234.50",12%,1.2k,(500)\n$3,50%,3M,40\n'
    df = read_table(csv(text), "money.csv")
    assert df["a"].tolist() == [1234.5, 3.0]
    assert df["b"].tolist() == [12.0, 50.0]
    assert df["c"].tolist() == [1200.0, 3_000_000.0]
    assert df["d"].tolist() == [-500.0, 40.0]


def test_mostly_text_column_stays_text():
    df = read_table(csv("code\nA1\nB2\n3\n"), "codes.csv")
    assert not pd.api.types.is_numeric_dtype(df["code"])


def test_blank_rows_and_columns_are_dropped():
    df = read_table(csv("\n\na,,b\n1,,2\n,,\n3,,4\n"), "gaps.csv")
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_blank_and_duplicate_headers_are_made_unique():
    df = read_table(csv("value,value, ,x\n1,2,3,4\n"), "dupes.csv")
    assert list(df.columns) == ["value", "value_2", "column_3", "x"]


@pytest.mark.parametrize("value", ["2024-01-05", "01/05/2024", "Jan 5, 2024", "2024-01-05 14:30"])
def test_dates_stored_as_text_are_parsed(value):
    df = read_table(csv(f'when,n\n"{value}",1\n"{value}",2\n'), "dates.csv")
    assert pd.api.types.is_datetime64_any_dtype(df["when"])
    assert df["when"].iloc[0].date() == pd.Timestamp("2024-01-05").date()


def test_small_numbers_are_not_mistaken_for_dates():
    df = read_table(csv("rank\n1\n2\n12\n"), "rank.csv")
    assert pd.api.types.is_numeric_dtype(df["rank"])


def test_excel_and_parquet():
    frame = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
    xlsx = io.BytesIO()
    with pd.ExcelWriter(xlsx) as w:
        frame.to_excel(w, sheet_name="first", index=False)
        frame.assign(x=[5, 6]).to_excel(w, sheet_name="second", index=False)
    data = xlsx.getvalue()
    assert excel_sheets(data) == ["first", "second"]
    assert read_table(data, "book.xlsx", sheet="second")["x"].tolist() == [5, 6]

    pq = io.BytesIO()
    frame.to_parquet(pq)
    assert read_table(pq.getvalue(), "t.parquet")["y"].tolist() == ["a", "b"]


def test_json_records_and_lines():
    assert len(read_table(b'[{"a": 1}, {"a": 2}]', "r.json")) == 2
    assert len(read_table(b'{"a": 1}\n{"a": 2}\n', "r.json")) == 2


@pytest.mark.parametrize(
    ("data", "name"),
    [(b"", "empty.csv"), (b"\x00\x01\x02garbage", "x.parquet"), (b"a,b\n", "header_only.csv")],
)
def test_unreadable_files_raise_a_clear_error(data, name):
    with pytest.raises(LoadError):
        read_table(data, name)


def test_unsupported_extension():
    with pytest.raises(LoadError, match="CSV"):
        read_table(b"x", "photo.png")


def test_cleanup_notes_explain_what_changed():
    text = "\nwhen;price;price\n01/05/2024;$1.234,50;a\n;;\n02/05/2024;N/A;b\n"
    notes = read_table(csv(text, "latin-1"), "messy.csv").attrs["notes"]
    joined = "\n".join(notes)
    assert "semicolons" in joined
    assert "commas for decimals" in joined
    assert "Skipped 1 blank row" in joined
    assert 'Two columns were called "price"' in joined
    assert 'price: text like "$1.234,50" read as numbers' in joined
    assert 'price: 1 "N/A" cell treated as missing' in joined
    assert "when: read as dates" in joined


def test_clean_file_has_no_notes():
    assert read_table(csv("a,b\n1,2\n"), "ok.csv").attrs["notes"] == []
