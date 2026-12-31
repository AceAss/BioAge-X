"""Reading the CSV files people actually have, and writing CSV files that are safe to open in a spreadsheet."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from bioage.data.csvio import prediction_columns, read_table, safe_frame


def _values(raw: bytes, **kw) -> dict:
    return read_table(raw, **kw)[0].to_dict("list")


@pytest.mark.parametrize("raw", [
    "a,b\n1,2\n".encode("utf-8-sig"),
    "a\tb\n1\t2\n".encode("utf-16"),
    b"sep=;\na;b\n1;2\n",
])
def test_byte_order_marks_utf16_and_excels_separator_line_are_understood(raw):
    assert _values(raw) == {"a": [1], "b": [2]}


def test_a_windows_code_page_file_is_read_and_said_so():
    df, notes = read_table("name,value\nBj\xf6rn,1\n".encode("cp1252"))
    assert df["name"][0] == "Bj\xf6rn" and any("Windows-1252" in n for n in notes)


@pytest.mark.parametrize("raw, message", [
    (b"PK\x03\x04rest-of-an-xlsx", "Excel workbook"),
    (b"\xd0\xcf\x11\xe0old-xls", "Excel workbook"),
    (b"a,b\n\x00\x00\n", "binary"),
    (b"   \n", "empty"),
    (b"a,a\n1,2\n", "Duplicate column names"),
])
def test_files_that_are_not_readable_tables_are_refused_with_a_reason(raw, message):
    with pytest.raises(ValueError, match=message):
        read_table(raw)


def test_decimal_commas_are_read_in_semicolon_files_and_ids_keep_their_zeros():
    df, notes = read_table(b"id;a;b\n007;1,5;2\n008;3,25;4\n", text_columns=["ID"])
    assert df.to_dict("list") == {"id": ["007", "008"], "a": [1.5, 3.25], "b": [2, 4]}
    assert any("decimal comma" in n for n in notes)


def test_one_odd_cell_does_not_turn_a_whole_decimal_comma_column_into_text():
    df, _ = read_table(b"a;b;c\n1,5;38.5;<0,1\n3,25;39.1;0,4\n4,1;40,2;1.234,5\n")
    assert pd.to_numeric(df["c"], errors="coerce").tolist()[1:] == [0.4, 1234.5] and df["c"][0] == "<0,1"
    assert pd.to_numeric(df["b"]).tolist() == [38.5, 39.1, 40.2]


@pytest.mark.parametrize("raw, column, expected", [
    (b"date;x\n12.03.2024;1,5\n", "date", ["12.03.2024"]),  # a date is not a number
    (b'a,b\n"1,5",2\n3,4\n', "a", ["1,5", "3"]),            # a comma-separated file has point decimals
    (b"a;b\n1;2.5\n3;4.5\n", "b", [2.5, 4.5]),              # a semicolon file with points stays as it is
])
def test_values_that_only_look_like_decimal_commas_are_left_alone(raw, column, expected):
    assert read_table(raw)[0][column].tolist() == expected


def test_possible_thousands_separators_are_not_guessed_in_tab_files_and_are_mentioned():
    df, notes = read_table(b"a\tb\n7,400\t4.3\n8,100\t3.9\n")
    assert df["a"].tolist() == ["7,400", "8,100"] and df["b"].tolist() == [4.3, 3.9]
    assert any("thousands" in n for n in notes)
    df, notes = read_table(b"wbc;crp\n7.400;0,5\n6.900;1,2\n")
    assert df["crp"].tolist() == [0.5, 1.2] and any("7.400" in n and "thousands" in n for n in notes)


def test_spreadsheet_formulas_are_neutralised_in_values_index_and_names_but_numbers_are_not():
    df = pd.DataFrame({"=x": ["=1+1", "-5", "+3,5", "@a", "plain"], "n": [-1.0, 2.0, np.nan, 4.0, 5.0]},
                      index=pd.Index(["=cmd|' /C calc'!A0", "-2", "b", "c", "d"], name="sample_id"))
    out = safe_frame(df)
    assert out.columns.tolist() == ["'=x", "n"] and out["'=x"].tolist() == ["'=1+1", "-5", "+3,5", "'@a", "plain"]
    assert out.index[0].startswith("'=") and out.index[1] == "-2" and out["n"].iloc[0] == -1.0
    assert df["=x"].iloc[0] == "=1+1"  # the caller's table is not changed
    buf = io.StringIO()
    out.to_csv(buf)
    assert buf.getvalue().splitlines()[1].startswith("'=cmd")


def test_prediction_columns_are_found_and_one_blank_age_does_not_remove_the_others():
    df = pd.DataFrame({"SEQN": ["1", "2", "3", "4"], "Age": [40, None, 250, 61], "x": [1, 2, 3, 4]})
    id_col, ages, notes = prediction_columns(df)
    assert id_col == "SEQN" and np.isnan(ages[1]) and np.isnan(ages[2]) and ages[[0, 3]].tolist() == [40, 61]
    assert any("0 to 120" in n for n in notes) and any("1 row(s) have no usable age" in n for n in notes)
    assert prediction_columns(df[["x"]]) == (None, None, [])
    empty = df.assign(Age=["a", "b", "c", "d"])
    assert prediction_columns(empty)[1] is None


@pytest.mark.parametrize("kw", [{"id_column": "who"}, {"age_column": "years"}])
def test_a_column_the_caller_names_must_exist(kw):
    with pytest.raises(ValueError, match="column named"):
        prediction_columns(pd.DataFrame({"id": [1], "age": [2]}), **kw)
