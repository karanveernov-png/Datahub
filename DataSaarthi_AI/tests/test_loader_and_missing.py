"""Tests for CSV loading, encoding/delimiter handling, validation, and missing-value preservation."""

from __future__ import annotations

import unittest

import pandas as pd

from src.loader import DataLoadError, load_csv_bytes


class TestLoaderAndMissingValues(unittest.TestCase):
    def test_semicolon_delimiter_and_cp1252_encoding(self) -> None:
        raw = "product;region;revenue\nCafé Blend;North;120.5\nTea;South;\n".encode("cp1252")
        res = load_csv_bytes(raw, source_name="euro.csv")
        self.assertEqual(res.delimiter, ";")
        self.assertIn(res.encoding, ("cp1252", "latin-1"))
        self.assertEqual(res.row_count, 2)
        self.assertEqual(res.col_count, 3)
        # Missing revenue must remain NaN, never silently converted to 0
        self.assertTrue(pd.isna(res.df.loc[1, "revenue"]))
        self.assertAlmostEqual(float(res.df["revenue"].mean()), 120.5, places=4)

    def test_tab_delimiter_and_utf8_bom(self) -> None:
        raw = "\ufeffitem\tqty\tprice\nPen\t10\t2.5\nBook\tNA\t15.0\n".encode("utf-8")
        res = load_csv_bytes(raw, source_name="bom.tsv")
        self.assertEqual(res.delimiter, "\t")
        self.assertEqual(res.encoding, "utf-8-sig")
        self.assertEqual(list(res.df.columns), ["item", "qty", "price"])
        self.assertTrue(pd.isna(res.df.loc[1, "qty"]))

    def test_empty_file_raises_helpful_error(self) -> None:
        with self.assertRaises(DataLoadError) as ctx:
            load_csv_bytes(b"   \n  ", source_name="empty.csv")
        self.assertIn("empty", str(ctx.exception).lower())

    def test_header_only_raises_helpful_error(self) -> None:
        with self.assertRaises(DataLoadError) as ctx:
            load_csv_bytes(b"col_a,col_b\n", source_name="headers_only.csv")
        self.assertIn("zero data rows", str(ctx.exception).lower())

    def test_duplicate_and_blank_headers_cleaned(self) -> None:
        raw = b"sales,sales,\n10,20,30\n40,50,60\n"
        res = load_csv_bytes(raw, source_name="dups.csv")
        self.assertEqual(len(set(res.df.columns)), 3)
        self.assertTrue(any("Blank header" in w or "Duplicate" in w for w in res.warnings))


if __name__ == "__main__":
    unittest.main()
