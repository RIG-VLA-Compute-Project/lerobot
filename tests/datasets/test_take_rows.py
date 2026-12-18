#!/usr/bin/env python

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""``_take_rows`` (lerobot_training_dataset.py): the rows of a parquet column for one sample, taken from the smallest
row span that holds them. It must return exactly what ``pc.take(column, rows).to_pylist()`` returns, for every column
type the reader reads and for any query (unsorted, repeated, across chunk boundaries), and fail the same way on an
empty query."""

import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from lerobot.datasets.lerobot_training_dataset import _take_rows


def _columns(rng):
    sizes = (7, 1, 13, 4)
    return {
        "fixed_size_list": pa.chunked_array(
            [pa.array(rng.normal(size=(m, 5)).astype(np.float32).tolist(), type=pa.list_(pa.float32(), 5)) for m in sizes]
        ),
        "float": pa.chunked_array([pa.array(rng.normal(size=m).astype(np.float32)) for m in sizes]),
        "int_one_chunk": pa.chunked_array([pa.array(rng.integers(0, 99, size=25))]),
        "string": pa.chunked_array([pa.array([f"s{i}" for i in range(m)]) for m in (10, 15)]),
    }


class TakeRowsTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.columns = _columns(self.rng)

    def test_equals_take_on_the_whole_column(self):
        for name, column in self.columns.items():
            n = len(column)
            queries = [self.rng.integers(0, n, size=int(self.rng.integers(1, 40))).tolist() for _ in range(300)]
            queries += [[0], [n - 1], [n - 1, 0], [3, 3, 3], list(range(n)), list(range(n - 1, -1, -1))]
            for rows in queries:
                with self.subTest(column=name, rows=rows):
                    self.assertEqual(_take_rows(column, rows), pc.take(column, pa.array(rows)).to_pylist())

    def test_empty_query_fails_as_before(self):
        for name, column in self.columns.items():
            with self.subTest(column=name):
                with self.assertRaises(pa.ArrowNotImplementedError) as want:
                    pc.take(column, pa.array([])).to_pylist()
                with self.assertRaises(pa.ArrowNotImplementedError) as got:
                    _take_rows(column, [])
                self.assertEqual(str(got.exception), str(want.exception))

    def test_only_the_query_span_is_touched(self):
        column = self.columns["fixed_size_list"]
        seen = []
        original = pc.take

        def spy(values, indices, *args, **kwargs):
            seen.append(len(values))
            return original(values, indices, *args, **kwargs)

        pc.take = spy
        try:
            _take_rows(column, [9, 6, 8])       # rows 6..9 span two chunks (7 | 1 | 13 | 4)
        finally:
            pc.take = original
        self.assertEqual(seen, [4])


if __name__ == "__main__":
    unittest.main()
