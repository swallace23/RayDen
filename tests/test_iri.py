import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from RayDen.io.iri import get_iri_alt_table, parse_iri_row, read_iri_table, run_iri


class IRITests(unittest.TestCase):
    def test_executable_input_output_units_and_isolation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = root / 'iri'
            executable.write_text('''#!/usr/bin/env python3
import sys
from pathlib import Path
lines = sys.stdin.read().splitlines()
assert lines[0] == '0,40.0,-70.0'
assert lines[1] == '2026,1012,1,12.5'
assert lines[4] == '100,200,100'
assert Path('runtime.dat').read_text() == 'data'
Path('fort.7').write_text('100 2 1 300 400 500 1000 0 0 0 0 0 0 0 0\\n200 -1 0 300 400 500 1000 0 0 0 0 0 0 0 0\\n')
''')
            executable.chmod(0o755)
            (root / 'runtime.dat').write_text('data')
            (root / 'fort.7').write_text('old output')
            result = get_iri_alt_table(40., -70., 2026, '1012', 12.5,
                                       100, 200, 100, iri_dir=root)
            np.testing.assert_array_equal(result['Ne'], [2e6, 0.])
            np.testing.assert_array_equal(result['h'], [100., 200.])
            self.assertEqual((root / 'fort.7').read_text(), 'old output')
            self.assertFalse((root / 'input.txt').exists())

    def test_parser_repairs_glued_columns_and_missing_metadata(self):
        row = '100 2 1 300 400 500 01000 0 0 0 0 0 0 0'
        self.assertEqual(len(parse_iri_row(row)), 15)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'fort.7'
            output.write_text(row + '\n')
            self.assertTrue(np.isnan(read_iri_table(output)['NmF2']))
            output.write_text('no numeric rows\n')
            with self.assertRaisesRegex(ValueError, 'No IRI'):
                read_iri_table(output)

    def test_missing_executable_and_process_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                run_iri(root)
            executable = root / 'iri'
            executable.write_text('#!/bin/sh\necho failed >&2\nexit 2\n')
            executable.chmod(0o755)
            (root / 'input.txt').write_text('input')
            with self.assertRaises(subprocess.CalledProcessError) as error:
                run_iri(root)
            self.assertIn('failed', error.exception.stderr)


if __name__ == '__main__':
    unittest.main()
