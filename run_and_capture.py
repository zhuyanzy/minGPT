import sys
import io
import contextlib

# Redirect stdout and stderr to a file
output_file = 'test_output.txt'

print(f"Running tests, output will be saved to {output_file}")

with open(output_file, 'w', encoding='utf-8') as f:
    with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        import pytest
        result = pytest.main([
            'tests/test_complete.py',
            '-v',
            '--tb=short',
            '--html=test_report.html',
            '--self-contained-html',
        ])

print(f"Tests completed with exit code: {result}")
print(f"See {output_file} for full output")
