import pytest
import sys

# Run pytest
sys.exit(pytest.main([
    'tests/test_complete.py',
    '-v',
    '--tb=short',
    '--html=test_report.html',
    '--self-contained-html',
    '-o', 'junit_family=xunit2',
    '--junitxml=test_results.xml'
]))
