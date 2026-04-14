#!/usr/bin/env python
"""
Run the complete test suite and generate reports
"""
import sys
import subprocess
import json

def run_command(cmd):
    """Run a command and return results"""
    print(f"\n{'='*60}")
    print(f"Running: {cmd}")
    print('='*60)
    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        cwd='c:\\Users\\Admin\\Desktop\\763doubao\\minGPT'
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:")
        print(result.stderr)
    return result

def main():
    print("minGPT Test Suite Runner")
    print("="*60)
    
    # First, ensure dependencies are installed
    print("\nChecking dependencies...")
    deps = ['pytest', 'pytest-html', 'numpy', 'regex', 'requests']
    for dep in deps:
        run_command(f"{sys.executable} -m pip install {dep} -q")
    
    # Run pytest with verbose output and HTML report
    print("\nRunning pytest...")
    test_cmd = (
        f"{sys.executable} -m pytest tests/test_complete.py "
        "-v "
        "--tb=short "
        "--json=test_results.json "
        "--html=test_report.html "
        "--self-contained-html"
    )
    result = run_command(test_cmd)
    
    # Also run existing unittest
    print("\nRunning existing unittest...")
    unittest_cmd = f"{sys.executable} -m pytest tests/test_huggingface_import.py -v --tb=short"
    run_command(unittest_cmd)
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    if result.returncode == 0:
        print("✅ All tests passed!")
    else:
        print(f"⚠️  Some tests failed (exit code: {result.returncode})")
    
    print("\nGenerated files:")
    print("- test_report.html: Interactive HTML report")
    print("- test_results.json: JSON test results")
    print("\nDone!")

if __name__ == '__main__':
    main()
