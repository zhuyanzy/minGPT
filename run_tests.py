"""
Test runner script for minGPT project
Runs all tests and generates a comprehensive test report
"""

import unittest
import sys
import os
import time
from io import StringIO

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

# Import test modules
from tests.test_mingpt import (
    TestTokenizer,
    TestModelArchitecture,
    TestLossFunction,
    TestTrainingLoop,
    TestInferencePipeline,
    TestGradients,
    TestWeightSerialization
)


def run_tests_with_report():
    """Run all tests and generate a comprehensive report"""
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestTokenizer,
        TestModelArchitecture,
        TestLossFunction,
        TestTrainingLoop,
        TestInferencePipeline,
        TestGradients,
        TestWeightSerialization
    ]
    
    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests with detailed output
    start_time = time.time()
    
    # Capture output
    stream = StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=2)
    result = runner.run(suite)
    
    end_time = time.time()
    duration = end_time - start_time
    
    # Generate report
    report = []
    report.append("=" * 80)
    report.append("minGPT Test Report")
    report.append("=" * 80)
    report.append(f"\nTest Duration: {duration:.2f} seconds")
    report.append(f"Tests Run: {result.testsRun}")
    report.append(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    report.append(f"Failures: {len(result.failures)}")
    report.append(f"Errors: {len(result.errors)}")
    report.append(f"Skipped: {len(result.skipped)}")
    report.append(f"\nSuccess Rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    
    report.append("\n" + "=" * 80)
    report.append("Test Categories")
    report.append("=" * 80)
    
    # Categorize tests
    categories = {
        'Unit Tests - Tokenizer': TestTokenizer,
        'Unit Tests - Model Architecture': TestModelArchitecture,
        'Unit Tests - Loss Function': TestLossFunction,
        'Integration Tests - Training Loop': TestTrainingLoop,
        'Integration Tests - Inference Pipeline': TestInferencePipeline,
        'Model Tests - Gradients': TestGradients,
        'Model Tests - Weight Serialization': TestWeightSerialization
    }
    
    for category_name, test_class in categories.items():
        tests = loader.loadTestsFromTestCase(test_class)
        count = tests.countTestCases()
        report.append(f"  {category_name}: {count} tests")
    
    if result.failures:
        report.append("\n" + "=" * 80)
        report.append("FAILURES")
        report.append("=" * 80)
        for test, traceback in result.failures:
            report.append(f"\n{test}")
            report.append("-" * 40)
            report.append(traceback)
    
    if result.errors:
        report.append("\n" + "=" * 80)
        report.append("ERRORS")
        report.append("=" * 80)
        for test, traceback in result.errors:
            report.append(f"\n{test}")
            report.append("-" * 40)
            report.append(traceback)
    
    report.append("\n" + "=" * 80)
    report.append("Detailed Test Output")
    report.append("=" * 80)
    report.append(stream.getvalue())
    
    # Print and save report
    full_report = "\n".join(report)
    print(full_report)
    
    # Save report to file
    report_path = os.path.join(os.path.dirname(__file__), 'test_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(full_report)
    
    print(f"\n\nReport saved to: {report_path}")
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests_with_report()
    sys.exit(0 if success else 1)
