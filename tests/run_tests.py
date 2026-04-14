"""
测试运行脚本
运行所有测试并生成测试报告
"""

import subprocess
import sys
import os

def run_tests():
    test_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(test_dir)
    
    os.chdir(root_dir)
    
    print("=" * 60)
    print("minGPT 测试套件")
    print("=" * 60)
    
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", 
             "tests/", 
             "-v", 
             "--tb=short",
             "--html=test_report.html",
             "--self-contained-html",
             "-W", "ignore::DeprecationWarning"],
            capture_output=True,
            text=True,
            timeout=300
        )
        
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        
        return result.returncode
    except subprocess.TimeoutExpired:
        print("测试超时")
        return 1
    except Exception as e:
        print(f"运行测试时出错: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(run_tests())
