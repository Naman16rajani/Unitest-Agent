"""
Error Parser - Parses pytest output to extract structured error information
"""

import re
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from helpers.logging_config import create_logger

logger = create_logger("ErrorParser")


class ErrorParser:
    """Parses pytest output and extracts structured error information"""

    def __init__(self):
        self.logger = logger

    def parse_pytest_output(self, output: str) -> List[Dict]:
        """
        Parse pytest output and extract detailed error information.

        Args:
            output: Raw pytest output string

        Returns:
            List of error dictionaries, each containing:
            {
                'test_name': str,
                'error_type': str,
                'error_message': str,
                'traceback': str,
                'file_path': str,
                'line_number': int,
                'code_context': str
            }
        """
        errors = []
        lines = output.split("\n")

        i = 0
        while i < len(lines):
            line = lines[i]

            # Look for FAILED test indicators
            if "FAILED" in line and "::" in line:
                error_info = self._parse_single_error(lines, i)
                if error_info:
                    errors.append(error_info)

            i += 1

        return errors

    def _parse_single_error(self, lines: List[str], start_idx: int) -> Optional[Dict]:
        """
        Parse a single error from pytest output starting at given index.

        Args:
            lines: List of output lines
            start_idx: Starting index in the lines list

        Returns:
            Dictionary with error information or None
        """
        # Extract test name from FAILED line
        # Format: FAILED test_file.py::test_function_name - AssertionError: ...
        failed_line = lines[start_idx]
        test_name_match = re.search(r"FAILED\s+(.+?)::", failed_line)
        if not test_name_match:
            return None

        test_file_path = test_name_match.group(1)
        test_name_match = re.search(r"::(.+?)(?:\s+-\s+|\s+)", failed_line)
        test_name = test_name_match.group(1) if test_name_match else "Unknown"

        # Look ahead for error details
        error_type = "Unknown"
        error_message = ""
        traceback_lines = []
        file_path = ""
        line_number = 0
        code_context = ""

        # Scan ahead for the detailed error section
        i = start_idx + 1
        in_traceback = False
        in_error_section = False

        while i < len(lines) and i < start_idx + 100:  # Limit lookahead
            line = lines[i]

            # Start of error section
            if line.strip().startswith("_") or "short test summary" in line.lower():
                break

            # Traceback section
            if "Traceback" in line or line.strip().startswith(">"):
                in_traceback = True

            # Error type and message
            if re.match(r"E\s+\w+Error:", line) or re.match(r"E\s+\w+Exception:", line):
                error_match = re.search(r"E\s+(\w+(?:Error|Exception)):\s*(.+)", line)
                if error_match:
                    error_type = error_match.group(1)
                    error_message = error_match.group(2)
                in_error_section = True

            # File path and line number
            file_match = re.search(r"(.+\.py):(\d+):", line)
            if file_match and not file_path:
                file_path = file_match.group(1)
                line_number = int(file_match.group(2))

            # Code context
            if line.strip().startswith(">"):
                code_context += line.strip()[1:].strip() + "\n"

            if in_traceback or in_error_section:
                traceback_lines.append(line)

            i += 1

        return {
            "test_name": test_name,
            "test_file": test_file_path,
            "error_type": error_type,
            "error_message": error_message,
            "traceback": "\n".join(traceback_lines),
            "file_path": file_path,
            "line_number": line_number,
            "code_context": code_context.strip(),
        }

    def get_failing_test_names(self, output: str) -> List[str]:
        """
        Extract just the names of failing tests.

        Args:
            output: Pytest output

        Returns:
            List of failing test names
        """
        failing_tests = []
        for line in output.split("\n"):
            if "FAILED" in line and "::" in line:
                match = re.search(r"::(\w+)", line)
                if match:
                    failing_tests.append(match.group(1))
        return failing_tests

    def extract_error_context(
        self, test_file: Path, error_info: Dict, context_lines: int = 5
    ) -> str:
        """
        Extract code context around an error location.

        Args:
            test_file: Path to the test file
            error_info: Error information dictionary
            context_lines: Number of lines before/after to include

        Returns:
            Code context as a string
        """
        if not test_file.exists():
            return ""

        try:
            with open(test_file, "r") as f:
                lines = f.readlines()

            line_num = error_info.get("line_number", 0)
            if line_num == 0:
                return ""

            start = max(0, line_num - context_lines - 1)
            end = min(len(lines), line_num + context_lines)

            context = ""
            for i in range(start, end):
                prefix = ">>> " if i == line_num - 1 else "    "
                context += f"{prefix}{i+1}: {lines[i]}"

            return context

        except Exception as e:
            self.logger.error(f"Error extracting context: {e}")
            return ""

    def format_error_for_agent(
        self, error_info: Dict, test_code: str = "", source_code: str = ""
    ) -> str:
        """
        Format error information for the error resolver agent.

        Args:
            error_info: Error information dictionary
            test_code: Full test code
            source_code: Source code being tested

        Returns:
            Formatted prompt string for the agent
        """
        prompt = f"""
ERROR ANALYSIS REQUEST

Test Name: {error_info['test_name']}
Error Type: {error_info['error_type']}
Error Message: {error_info['error_message']}

Location: {error_info['file_path']}:{error_info['line_number']}

Code Context:
{error_info['code_context']}

Traceback:
{error_info['traceback']}
"""

        if test_code:
            prompt += f"\n\nFull Test Code:\n{test_code}\n"

        if source_code:
            prompt += f"\n\nSource Code Being Tested:\n{source_code}\n"

        return prompt

    def categorize_error(self, error_info: Dict) -> str:
        """
        Categorize the error type for better handling.

        Args:
            error_info: Error information dictionary

        Returns:
            Error category string
        """
        error_type = error_info.get("error_type", "").lower()
        error_message = error_info.get("error_message", "").lower()

        if "import" in error_message or "modulenotfound" in error_type:
            return "import_error"
        elif "syntax" in error_type:
            return "syntax_error"
        elif "assertion" in error_type:
            return "assertion_error"
        elif "attribute" in error_type:
            return "attribute_error"
        elif "type" in error_type:
            return "type_error"
        elif "name" in error_type:
            return "name_error"
        elif "indentation" in error_type:
            return "indentation_error"
        else:
            return "general_error"

    def extract_import_errors(self, output: str) -> List[str]:
        """
        Extract missing imports from error output.

        Args:
            output: Pytest output

        Returns:
            List of missing module names
        """
        missing_modules = []

        for line in output.split("\n"):
            # ModuleNotFoundError: No module named 'xyz'
            match = re.search(r"No module named ['\"]([^'\"]+)['\"]", line)
            if match:
                missing_modules.append(match.group(1))

            # ImportError: cannot import name 'xyz' from 'abc'
            match = re.search(r"cannot import name ['\"]([^'\"]+)['\"]", line)
            if match:
                missing_modules.append(match.group(1))

        return list(set(missing_modules))
