"""
Coverage Analyzer - Parses coverage reports and identifies uncovered code
"""

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
import ast
from helpers.logging_config import create_logger
from helpers.analyzers.code_analyzer import CodeAnalyzer

logger = create_logger("CoverageAnalyzer")


class CoverageAnalyzer:
    """Analyzes coverage reports to identify uncovered code sections"""

    def __init__(self, coverage_file: str = ".coverage"):
        """
        Initialize the coverage analyzer.

        Args:
            coverage_file: Path to the .coverage file (SQLite database)
        """
        self.coverage_file = Path(coverage_file)
        self.logger = logger

    def parse_coverage_data(self, source_file: Path) -> Dict[str, any]:
        """
        Parse coverage data from .coverage file for a specific source file.

        Args:
            source_file: Path to the source file to analyze

        Returns:
            Dictionary with coverage information:
            {
                'covered_lines': set of covered line numbers,
                'missing_lines': set of missing line numbers,
                'total_statements': total number of statements,
                'covered_statements': number of covered statements,
                'coverage_percent': coverage percentage
            }
        """
        if not self.coverage_file.exists():
            self.logger.warning(f"Coverage file {self.coverage_file} not found")
            return None

        try:
            # Connect to the coverage SQLite database
            conn = sqlite3.connect(str(self.coverage_file))
            cursor = conn.cursor()

            # Normalize the source file path
            source_file = Path(source_file).absolute()
            source_file_str = str(source_file)

            # Query to find the file in the database
            cursor.execute(
                "SELECT id, path FROM file WHERE path LIKE ?",
                (f"%{source_file.name}%",),
            )
            file_records = cursor.fetchall()

            # Find exact match
            file_id = None
            for record in file_records:
                if source_file_str.endswith(record[1]) or record[1].endswith(
                    str(source_file)
                ):
                    file_id = record[0]
                    break

            if file_id is None:
                self.logger.warning(
                    f"File {source_file} not found in coverage database"
                )
                conn.close()
                return None

            # Get line execution data
            cursor.execute(
                """
                SELECT numbits FROM line_bits WHERE file_id = ?
            """,
                (file_id,),
            )

            result = cursor.fetchone()
            conn.close()

            if not result:
                self.logger.warning(f"No coverage data for {source_file}")
                return None

            # Parse the line execution data
            covered_lines = set()
            # The numbits is a blob containing line numbers
            numbits = result[0]

            # Alternative: Query arc table for line coverage
            conn = sqlite3.connect(str(self.coverage_file))
            cursor = conn.cursor()
            cursor.execute(
                "SELECT DISTINCT fromno FROM arc WHERE file_id = ?", (file_id,)
            )
            arcs = cursor.fetchall()
            for arc in arcs:
                if arc[0] > 0:  # Valid line numbers
                    covered_lines.add(arc[0])
            conn.close()

            return self._build_coverage_info(source_file, covered_lines)

        except Exception as e:
            self.logger.error(f"Error parsing coverage data: {e}")
            return None

    def _build_coverage_info(self, source_file: Path, covered_lines: Set[int]) -> Dict:
        """
        Build comprehensive coverage information by analyzing the source file.

        Args:
            source_file: Path to source file
            covered_lines: Set of covered line numbers

        Returns:
            Dictionary with coverage details
        """
        try:
            with open(source_file, "r") as f:
                source_code = f.read()

            # Parse AST to find all executable lines
            tree = ast.parse(source_code)
            all_executable_lines = set()

            for node in ast.walk(tree):
                if hasattr(node, "lineno"):
                    # Filter to actual statements/expressions
                    if isinstance(
                        node,
                        (
                            ast.FunctionDef,
                            ast.AsyncFunctionDef,
                            ast.ClassDef,
                            ast.Return,
                            ast.Assign,
                            ast.AugAssign,
                            ast.If,
                            ast.While,
                            ast.For,
                            ast.With,
                            ast.Raise,
                            ast.Try,
                            ast.Assert,
                            ast.Expr,
                        ),
                    ):
                        all_executable_lines.add(node.lineno)

            missing_lines = all_executable_lines - covered_lines
            total = len(all_executable_lines)
            covered = len(covered_lines & all_executable_lines)

            coverage_percent = (covered / total * 100) if total > 0 else 0

            return {
                "covered_lines": covered_lines,
                "missing_lines": missing_lines,
                "all_executable_lines": all_executable_lines,
                "total_statements": total,
                "covered_statements": covered,
                "coverage_percent": coverage_percent,
            }

        except Exception as e:
            self.logger.error(f"Error building coverage info: {e}")
            return None

    def get_uncovered_functions(
        self, source_file: Path, coverage_data: Dict = None
    ) -> List[Dict]:
        """
        Map uncovered lines to specific functions/methods.

        Args:
            source_file: Path to the source file
            coverage_data: Optional pre-parsed coverage data

        Returns:
            List of dictionaries containing uncovered function information:
            [{
                'function_name': str,
                'class_name': str or None,
                'start_line': int,
                'end_line': int,
                'uncovered_lines': set of line numbers
                'coverage_percent': float
            }]
        """
        if coverage_data is None:
            coverage_data = self.parse_coverage_data(source_file)

        if not coverage_data:
            return []

        missing_lines = coverage_data["missing_lines"]

        # Use CodeAnalyzer to get function information
        analyzer = CodeAnalyzer()
        analysis = analyzer._analyze_file(str(source_file))

        uncovered_functions = []

        # Check standalone functions
        for func in analysis.get("functions", []):
            func_lines = set(range(func["start_line"], func["end_line"] + 1))
            uncovered = missing_lines & func_lines
            total_lines = len(func_lines)

            if uncovered:
                coverage_pct = (
                    ((total_lines - len(uncovered)) / total_lines * 100)
                    if total_lines > 0
                    else 0
                )
                uncovered_functions.append(
                    {
                        "function_name": func["name"],
                        "class_name": None,
                        "start_line": func["start_line"],
                        "end_line": func["end_line"],
                        "uncovered_lines": uncovered,
                        "coverage_percent": coverage_pct,
                        "is_method": False,
                    }
                )

        # Check class methods
        for cls in analysis.get("classes", []):
            for method in cls.get("methods", []):
                method_lines = set(range(method["start_line"], method["end_line"] + 1))
                uncovered = missing_lines & method_lines
                total_lines = len(method_lines)

                if uncovered:
                    coverage_pct = (
                        ((total_lines - len(uncovered)) / total_lines * 100)
                        if total_lines > 0
                        else 0
                    )
                    uncovered_functions.append(
                        {
                            "function_name": method["name"],
                            "class_name": cls["name"],
                            "start_line": method["start_line"],
                            "end_line": method["end_line"],
                            "uncovered_lines": uncovered,
                            "coverage_percent": coverage_pct,
                            "is_method": True,
                        }
                    )

        return uncovered_functions

    def calculate_coverage_gap(
        self, current_coverage: float, target_coverage: float
    ) -> float:
        """
        Calculate the coverage gap.

        Args:
            current_coverage: Current coverage percentage
            target_coverage: Target coverage percentage

        Returns:
            Coverage gap as a percentage
        """
        return max(0, target_coverage - current_coverage)

    def get_coverage_summary(self, source_file: Path) -> Optional[str]:
        """
        Get a human-readable coverage summary.

        Args:
            source_file: Path to source file

        Returns:
            Formatted coverage summary string
        """
        coverage_data = self.parse_coverage_data(source_file)
        if not coverage_data:
            return None

        uncovered_funcs = self.get_uncovered_functions(source_file, coverage_data)

        summary = f"""
Coverage Summary for {source_file.name}:
-----------------------------------------
Total Statements: {coverage_data['total_statements']}
Covered Statements: {coverage_data['covered_statements']}
Coverage: {coverage_data['coverage_percent']:.1f}%

Uncovered Functions/Methods: {len(uncovered_funcs)}
"""

        if uncovered_funcs:
            summary += "\nFunctions needing tests:\n"
            for func in uncovered_funcs:
                if func["class_name"]:
                    summary += f"  - {func['class_name']}.{func['function_name']} "
                else:
                    summary += f"  - {func['function_name']} "
                summary += f"(Coverage: {func['coverage_percent']:.1f}%)\n"

        return summary
